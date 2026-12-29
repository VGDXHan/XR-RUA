"""Continuous antipodal grasps on upright cylinders. No device or task access."""

from dataclasses import dataclass, replace
from itertools import product

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from ..config import HZ
from . import aperture
from .geometry import (
    CLEARANCE_CAP,
    PLAN_MARGIN,
    aux_backoff,
    aux_rest,
    check_path,
    finger_depths,
    finger_half,
)
from .grasp import Grasp, Route, approach_path, candidates
from .kinematics import DEFAULT_TCP_OFFSET

LIFT = .065  # Station lookahead, not an automatic command.


def payload(kin, arm, joints, key, item):
    """Express the observed upright body in the flange frame at contact."""
    flange = kin.fk_and_jacobian(arm, joints, tcp_offset=None)[0]
    center = np.eye(4)
    center[:3, 3] = item["center"]
    return key, np.linalg.inv(flange) @ center, item.get("payload_size", item["size"])


def clamped(held, arm, item):
    """Centre a gripped body between the pads.

    The pads close symmetrically about the gripper axis, so once they hold the body its
    position across them is known from the hand. The fingers hide the body from the cameras
    at that moment, which makes the visual estimate least reliable there.
    """
    key, local, size = held
    local = local.copy()
    local[1, 3] = 0.
    if item["shape"] == "cylinder" and abs(local[0, 2]) < 0.6:  # held from the side
        # A round body cannot sit deeper than the claw of this gripper allows. The row holds the hand's x axis.
        local[0, 3] = max(local[0, 3], DEFAULT_TCP_OFFSET[0] + aux_rest(arm, max(size[:2]) / 2, local[0, :3]))
    return key, local, size


def _lift_clear(plan, frame, arm, token, route):
    """Prefer entries allowing a straight pickup. Only measured contact can bind the real load."""
    i = 0 if arm == "left" else 7
    row = frame.row.copy()
    q = route.rows[-1]
    row[i:i + 6] = q
    if route.opening is not None:
        row[i + 6] = aperture.planned_ratio(route.opening)
    # Keep the wider pre-contact finger envelope for the preview.
    held = payload(plan.kin, arm, q, token, frame.items[token])
    world = replace(frame.world, held=frame.world.held | {arm: held},
                    objects=tuple(o for o in frame.world.objects if o.name != token))
    tool = plan.fk(arm, q)
    try:
        rows = plan.cartesian(arm, q, tool[:3, 3] + [0, 0, LIFT], tool[:3, :3], "line", gentle=True)
    except ValueError:
        return False
    return check_path(plan.kin, world, row, {arm: rows}).ok


@dataclass(frozen=True)
class Cylinder:
    center: tuple
    diameter: float
    bottom: float
    top: float  # top of straight, grippable wall, excluding shoulder/rim
    rim: float
    balance: float
    pad: tuple
    height: float | None = None
    contact_offset: float = 0.

    @classmethod
    def observed(cls, item, *, height=None, arm=None):
        center = tuple(item["center"])
        diameter, h = max(item["size"][:2]), item["size"][2]
        bottom, rim = center[2] - h / 2, center[2] + h / 2
        if height is not None and not bottom <= height <= rim:
            raise ValueError("抓取高度超出物体")
        pad = finger_half()
        # A short observed wall still admits a centred grasp. The checked
        # path, including the table, decides which orientations fit.
        if height is None and h < 2 * (pad[2] + PLAN_MARGIN):
            height = center[2]
        reach, forward = finger_depths()
        # Keep the observed body in place. If a centred TCP would crowd the
        # mounts, aim the forward pad contact surfaces at the cylinder axis.
        offset = forward if diameter / 2 + PLAN_MARGIN > reach else 0.
        offset = max(offset, aux_backoff(arm, diameter / 2, (1., 0., 0.)))
        return cls(center, diameter, bottom, rim, rim, center[2], pad, height, offset)

    def sample(self, u):
        """Map a unit cube to azimuth, inclination, height, standoff and entry slope."""
        # Bias the distribution towards shallow angles but cover the full azimuth.
        yaw, pitch = np.pi * (2 * u[0] - 1) ** 3, (np.pi / 2) * (2 * u[1] - 1) ** 3
        radial = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        closing = np.array([-radial[1], radial[0], 0.0])
        up = np.array([0.0, 0.0, 1.0])
        axis = np.cos(pitch) * radial - np.sin(pitch) * up
        # Both pads must fit the straight wall, even when inclined.
        half = self.pad[0] * abs(np.sin(pitch)) + self.pad[2] * np.cos(pitch)
        low, high = self.bottom + half + PLAN_MARGIN, self.top - half - PLAN_MARGIN
        if self.height is not None:
            z = self.height
        elif low > high:
            raise ValueError("直壁高度不足")
        else:
            z = low + u[2] * (high - low)
        position = np.array([*self.center[:2], z]) - self.contact_offset * radial
        slope = u[4] * np.pi / 2
        # The offset runs from contact back to the pregrasp, on the palm side.
        back = -np.cos(slope) * radial + np.sin(slope) * up
        # Clear the shell radially or clear the top. The direction of the
        # straight insertion need not coincide with the wrist's forward axis.
        radial_gap = self.diameter / 2 + np.hypot(self.pad[0], self.pad[2]) + PLAN_MARGIN
        above = self.rim - z + half + PLAN_MARGIN
        minimum = min(radial_gap / max(np.cos(slope), 1e-8), above / max(np.sin(slope), 1e-8))
        distance = minimum + u[3] * self.diameter
        return Grasp(tuple(position), tuple(axis), tuple(closing), self.diameter, tuple(distance * back))

    def nominal(self):
        low, high = self.bottom + self.pad[2] + PLAN_MARGIN, self.top - self.pad[2] - PLAN_MARGIN
        z = self.balance if low > high else np.clip(self.balance, low, high)
        if self.height is not None:
            z = self.height
        return Grasp(
            (self.center[0] - self.contact_offset, self.center[1], float(z)),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            self.diameter,
            (-0.105, 0.0, 0.0),
        )


@dataclass(frozen=True)
class Candidate:
    grasp: Grasp
    score: float


def joint_cost(kin, arm, q):
    """Dimensionless joint-limit and singularity penalty for one configuration."""
    lo, hi = kin.limits(arm)
    margin = np.minimum(q - lo, hi - q) / (hi - lo)
    _, jac = kin.fk_and_jacobian(arm, q)
    scaled = jac.copy()
    scaled[3:] *= 0.15
    sigma = np.linalg.svd(scaled, compute_uv=False)[-1]
    return float(0.02 / (0.02 + max(0.0, margin.min())) + 0.01 / (0.01 + sigma))


def path_cost(kin, paths, clearance):
    """Score synchronized paths after collision checks, including their worst joint posture."""
    n = max(map(len, paths.values()), default=0)
    cost = n / HZ + 0.3 * max(0.0, 1 - clearance / CLEARANCE_CAP)
    for arm, path in paths.items():
        variation = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        acceleration = np.diff(path, n=2, axis=0) * HZ**2
        smooth = np.mean(acceleration**2) if len(acceleration) else 0.0
        samples = path[np.linspace(0, n - 1, min(n, 5), dtype=int)]
        cost += 0.1 * variation + 0.03 * smooth + 0.25 * max(joint_cost(kin, arm, q) for q in samples)
    return float(cost)


def proposals(cylinder, frame, arm, cancelled, *, expand=False, token=None):
    """Cheap geometric ranking and local refinement before solving any IK."""
    points = frame.world.collision_cloud(token).data
    points = points[np.linalg.norm(points - cylinder.center, axis=1) < 0.46]
    lo, hi = frame.world.fixture_bounds
    if len(lo):
        near = np.linalg.norm(np.clip(cylinder.center, lo, hi) - cylinder.center, axis=1) < .46
        points = np.vstack((points, (lo[near] + hi[near]) / 2))
        radii = (hi[near] - lo[near]) / 2
    ratio = frame.row[6 if arm == "left" else 13]
    opening = ratio * frame.world.stroke if frame.world.stroke is not None else aperture.available(ratio)
    if opening + 1e-12 < cylinder.diameter + aperture.GRASP_MARGIN:
        raise ValueError(f"{arm} 开度不足")
    pad = np.asarray(cylinder.pad)

    def score(grasp):
        if cancelled():
            raise InterruptedError("抓取规划已取消")
        rotation = grasp.rotation
        travel = grasp.pregrasp - grasp.position
        tilt = abs(grasp.approach[2])
        balance = abs(grasp.position[2] - cylinder.balance) / (cylinder.top - cylinder.bottom)
        cost = 2 * balance + tilt + np.linalg.norm(travel) + 0.12 * (1 - grasp.approach[0])
        if len(points):
            # Broad phase only. The chosen paths still undergo the actual
            # complete mesh, peer, payload and finger sweep checks.
            local = (points - grasp.position) @ rotation
            extents = radii @ abs(rotation) if len(lo) else None
            d = travel @ rotation
            local[:, 1] = abs(local[:, 1])
            mid = opening / 2 + pad[1]
            gap = np.inf
            for center, half in (([0, mid, 0], pad), ([-0.09, 0, 0.04], [0.046, 0.04, 0.075])):
                # Swept AABB in the tool frame.
                delta = abs(local - (center + d / 2)) - (half + abs(d) / 2)
                if extents is not None and len(extents):
                    delta[-len(extents):] -= extents
                gap = min(gap, delta.max(axis=1).min())
            cost += 3 * max(0.0, (0.04 - gap) / 0.04) ** 2
        return float(cost)

    def objective(u):
        try:
            return score(cylinder.sample(u))
        except ValueError:
            return 1e4

    nominal = cylinder.nominal()
    vertical = replace(nominal, entry_offset=(0.0, 0.0, cylinder.rim + pad[2] + 0.02 - nominal.position[2]))
    pool = [Candidate(g, score(g)) for g in (nominal, vertical)]
    # A deterministic Sobol sequence makes replays independent of process RNG.
    sequence = qmc.Sobol(5, scramble=False)
    samples = sequence.random_base2(6)
    if expand:
        samples = sequence.random_base2(6)
        pool.clear()
    seeds = sorted(samples, key=objective)
    for u in seeds[:3]:
        result = minimize(
            objective, u, method="Powell", bounds=[(0, 1)] * 5, options={"maxfev": 55, "xtol": 0.002}
        )
        seeds.append(result.x)
    for u in seeds:
        try:
            grasp = cylinder.sample(u)
        except ValueError:
            continue
        pool.append(Candidate(grasp, score(grasp)))
    return sorted(pool, key=lambda c: c.score)


def shortlist(plan, frame, arm, token, cylinder, cancelled, reject=None, *, expand=False, failures=None):
    """Reserve distinct feasible grasp basins for the joint task search."""
    i = 0 if arm == "left" else 7
    pool = proposals(cylinder, frame, arm, cancelled, expand=expand, token=token)
    result = []
    # Always keep a feasible reference; reserve some slots for other
    # wrist orientations before considering more entries with the same pose.
    nominal = cylinder.nominal()
    pool.sort(key=lambda c: c.grasp != nominal)
    diverse, similar = [], []
    for candidate in pool:
        axis = candidate.grasp.approach
        if any(np.linalg.norm(np.subtract(axis, c.grasp.approach)) < 0.08 for c in diverse):
            similar.append(candidate)
        else:
            diverse.append(candidate)
    pool = diverse[:3] + sorted(diverse[3:] + similar, key=lambda c: c.score)
    for candidate in pool:
        if cancelled():
            raise InterruptedError("抓取规划已取消")
        g = candidate.grasp
        if any(
            np.linalg.norm(np.subtract(g.approach, c.grasp.approach)) < 0.055
            and abs(g.position[2] - c.grasp.position[2]) < 0.006
            and np.linalg.norm(g.pregrasp - c.grasp.pregrasp) < 0.025
            for c in result
        ):
            continue
        check = None
        try:
            q = plan.solve(arm, frame.row[i : i + 6], np.asarray(g.position), g.rotation)
            pre = plan.solve(arm, q, g.pregrasp, g.rotation)
            check = check_path(plan.kin, frame.world, frame.row, {arm: np.stack((pre, q))}, target=token)
            if not check.ok:
                raise ValueError(check.reason)
        except ValueError as exc:
            if reject is not None:
                reject(arm, "抓取端点", str(exc))
            if failures is not None:
                failures.append(Route(g, None, check.clearance if check else 0., str(exc),
                                      reachable=check is not None, collision=check))
            continue
        cost = candidate.score + joint_cost(plan.kin, arm, q) + 0.2 * np.linalg.norm(q - pre)
        result.append(replace(candidate, score=float(cost)))
        if len(result) >= 6:
            break
    return sorted(result, key=lambda c: c.score)


def grasp_routes(plan, frame, arm, token, cancelled, *, approach=None, closing=None, height=None):
    """Plan on an immutable observation. Only the endpoint filter assumes the planned opening."""
    item = frame.items[token]
    if frame.world.table is None:
        raise ValueError("未识别桌面")
    if (item["shape"] != "cylinder" or approach is not None or closing is not None
            or frame.world.stroke is not None):
        poses = candidates(item, approach=approach, closing=closing, height=height, arm=arm)
        routes = [approach_path(plan, frame, arm, token, g, cancelled) for g in poses]
        return sorted(routes, key=lambda r: (r.rows is None, not r.reachable,
                                             len(r.rows) if r.rows is not None else 0, -r.clearance))

    cylinder = Cylinder.observed(item, height=height, arm=arm)
    index = 6 if arm == "left" else 13
    needed = cylinder.diameter + aperture.GRASP_MARGIN
    trial = frame
    if aperture.available(frame.row[index]) < needed:
        if needed > aperture.MAX_WIDTH + 1e-12:
            return [approach_path(plan, frame, arm, token, cylinder.nominal(), cancelled)]
        row = frame.row.copy()
        row[index] = aperture.planned_ratio(aperture.command_for(needed, extra=.002))
        trial = replace(frame, row=row)

    failed, feasible = [], []
    for expand in (False, True):
        pool = shortlist(plan, trial, arm, token, cylinder, cancelled, expand=expand, failures=failed)
        for candidate in pool:
            route = approach_path(plan, frame, arm, token, candidate.grasp, cancelled)
            if route.rows is None:
                failed.append(route)
            else:
                route = replace(route, lift_clear=_lift_clear(plan, frame, arm, token, route))
                cost = candidate.score + path_cost(plan.kin, {arm: route.rows}, route.clearance)
                feasible.append((cost, route))
        if any(r.lift_clear for _, r in feasible):
            break
    failed.sort(key=lambda r: (not r.reachable, -r.clearance))
    ranked = [r for _, r in sorted(feasible, key=lambda pair: (not pair[1].lift_clear, pair[0]))]
    return (ranked + failed)[:8]


def paired(left, right, *, score=lambda c: c.score):
    """Interleave combinations so one difficult arm cannot monopolize the budget."""
    pairs = sorted(product(left, right), key=lambda p: score(p[0]) + score(p[1]))
    first = pairs[0]
    yield first
    # Vary both wrists before spending the remaining budget on near duplicates.
    different = next(((l, r) for l, r in pairs if l != first[0] and r != first[1]), None)
    if different is not None:
        yield different
    for pair in pairs[1:]:
        if pair != different:
            yield pair
