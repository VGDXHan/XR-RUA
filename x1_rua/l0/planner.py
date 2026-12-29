"""Cartesian paths in lift_link, metres. Joint positions and rotations in radians."""

from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..config import HZ
from .geometry import check_path
from .joint_planner import plan_joint
from .kinematics import X1BimanualKinematics
from .routing import CELL, DEFAULT_ROUTING, MAX_INTERVALS, Polyline, detour


class RouteBlocked(ValueError):
    """Keep the rejected direct path's witness when rerouting also fails."""

    def __init__(self, message, check):
        super().__init__(message)
        self.check = check


class WaypointError(ValueError):
    """IK failed at a Cartesian waypoint, before interpolation or rate checks."""

    def __init__(self, message, point=None):
        super().__init__(message)
        self.point = point


def rotation_error(a, b):
    return Rotation.from_matrix(a @ b.T).as_rotvec()


def smooth(t):
    return t**3 * (10 + t * (-15 + 6 * t))


def interpolate(a, b, gentle=False):
    delta = b - a
    seconds = max(0.32, 1.88 * np.max(abs(delta)) / 0.85, np.sqrt(5.8 * np.max(abs(delta)) / 3))
    return (
        a
        + smooth(np.linspace(0, 1, 1 + int(np.ceil(seconds * HZ * (2 if gentle else 1)))))[:, None] * delta
    )


class Planner:
    def __init__(self, options=DEFAULT_ROUTING):
        self.options = options
        self.kin = X1BimanualKinematics()

    def fk(self, side, q):
        return self.kin.fk_and_jacobian(side, q)[0]

    def solve(self, side, seed, xyz, rot):
        lo, hi = self.kin.limits(side)

        def residual(q):
            t = self.fk(side, q)
            return np.r_[t[:3, 3] - xyz, 0.15 * rotation_error(t[:3, :3], rot)]

        # At zero J2 and J3 start on their bounds. The first trust-region step
        # can be tiny enough to trip the relative cost test before IK progresses.
        result = least_squares(
            residual, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=45, gtol=1e-7, ftol=None
        )
        pos = np.linalg.norm(result.fun[:3])
        turn = np.linalg.norm(result.fun[3:]) / 0.15
        if pos > 0.004 or turn > 0.04:
            raise ValueError(
                f"{side} IK failed at {np.round(xyz, 3)} "
                f"(residual {pos * 1000:.1f} mm, {np.degrees(turn):.1f} deg)"
            )
        return result.x

    def cartesian(self, arm, q, xyz, rot, path, gentle=False, arc=None):
        if path not in ("swing", "line", "auto"):
            raise ValueError("Expected line, swing or auto")
        if path == "swing":
            return interpolate(q, self.solve(arm, q, xyz, rot), gentle)
        t = self.fk(arm, q)
        route = Polyline([t[:3, 3], xyz])
        return self._track(arm, q, t, route, rot, gentle, adaptive=path == "auto" and arc is None, arc=arc)

    def direct(self, arm, row, xyz, rot, *, exact=None, gentle=False):
        """Build an unchecked candidate, also used for simultaneous pair validation."""
        i = 0 if arm == "left" else 7
        q = row[i : i + 6]
        if exact is not None:
            return interpolate(q, exact, gentle)
        return self.cartesian(arm, q, xyz, rot, "auto", gentle)

    def route(self, arm, row, xyz, rot, world, *, cancelled, gentle=False, grips=None, exact=None):
        """Checked free motion. Exact joints pin a grasp branch, home or playback entry."""
        if cancelled():
            raise InterruptedError("规划已取消")
        if self.options.backend == "joint":
            try:
                return plan_joint(
                    self, arm, row, xyz, rot, world,
                    cancelled=cancelled, gentle=gentle, grips=grips, exact=exact,
                )
            except ValueError as exc:
                raise RouteBlocked(str(exc), None) from exc
        i = 0 if arm == "left" else 7
        q = row[i : i + 6]
        try:
            rows = self.direct(arm, row, xyz, rot, exact=exact, gentle=gentle)
        except WaypointError as exc:
            reason = str(exc)
            check = None
        else:
            check = check_path(self.kin, world, row, {arm: rows}, grips)
            if check.ok:
                # For a free Cartesian move, compare the direct path with
                # A* on the same cost field. Exact joint targets are pinned.
                if (
                    exact is None
                    and self.options.inflation_mm
                    and self.options.inflation_weight
                    and np.linalg.norm(xyz - self.fk(arm, q)[:3, 3]) > 2 * CELL
                ):
                    try:
                        alternative = self._search_curve(
                            arm,
                            row,
                            xyz,
                            rot,
                            world,
                            cancelled,
                            gentle,
                            grips,
                            exact,
                            self.options,
                            direct_ok=True,
                        )
                    except ValueError:
                        alternative = None
                    if alternative is not None:
                        return (*alternative, "astar")
                return rows, check, "direct"
            reason = check.reason
        try:
            return self.reroute(
                arm, row, xyz, rot, world, cancelled=cancelled, gentle=gentle, grips=grips, exact=exact
            )
        except ValueError as exc:
            raise RouteBlocked(f"{reason}；{exc}", check) from exc

    def reroute(self, arm, row, xyz, rot, world, *, cancelled, gentle=False, grips=None, exact=None):
        """Replan a rejected motion with whole-arm feedback to the TCP search."""
        if self.options.backend == "joint":
            return plan_joint(
                self, arm, row, xyz, rot, world,
                cancelled=cancelled, gentle=gentle, grips=grips, exact=exact,
            )
        rows, check = self.avoid(
            arm, row, xyz, rot, world, cancelled=cancelled, gentle=gentle, grips=grips, exact=exact
        )
        return rows, check, "astar"

    def avoid(self, arm, row, xyz, rot, world, *, cancelled, gentle=False, grips=None, exact=None):
        # A costly but feasible narrow passage remains usable when the
        # lower-cost TCP route fails whole-arm IK or collision checks.
        options = self.options
        try:
            return self._search_curve(arm, row, xyz, rot, world, cancelled, gentle, grips, exact, options)
        except ValueError:
            if not options.inflation_mm or not options.inflation_weight:
                raise
        return self._search_curve(
            arm, row, xyz, rot, world, cancelled, gentle, grips, exact, replace(options, inflation_weight=0)
        )

    def _search_curve(
        self, arm, row, xyz, rot, world, cancelled, gentle, grips, exact, options, *, direct_ok=False
    ):
        grips = grips or {}
        i = 0 if arm == "left" else 7
        q = row[i : i + 6]
        t = self.fk(arm, q)
        start = t[:3, 3]
        exclusions = []
        for _ in range(5):
            points, widths = detour(
                self.kin,
                arm,
                row,
                world,
                start,
                xyz,
                grips,
                cancelled,
                exclusions=exclusions,
                options=options,
                direct_ok=direct_ok,
            )
            if direct_ok and len(points) == 2:
                return None
            rejected = None
            radius = 2 * CELL
            for factor in (1.0, 0.5, 0.0) if widths.any() else (1.0,):
                route = Polyline(points, widths * factor)
                try:
                    rows = self._track(arm, q, t, route, rot, gentle, adaptive=True, cancelled=cancelled)
                except WaypointError as exc:
                    reason, rejected = str(exc), exc.point
                    if rejected is not None:
                        break
                    continue
                except ValueError as exc:
                    reason = str(exc)
                    continue
                if exact is not None:
                    rows = np.vstack((rows, interpolate(rows[-1], exact, gentle)[1:]))
                probe = np.empty((2 * len(rows) - 1, 6))
                probe[::2], probe[1::2] = rows, (rows[:-1] + rows[1:]) / 2
                check = check_path(self.kin, world, row, {arm: probe}, grips)
                if check.ok:
                    return rows, check
                reason = check.reason
                if check.sample is not None:
                    rejected = self.fk(arm, probe[check.sample])[:3, 3]
                    radius = max(2 * CELL, CELL - check.clearance)
                    # A deep collision cannot be fixed by shrinking this blend.
                    if check.clearance < -widths.max(initial=0) / 3:
                        break
            if direct_ok or rejected is None:
                break
            distance = min(np.max(abs(rejected - x)) for x in (start, xyz))
            radius = min(distance * 0.8, radius)
            if radius < CELL / 2:
                break
            exclusions.append((rejected, radius))
        raise ValueError(f"A* 绕行未通过：{reason}")

    def _track(self, arm, q, t, route, rot, gentle, *, adaptive, arc=None, cancelled=None):
        omega = rotation_error(rot, t[:3, :3])
        angle = np.linalg.norm(omega)
        if adaptive:
            grid = route.grid(angle)
        else:
            count = max(2, int(np.ceil(max(route.length / 0.018, angle / 0.08))))
            if count > MAX_INTERVALS:
                raise ValueError("IK 采样点超过上限")
            grid = np.linspace(0, 1, count + 1)
        lo, hi = self.kin.limits(arm)
        solved = {0.0: q}
        for _ in range(5):
            if len(grid) > MAX_INTERVALS + 1:
                raise ValueError("IK 采样点超过上限")
            turns = Rotation.from_rotvec(grid[:, None] * omega).as_matrix()
            pts = route.positions(grid) if arc is None else arc + turns @ (t[:3, 3] - arc)
            knots = [q]
            for i, u in enumerate(grid[1:], 1):
                if cancelled and cancelled():
                    raise InterruptedError("规划已取消")
                if u not in solved:
                    try:
                        solved[u] = self.solve(arm, knots[-1], pts[i], turns[i] @ t[:3, :3])
                    except ValueError as exc:
                        if i == len(grid) - 1:
                            raise WaypointError(f"Endpoint: {exc}") from exc
                        # Diagnostic only. Never substitute a joint-space move for a failed path.
                        try:
                            self.solve(arm, q, route.points[-1], rot)
                        except ValueError as end_error:
                            endpoint = f"endpoint: {end_error}"
                        else:
                            endpoint = "endpoint IK solved, path failed"
                        raise WaypointError(
                            f"Waypoint {i}/{len(grid) - 1}: {exc}. {endpoint}", pts[i]
                        ) from exc
                knots.append(solved[u])
            # PCHIP preserves the same IK knots when the cubic overshoots joint limits.
            for curve in (CubicSpline, PchipInterpolator):
                spline = curve(grid, knots)
                samples = None
                if len(route.points) > 2:
                    samples = self._time_law(spline, route.length, omega, gentle)
                    rows = spline(samples)
                else:
                    rows = self._sample(spline, route.length, omega, gentle)
                if (rows >= lo - 0.001).all() and (rows <= hi + 0.001).all():
                    rows = np.clip(rows, lo, hi)
                    if self._rate_ratio(rows) <= 1:
                        break
            else:
                raise ValueError("Path leaves joint limits or exceeds joint rates")
            if not adaptive:
                return rows
            extra = self._refine(arm, route, t, omega, grid, spline, rows, samples)
            if not len(extra):
                return rows
            grid = np.sort(np.r_[grid, extra])
        raise ValueError("IK 路径误差未收敛")

    def _refine(self, arm, route, t, omega, grid, spline, rows, samples=None):
        # Measure the commanded path and probe each IK interval between commands.
        u = np.linspace(grid[:-1], grid[1:], 8, endpoint=False).ravel()
        joints = np.vstack((rows, spline(u)))
        if samples is None:
            samples = smooth(np.linspace(0, 1, len(rows)))
        u = np.r_[samples, u]
        actual = np.stack([self.fk(arm, q) for q in joints])
        goal = Rotation.from_rotvec(u[:, None] * omega).as_matrix() @ t[:3, :3]
        pos = np.linalg.norm(actual[:, :3, 3] - route.positions(u), axis=1)
        angle = Rotation.from_matrix(actual[:, :3, :3] @ goal.transpose(0, 2, 1)).magnitude()
        error = np.zeros(len(grid) - 1)
        idx = np.searchsorted(grid[1:], u).clip(0, len(error) - 1)
        np.maximum.at(error, idx, np.maximum(pos / 0.002, angle / 0.02))
        # 4..40 mm continuously, with 2 mm or 0.02 rad as the half-range error.
        step = 0.004 + 0.036 / (1 + error**2)
        length = np.diff(grid) * route.length
        split = ((error > 0.25) & (length > step)) | (error > 2)
        if np.any(split & (length < 0.008) & (np.diff(grid) * np.linalg.norm(omega) < 0.02)):
            raise ValueError("IK 轨迹超出位置或姿态误差限制")
        return (grid[:-1] + grid[1:])[split] * 0.5

    @staticmethod
    def _rate_ratio(rows):
        velocity = np.max(np.abs(np.diff(rows, axis=0))) * HZ
        acceleration = np.max(np.abs(np.diff(rows, n=2, axis=0))) * HZ**2
        return max(velocity / 1.1, np.sqrt(acceleration / 4))

    def _time_law(self, spline, distance, omega, gentle):
        """Forward/backward speed limits along the geometric spline, sampled at HZ."""
        # For q(u), q_ddot = q'' * u_dot^2 + q' * u_ddot. Reserve half of
        # the joint acceleration budget for each term, then verify the commands.
        u = np.linspace(spline.x[:-1], spline.x[1:], 8, endpoint=False).T.ravel()
        u = np.r_[u, 1.0]
        du = np.diff(u)
        slope = np.maximum(abs(spline(u, 1)).max(1), 1e-8)
        bend = np.maximum(abs(spline(u, 2)).max(1), 1e-8)
        cruise = 1 / max(distance / 0.18, np.linalg.norm(omega) / 1.1, 0.4)
        speed2 = np.minimum(np.minimum(cruise, 1.1 / slope) ** 2, 2 / bend)
        speed2[[0, -1]] = 0
        delta = 4 * du / np.maximum(slope[:-1], slope[1:])
        for i, dv in enumerate(delta):
            speed2[i + 1] = min(speed2[i + 1], speed2[i] + dv)
        for i in reversed(range(len(delta))):
            speed2[i] = min(speed2[i], speed2[i + 1] + delta[i])
        speed = np.sqrt(speed2)
        dt = 2 * du / (speed[:-1] + speed[1:])
        time = np.r_[0.0, dt.cumsum()]
        ticks = int(np.ceil(time[-1] * HZ * (1.6 if gentle else 1)))
        # Smooth the time parameter, never the collision-checked joint
        # positions. Non-negative weights preserve traversal order.
        window = round(0.08 * HZ * self.options.smoothness)
        weights = np.hanning(2 * window + 3)[1:-1]
        while ticks + 2 * window <= 30 * HZ:
            t = np.linspace(0, time[-1], ticks + 1)
            k = np.searchsorted(time[1:], t).clip(max=len(dt) - 1)
            elapsed = t - time[k]
            samples = u[k] + elapsed * (speed[k] + 0.5 * elapsed * np.diff(speed)[k] / dt[k])
            samples[-1] = 1.0
            if window:
                padded = np.pad(samples, 2 * window, mode="edge")
                samples = np.convolve(padded, weights / weights.sum(), mode="valid")
                samples[-1] = 1.0
            rows = spline(samples)
            ratio = self._rate_ratio(rows)
            jerk = np.max(abs(np.diff(rows, n=3, axis=0))) * HZ**3
            ratio = max(ratio, np.cbrt(jerk * self.options.smoothness / 60))
            if ratio <= 1:
                return samples
            ticks = max(ticks + 1, int(np.ceil(ticks * ratio)))
        raise ValueError("Discontinuous IK branch. Try another approach.")

    @staticmethod
    def _sample(spline, distance, omega, gentle):
        seconds = max(0.4, 1.88 * distance / 0.18, np.linalg.norm(omega) * 1.88 / 1.1)
        probe = spline(smooth(np.linspace(0, 1, 201)))
        vmax = np.max(np.abs(np.diff(probe, axis=0))) * 200
        amax = np.max(np.abs(np.diff(probe, n=2, axis=0))) * 200**2
        seconds = max(seconds, vmax / 1.1, np.sqrt(amax / 4)) * (1.6 if gentle else 1)
        # The 201-point estimate can miss a turn. Verify the actual 50 Hz samples.
        ticks = int(np.ceil(seconds * HZ))
        while ticks <= 30 * HZ:
            rows = spline(smooth(np.linspace(0, 1, ticks + 1)))
            ratio = Planner._rate_ratio(rows)
            if ratio <= 1:
                return rows
            ticks = max(ticks + 1, int(np.ceil(ticks * ratio)))
        raise ValueError("Discontinuous IK branch. Try another approach.")
