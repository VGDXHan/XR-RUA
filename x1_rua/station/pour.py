"""Pour what one hand holds into an open vessel, which the other hand holds or which stands on the table, as one action.

Plan the relative turn at the receiving rim first. Place that motion in the shared workspace and review the
approach and complete turn with MoveIt before either hand moves. At the ready pose, measure
the held opening and plan the turn again with the receiving hand stationary.
"""

from collections import deque
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import cache
from itertools import islice
from threading import Event, Lock
from time import monotonic

import numpy as np
from rua_harness.kernel.host import CallFailed
from scipy.spatial.transform import Rotation

from ..config import ARMS, HZ
from ..l0 import motion
from ..l0.device import Paused
from ..l0.planner import rotation_error
from ..l1.follow import BRAKE
from ..l1.plan_view import planning_view
from ..l1.robot import joints
from ..l1.scene import JOINT_TOLERANCE, MAX_AGE
from ..l1.self_filter import robot_pixels
from ..l1.tracking import robot_boxes
from ..tasks.cocktail.poses import FLANGE_TCP, pose
from .coordinator import Retraced
from .fill import scale
from .level import BINS, Level
from .motion import ANGLE_TOLERANCE_DEG, POSITION_TOLERANCE_MM, Aim
from .pour_path import PROBE_RATE, STEP, LevelPath, PourPath, pace_for_return
from .rim import held_rim, rim_center

READY = np.radians(75)  # timed and calibrated pours keep their original lip check
HORIZONTAL = np.pi / 2  # vessel axis perpendicular to gravity
DEFAULT_TILT = np.radians(85)
CHECK = np.pi / 4  # one radius of freeboard in an upright cylinder reaches its rim at this tilt
METERED = np.radians(95)  # requested ceiling, five degrees beyond horizontal
BRAKE_S = BRAKE / HZ
FULL = np.radians(102)  # keep the timed and flow-calibrated pour at its original angle
FLOW = 0.245  # Modelled jet speed in m/s. A measured jet_m_s in the vessel data supersedes it.
GRAVITY = 9.81
FLOW_SEEN = "已见流，回倾止流"
DRAIN_S = 3.0  # for a vessel nobody has timed
# Middle of the mouth over the rim. The lowest one that leaves room between the hands, because the jet spreads as it falls.
ABOVE = (0.06, 0.065, 0.07, 0.075, 0.08, 0.085, 0.09)  # 5 mm steps within the original height range
GAP = 0.003  # smallest modelled gap during the turn, the error of the model
# The same between both arms and what they hold, where errors in the size and the grip of two bodies add up. Not more
# because the reachable places of the recorded pours left at most 18 mm.
ARMS_GAP = 0.015
SLEW = STEP / (2 * BRAKE_S)  # closed-loop corrections after the probe
SEARCH_S = 12.0
LIFTED_M = 0.02  # a held body less far above where it was taken still stands there
BATCH = 8  # so many places that may do are compared by how far the joints travel
LOOKS = 7  # samples of a turn for the first look at the hands
TURNED_M = 0.1  # a radian of twist counts as much as this way of the hand
# A wrist that turns a full shaker stays up to 8 degrees behind, measured on 2026-12-25. More is no friction.
BEHIND = np.radians(ANGLE_TOLERANCE_DEG)
UP = np.array([0.0, 0.0, 1.0])
# Places to try, around the middle between both vessels and above the table.
FORWARD = (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10)
SIDEWAYS = (-0.24, -0.16, -0.08, 0.0, 0.08, 0.16, 0.24)
LIFT = (0.08, 0.15, 0.22)
DIRECTIONS = np.radians(np.arange(0, 360, 30))
TWISTS = np.radians((0, -20, 20, -40, 40, -60, 60))  # the hand may stand anywhere around an upright vessel
# Search the original wrist range in finer steps. Turn the hand and the pouring plane together.
SPOUT_TWISTS = np.union1d(TWISTS, np.radians(np.arange(-60, 61, 6)))
OFF_SPOUT = np.radians((0, -6, 6, -12, 12))  # existing envelope, within 15° of the lowest point


@dataclass(frozen=True)
class Vessel:
    """A body as it is now: where the TCP is on it, its orientation once upright with the hand as it is, its middle."""

    tcp: np.ndarray | None  # none for a body that stands on the table
    height: float
    upright: np.ndarray
    center: np.ndarray
    spout: float | None = None  # radians from straight ahead once it is upright. None pours over any point of the rim
    lip: float = 0.0  # from the middle of the mouth to the spout
    jet_m_s: float = FLOW
    radius: float = 0.0  # inscribed radius, including when the mouth has no preferred direction

    @classmethod
    def held(cls, plan, arm, row, held, spout=None):
        """`spout` is where it pointed when the hand took the body. The axes of a held body are those of that moment."""
        _, local, size = held
        body_tcp = np.linalg.inv(local) @ FLANGE_TCP
        body = plan.fk(arm, joints(row, arm)) @ np.linalg.inv(body_tcp)
        turn, _ = Rotation.align_vectors(UP, body[:3, 2])
        upright = turn.as_matrix() @ body[:3, :3]
        if spout is not None:
            x, y, _ = upright @ [np.cos(spout), np.sin(spout), 0]
            spout = float(np.arctan2(y, x))
        return cls(body_tcp, float(size[2]), upright, body[:3, 3], spout,
                   0.0 if spout is None else float(size[0]) / 2, radius=min(size[:2]) / 2)

    def hand(self, center, rotation):
        return pose(center, rotation) @ self.tcp

    def ways(self):
        """Direction to pour in, twist of the hand about the vertical, how far the direction lies beside the spout."""
        if self.spout is None:
            return [(direction, twist, 0.0) for direction in DIRECTIONS for twist in TWISTS]
        return [(self.spout + twist + off, twist, off) for off in OFF_SPOUT
                for twist in (SPOUT_TWISTS if off == 0 else TWISTS)]


def lead(tilt, above, speed=FLOW):
    """Horizontal flight between the spout and the rim."""
    down = -speed * np.cos(tilt)
    return speed * np.sin(tilt) * (np.sqrt(down**2 + 2 * GRAVITY * above) - down) / GRAVITY


def lip_check(limit):
    return READY if limit == FULL else CHECK


def turn(vessel, rotation, rim, direction, begin, end, above=ABOVE[0], off=0.0, correction=0.0, limit=FULL):
    """Hand poses while the vessel tilts from `begin` to `end`.

    The return follows this same path in reverse. First catch the tail of the jet over the rim, then withdraw
    to the side as the mouth swings away. The complete withdrawal is checked together with the turn.
    """
    ahead = np.array([np.cos(direction), np.sin(direction), 0.0])
    # An off-axis spout also displaces the jet sideways. Account for both components of the lip.
    forward = vessel.lip * np.cos(off)
    side = np.cross(UP, ahead)
    target = rim + [0, 0, above] + side * vessel.lip * np.sin(off)

    def middle(tilt):
        flowing = (HORIZONTAL + FULL) / 2 if limit == FULL else tilt
        # Check the lip earlier without lowering the vessel bottom towards the table.
        # Below the old check angle keep the original centre height and use the longer fall.
        lift = 0. if limit == FULL else vessel.height / 2 * max(0., np.cos(tilt) - np.cos(READY))
        back = lead(flowing, above + lift - forward * np.sin(flowing), vessel.jet_m_s) + forward * np.cos(flowing)
        return target + UP * lift - ahead * back - vessel.height / 2 * (np.sin(tilt) * ahead + np.cos(tilt) * UP)

    check = lip_check(limit)
    beside, poses = middle(check), []
    for tilt in np.linspace(begin, end, max(1, int(np.ceil(abs(end - begin) / STEP))) + 1):
        if tilt <= check:
            # Leave one centre-to-mouth length of extra room when upright. Start withdrawing gently,
            # only as the horizontal reach of the mouth shrinks.
            retreat = 1 - np.sin(tilt) / np.sin(check)
            center = beside - ahead * (vessel.height / 2 * retreat**2)
        else:
            center = middle(tilt)
        attitude = Rotation.from_rotvec(side * tilt).as_matrix() @ rotation
        if correction:
            # Complete the correction by the first pouring angle.
            aligned = HORIZONTAL if limit == FULL else READY
            fraction = np.clip((tilt - check) / (aligned - check), 0, 1)
            attitude = attitude @ Rotation.from_rotvec(-UP * correction * fraction).as_matrix()
        hand = vessel.hand(center, attitude)
        poses.append((hand[:3, 3], hand[:3, :3]))
    return poses


@dataclass(frozen=True)
class Place:
    joints: dict  # of each arm that moves, with the full vessel upright beside the other one
    rotation: np.ndarray  # of the upright full vessel
    direction: float
    off: float  # between the direction and the spout
    above: float  # spout over the rim
    travel: float
    hands: tuple  # places with the same value have the hands and the vessels alike relative to each other
    between: float = 0.0  # reviewed minimum after measuring the receiving rim

    def corrected(self, shift):
        """Compensate at the lip. Only roll the wrist for the part outside the planned angle range."""
        error = self.off - shift
        residual = np.clip(error, OFF_SPOUT.min(), OFF_SPOUT.max())
        return replace(self, off=residual), residual - error


@dataclass(frozen=True, eq=False)
class RelativeTurn:
    """Receiving rim at the origin, jet along +X. No robot base or joint coordinates."""

    above: float
    off: float
    centers: np.ndarray
    axes: np.ndarray

    def poses(self, source, rim, direction, rotation):
        """Carry the entire local turn to a common yaw and position, then apply the measured grasp."""
        yaw = Rotation.from_rotvec(UP * direction).as_matrix()
        axes = yaw @ self.axes @ yaw.T @ rotation
        xyz = rim + self.centers @ yaw.T + axes @ source.tcp[:3, 3]
        return list(zip(xyz, axes @ source.tcp[:3, :3]))

    def wrist_spread(self, source, cup, ways, receiving):
        """Prefer grips that keep both wrists apart through the turn. MoveIt checks the actual links."""
        direction, twist, _ = np.array(ways).T

        def wrist(vessel, angles):
            flange = vessel.upright @ (vessel.tcp @ np.linalg.inv(FLANGE_TCP))[:3, 3]
            return Rotation.from_rotvec(angles.reshape(-1, 1) * UP).apply(flange).reshape(*angles.shape, 3)

        moving = self.centers + np.einsum("tij,wj->wti", self.axes, wrist(source, twist - direction))
        fixed = -UP * cup.height / 2
        if cup.tcp is not None:
            fixed = fixed + wrist(cup, receiving - direction[:, None])
        separation = np.linalg.norm(moving[:, None] - fixed[..., None, :], axis=-1).min(axis=-1)
        # Beyond one flange-to-grip length, prefer shorter moves over spreading the arms further.
        return np.minimum(separation, np.linalg.norm(FLANGE_TCP[:3, 3]))


def relative_turns(source, cup, off, limit):
    """Eliminate impossible heights once, independent of where the two arms will meet."""
    body = replace(source, tcp=np.eye(4))
    near = np.array([-cup.radius, 0., 0.])
    for above in ABOVE:
        path = turn(body, np.eye(3), np.zeros(3), 0., 0., limit, above, off, limit=limit)
        centers, axes = map(np.stack, zip(*path))
        # The extra lip height reaches zero at READY. Include this corner even between knots.
        if limit != FULL:
            path.append(turn(body, np.eye(3), np.zeros(3), 0., READY, READY, above, off, limit=limit)[0])
        # One actual point of the receiving rim suffices to disprove clearance.
        # Distance to the finite inscribed cylinder also accounts for the swinging bottom.
        local = np.array([(near - center) @ axis for center, axis in path])
        radial = np.linalg.norm(local[:, :2], axis=1) - source.radius
        axial = abs(local[:, 2]) - source.height / 2
        if np.min(np.hypot(radial.clip(0), axial.clip(0))) >= ARMS_GAP:
            yield RelativeTurn(above, off, centers, axes)


def places(row, table, source, cup, stop, arm="left", clear=lambda place, rows: True, crowded=(), limit=FULL):
    """Place compatible relative turns in the workspace. Give every height a turn before searching deeper."""
    ways = source.ways()
    by_offset = {}
    for w, (_, _, off) in enumerate(ways):
        by_offset.setdefault(off, []).append(w)
    layouts = [layout for off in by_offset for layout in relative_turns(source, cup, off, limit)]
    if not layouts:
        raise ValueError(f"当前倾倒范围内，容器间距不足 {ARMS_GAP * 1000:.0f} mm，调整容器或出液方向")

    other = ARMS[1 - ARMS.index(arm)]
    spots, receiving = np.array([cup.center]), np.zeros(1)
    if cup.tcp is not None:
        middle = (source.center + cup.center) / 2
        top = table.center[0, 2] + table.half[2] + cup.height / 2
        spots = np.array([[middle[0] + x, middle[1] + y, top + z] for x in FORWARD for y in SIDEWAYS for z in LIFT])
        receiving = TWISTS
    now = {side: joints(row, side).copy() for side in ARMS}
    rims = spots + UP * cup.height / 2

    @cache
    def receive(n, twist):
        if cup.tcp is None:
            return {}
        hand = cup.hand(spots[n], Rotation.from_rotvec(UP * twist).as_matrix() @ cup.upright)
        found = motion.inverse(other, now[other], hand[:3, 3], hand[:3, :3])
        return {other: found[0]} if found else None

    @cache
    def turned(n, w, layout):
        direction, twist, _ = ways[w]
        rotation = Rotation.from_rotvec(UP * twist).as_matrix() @ source.upright
        poses = layout.poses(source, rims[n], direction, rotation)
        found = []
        for q in motion.inverse(arm, now[arm], *poses[0])[:2]:
            with suppress(ValueError):
                found.append((q, motion.track(arm, q, poses[1:])))
        return rotation, found

    def order(layout):
        indices = by_offset[layout.off]
        group = [ways[w] for w in indices]
        direction, twist, _ = np.array(group).T
        spread = layout.wrist_spread(source, cup, group, receiving)
        beside = Rotation.from_rotvec(direction[:, None] * UP).apply(layout.centers[0])
        cost = (
            np.linalg.norm(spots - cup.center, axis=1)[:, None, None]
            + np.linalg.norm(rims[:, None] + beside - source.center, axis=2)[:, :, None]
            + TURNED_M * (abs(twist[:, None]) + abs(receiving)) - spread
        )
        for n, w, r in zip(*np.unravel_index(np.argsort(cost, axis=None), cost.shape)):
            yield n, indices[w], r, layout

    for error in sorted({abs(t.off) for t in layouts}):
        orders = [order(t) for t in layouts if abs(t.off) == error]
        for group in zip(*orders, strict=True):
            for n, w, r, layout in group:
                if stop():
                    return
                direction, twist, off = ways[w]
                hands = layout.above, off, w if source.spout is None else 0, round(float(twist - receiving[r]), 3)
                if hands in crowded or (there := receive(n, receiving[r])) is None:
                    continue
                rotation, solutions = turned(n, w, layout)
                for q, rows in solutions:
                    goal = {arm: q, **there}
                    travel = max(np.abs(q - now[side]).max() for side, q in goal.items())
                    place = Place(goal, rotation, direction, float(off), layout.above, float(travel), hands)
                    if clear(place, rows):
                        yield place
                        break
                    if hands in crowded:
                        break


def _pair(check):
    return check.nearest.split(" / ") if isinstance(check, motion.Motion) else check.pair or ()


@dataclass(frozen=True)
class Job:
    """One pour: which arm holds what, and into what it goes."""

    arm: str
    key: str
    into: str
    item: dict  # `into` as it was seen first, before an arm may cover it
    other: str | None  # the arm that holds `into`
    spout: float | None
    jet_m_s: float = FLOW
    rim: np.ndarray | None = None
    limit: float = FULL
    receiver: tuple | None = None  # corrected flange-relative pose for this pour only
    tracking_error: float = 0.0  # TCP position error at the ready pose, metres

    def world(self, frame):
        world = frame.world
        if self.receiver:
            return replace(world, held=world.held | {self.other: self.receiver})
        return world


@dataclass
class Meter:
    """Bumpless transfer from a slow search to feedback in cup heights and radians."""

    gauge: Level
    target: float
    # Keep the original gain when extending the travel. The ceiling is not a gain.
    kp: float = np.pi / 2 - READY
    ki: float = 0.0  # no integral until the flow and tail have been measured
    samples: deque = field(default_factory=lambda: deque(maxlen=3))
    at: float = 0.
    value: float | None = None
    rate: float = 0.
    integral: float = 0.
    angle: float = CHECK
    predicted: float | None = None
    stop: str = ""
    probing: bool = True
    onset: float | None = None
    lag: float = 0.
    flight: float = 0.
    recorder: object = None
    path: object = None
    lock: object = field(default_factory=Lock)
    retreating: bool = False
    hold_after: float | None = None
    hold_frames: int = 0
    clear_frames: int = 0
    pulse: bool = False
    flow_at: float | None = None
    below_at: float | None = None

    @property
    def observed(self):
        return len(self.samples) >= 2

    def read(self, raw, center, axis, tilt):
        value = self.gauge.fraction(raw, center, axis)
        dt = raw.received - self.at
        self.at = raw.received
        if tilt >= METERED:
            self.stop = "实测倾角触及上限"
        if self.pulse and self.flow_at is None and self.gauge.flowing:
            self.flow_at, self.onset = raw.received, tilt
            self.stop = self.stop or FLOW_SEEN
            return None
        if self.hold_after is not None and raw.received < self.hold_after:
            # Still braking, or a delayed exposure. Do not count it as a stationary view.
            if value is not None and value >= self.target:
                self.stop = "观测液位触及目标"
            return value
        if value is None or dt > MAX_AGE:
            self.samples.clear()
            self.value = self.predicted = None
            self.rate = self.integral = 0.
        if value is not None:
            self.samples.append(value)
        if self.hold_after is not None:
            self.hold_frames += 1
            # Only a pause caused by an uncertain view, before any evidence of
            # flow, may resume probing without two reliable height readings.
            no_flow = self.probing and self.onset is None and self.gauge.flow_state == "clear"
            self.clear_frames = self.clear_frames + 1 if no_flow else 0
            if self.observed or self.clear_frames >= 2:
                self.hold_after = None
            elif self.hold_frames >= 3:
                self.stop = self.unresolved
        if value is None:
            return None

        previous = self.value
        self.value = float(np.median(self.samples))
        if len(self.samples) == 3:
            self.rate += (self.value - previous - self.rate * dt) / (BRAKE_S + dt)
        rise = max(0., self.rate)
        if self.onset is None and (self.gauge.flowing or
                                   len(self.samples) == 3 and self.value - self.samples[0] > 1 / BINS):
            self.onset = tilt
        # Account for image delay, median lag, the actual route back through the flow angle and the falling jet.
        retreat = BRAKE_S / 2
        if isinstance(self.path, LevelPath) and self.onset is not None:
            retreat = self.path.return_seconds(self.onset)
        self.lag = monotonic() - self.at + (dt if len(self.samples) == 3 else 0.) + retreat + self.flight
        forecast = self.value + rise * self.lag
        if self.value >= self.target:
            self.stop = "观测液位触及目标"
        elif forecast >= self.target and self.predicted is not None and self.predicted >= self.target:
            self.stop = "预计余流可达目标"
        self.predicted = forecast

        if len(self.samples) == 2:
            # The wrist has advanced since exposure. Preserve the setpoint at the instant of transfer.
            current = self.path.handoff if isinstance(self.path, LevelPath) else tilt
            self.angle = float(np.clip(current, CHECK, METERED))
            self.probing = False
        elif len(self.samples) == 3:
            error = self.target - self.value
            if rise and CHECK < self.angle < METERED:
                self.integral += self.ki * error * dt
            base = tilt if self.onset is None else self.onset
            if self.gauge.flow_state == "clear" and np.ptp(np.rint(np.array(self.samples) * BINS)) <= 1:
                self.onset = None
                base = tilt
            demand = base + self.kp * (error - self.lag * rise) + self.integral
            step = SLEW * dt
            self.angle = float(np.clip(self.angle + np.clip(demand - self.angle, -step, step), CHECK, METERED))
        return value

    @property
    def unresolved(self):
        return "流束和液面均无法确认，停止探流" if self.probing and self.onset is None else "保持观察后仍看不清液面"

    def review(self, tilt, *, probing_path):
        """Unknown is not a dry outlet. Do not advance without height or a clear view of no flow."""
        if self.stop or self.observed:
            return
        if self.gauge.flowing and self.onset is None:
            self.onset = tilt
        if self.hold_after is not None:
            return
        if self.gauge.flowing or (probing_path and (not self.probing or self.gauge.flow_state != "clear")):
            self.hold(tilt)

    def hold(self, tilt):
        """Keep the spout over the receiver and ask for new views after deceleration."""
        if isinstance(self.path, LevelPath):
            self.path.aim(None)
            self.angle = self.path.handoff
        else:
            if self.path is not None:
                self.path.brake()
            self.angle = tilt
        self.hold_after = monotonic() + BRAKE_S
        self.hold_frames = self.clear_frames = 0
        self.samples.clear()
        self.rate = self.integral = 0.
        self.value = self.predicted = None


class Pour:
    def __init__(self, queues):
        self.queues, self.robot, self.scene = queues, queues.robot, queues.scene

    def _stop(self):
        return self.scene.closing() or self.robot.cancel.is_set() or self.queues.abort.is_set()

    @staticmethod
    def _standing(job, frame):
        item = frame.items.get(job.into, {})
        if not item.get("visible"):
            item = job.item
        if job.rim is None:
            return item
        # Follow a moving cup, retaining the measured lip rather than a changing bounding-box top.
        xy = job.rim[:2] + np.subtract(item["center"][:2], job.item["center"][:2])
        height = job.rim[2] - (job.item["center"][2] - job.item["size"][2] / 2)
        bottom = item["center"][2] - item["size"][2] / 2
        return dict(item, center=(*xy, bottom + height / 2), size=(*item["size"][:2], height))

    def _measure_receiver(self, job):
        # The fused scene masks held bodies. Use the synchronized image before that mask,
        # excluding the arms and the pouring vessel but keeping the receiving wall.
        after = monotonic()
        frame = self.scene.current(after)
        sample = self.robot.device.cameras.seen()
        if sample is None or sample[0].received < after:
            raise ValueError("准备位缺少新的 LingBot-Depth 杯口观测，未倾倒")
        raw, row = sample
        if raw.depth_source != "lingbot" or raw.depth is None:
            raise ValueError("准备位缺少 LingBot-Depth 深度，未倾倒")
        center, axis, size = self._receiver(job, frame, row)
        top = center + axis * size[2] / 2
        item = self.scene.pickup_items[job.other]
        radius = item.get("rim_radius", min(size[:2]) / 2)
        boxes = robot_boxes(self.robot.plan.kin, row, {job.arm: self.scene.held[job.arm]})
        rim = held_rim(raw, top, radius, min(item["size"][:2]) / 2, size[2], ~robot_pixels(raw, boxes))
        if rim is None:
            raise ValueError("准备位未确认杯口，未倾倒。请让头部相机看清杯沿和杯壁")
        key, local, size = self.scene.held[job.other]
        flange = self.robot.pose(job.other, row) @ np.linalg.inv(FLANGE_TCP)
        body = flange @ local
        self.scene.observe_feature(key, name="rim", local_xyz=body[:3, :3].T @ (rim - body[:3, 3]),
                                   stamp=raw.stamp, camera="head")
        local = local.copy()
        local[:3, 3] += flange[:3, :3].T @ (rim - top)
        self.robot.log(f"准备位杯口复核 · 中心 {np.round(rim * 1000).astype(int).tolist()} mm，"
                       f"相对推算偏移 {np.round((rim - top) * 1000).astype(int).tolist()} mm")
        return replace(job, receiver=(key, local, size))

    def _vessels(self, job, frame, row):
        """Both bodies as they are right now."""
        state, plan, held = self.robot.state(), self.robot.plan, frame.world.held
        for arm, key in ((job.arm, job.key), (job.other, job.into)):
            if arm and (held.get(arm, (None,))[0] != key or state[arm].holding is not True):
                raise ValueError(f"{arm} 没有拿稳{self.queues.label(key)}，可重抓后再倒")
        source = Vessel.held(plan, job.arm, row, held[job.arm], job.spout)
        source = replace(source, jet_m_s=job.jet_m_s)
        if job.receiver:
            # A fixed, upright planning target with its mouth at the observed top.
            center, axis, size = self._receiver(job, frame, row)
            center = center + (axis - UP) * size[2] / 2
            return source, Vessel(None, size[2], np.eye(3), center, radius=min(size[:2]) / 2)
        if job.other:
            return source, Vessel.held(plan, job.other, row, held[job.other])
        item = self._standing(job, frame)
        return source, Vessel(None, float(item["size"][2]), np.eye(3), np.array(item["center"]),
                              radius=min(item["size"][:2]) / 2)

    def _tilt(self, job, frame, row, source, cup, place, begin, end, correction=0.0):
        """The turn from the measured joints towards the measured rim."""
        rim = cup.center + [0, 0, cup.height / 2]
        poses = turn(source, place.rotation, rim, place.direction, begin, end, place.above, place.off, correction, job.limit)
        if job.receiver and begin == 0:
            tcp = self.robot.pose(job.arm, row)
            xyz, rot = poses[0]
            angle = np.linalg.norm(rotation_error(tcp[:3, :3], rot))
            poses[:1] = Aim(xyz, rot, tcp[:3, 3], xyz, angle, {}).waypoints(tcp)
        rows = motion.track(job.arm, joints(row, job.arm), poses)
        world = job.world(frame)
        path = motion.trace(row, world, {job.arm: rows}, gentle=True, measure_between=True)
        if job.receiver and (self._beside(job, path) or path.clearance < GAP):
            pair, gap, minimum = path.nearest, path.clearance, GAP
            if path.between < ARMS_GAP:
                gap, minimum = path.between, ARMS_GAP
                if path.clearance < path.between:
                    # The reported nearest pair belongs to the environment, not the two hands.
                    pair = self.queues.moveit.between_pair(world, row, path.rows, self._stop)
            raise ValueError(f"复测杯口后倾倒路径间距不足，{pair} 最小 {gap * 1000:.2f} mm，"
                             f"要求至少 {minimum * 1000:g} mm，请调整相对位置或握姿")
        return path

    def _beside(self, job, check):
        """Whether both arms, or the vessel and the standing one, come too close to each other."""
        return check.between < ARMS_GAP or job.other is None and job.into in _pair(check) and check.clearance < ARMS_GAP

    def _look(self, job, frame, row, crowded, reasons):
        """A quick first look at a turn, without the obstacles. It rules out most places."""
        world = replace(job.world(frame), fixtures=())

        def clear(place, rows):
            some = rows[np.linspace(0, len(rows) - 1, LOOKS).round().astype(int)]
            check = self.queues.moveit.check_path(
                world, self._there(row, place), {job.arm: some}, measure_between=True, cancelled=self._stop,
            )
            if check.ok and not self._beside(job, check):
                return True
            reasons.append(check.reason)
            self._crowd(job, place, check, crowded)
            return False

        return clear

    @staticmethod
    def _crowd(job, place, check, crowded):
        """What the hands and what they hold do to each other is the same wherever both go together."""
        hands = (job.key, job.into, *(f"{arm}_arm_{part}" for arm in ARMS for part in ("gripper", "link6")))
        pair = _pair(check)
        if job.other and pair and all(name.startswith(hands) for name in pair):
            crowded.add(place.hands)

    @staticmethod
    def _there(row, place):
        there = row.copy()
        for arm, q in place.joints.items():
            joints(there, arm)[:] = q
        return there

    def _approach(self, job, frame, row, place):
        """Straight there with the vessels upright when that is clear, which needs no search. Else around obstacles."""
        there, knots = self._there(row, place), {}
        for arm, q in place.joints.items():
            begin, end = (self.robot.pose(arm, at) for at in (row, there))
            turned = float(np.linalg.norm(rotation_error(begin[:3, :3], end[:3, :3])))
            aim = Aim(end[:3, 3], end[:3, :3], begin[:3, 3], end[:3, 3], turned, {})
            try:
                knots[arm] = motion.track(arm, joints(row, arm), aim.waypoints(begin))
            except ValueError:
                break
            if np.abs(knots[arm][-1] - q).max() > JOINT_TOLERANCE:
                break  # the straight way ends with the arm folded differently
        else:
            try:
                way = motion.trace(row, frame.world, knots, gentle=True, measure_between=True)
                if not self._beside(job, way) and way.clearance >= GAP:
                    return way
            except ValueError:
                pass  # something is in the way
        goals = {arm: motion.Goal(joints=(q,), level=True) for arm, q in place.joints.items()}
        way = self.queues.moveit.plan(row, frame.world, goals, cancelled=self._stop, gentle=True, measure_between=True)
        if self._beside(job, way):
            raise ValueError(f"接近时两侧间距不足 {ARMS_GAP * 1000:.0f} mm")
        return way

    def _choose(self, job, frame, row):
        """Prefer room for tracking error when the receiving hand is fixed."""
        reasons, crowded, began = [], set(), monotonic()
        look = self._look(job, frame, row, crowded, reasons)
        source, cup = self._vessels(job, frame, row)
        # A rolling wrist displaces the fingers by a chord at the grip radius.
        # Prefer the larger of this and the measured approach error, capped at the arrival tolerance.
        roll = 2 * source.radius * np.sin(BEHIND / 2)
        preferred = ARMS_GAP + min(max(roll, job.tracking_error), POSITION_TOLERANCE_MM / 1000)

        def expired():
            return self._stop() or monotonic() - began >= SEARCH_S

        options = places(row, frame.world.table, source, cup, expired, job.arm, look, crowded, job.limit)
        limits = {arm: self.robot.plan.kin.limits(arm) for arm in ARMS}

        def rank(place):
            if job.receiver:
                return abs(place.off), place.travel, place.above
            margin = min(np.minimum(q - limits[a][0], limits[a][1] - q).min() for a, q in place.joints.items())
            return abs(place.off), place.above, place.travel - margin

        while not expired() and (batch := sorted(islice(options, BATCH), key=rank)):
            best, widest = None, 0.
            for place in batch:
                if expired():
                    break
                if place.hands in crowded:
                    continue
                try:
                    if job.receiver:
                        tilt = self._tilt(job, frame, row, source, cup, place, 0, job.limit)
                        if tilt.between > widest:
                            best, widest = place, tilt.between
                        if widest >= preferred:
                            break
                        continue
                    there = self._there(row, place)
                    tilt = self._tilt(job, frame, there, *self._vessels(job, frame, there), place, 0, job.limit)
                    beside = self._beside(job, tilt)
                    if beside or tilt.clearance < GAP:
                        reasons.append("" if beside else tilt.nearest)
                        if beside:
                            self._crowd(job, place, tilt, crowded)
                        continue
                    with planning_view(self.robot, frame, job.arm, on_success=True):
                        return place, self._approach(job, frame, row, place)
                except ValueError as exc:
                    reasons.append(str(exc))
            if best is not None and not self._stop():
                return replace(best, between=widest), None
        if self._stop():
            raise Paused()
        if expired():
            raise ValueError(f"倾倒选位搜索超时（{SEARCH_S:g} 秒），未找到通过复核的路径，不能确定无解")
        if not reasons:
            near = "把两手移近一些" if job.other else "先把接的容器移到更近处"
            mouth = "" if job.spout is None else "、嘴又对准"
            raise ValueError(f"没有够得到{mouth}的倾倒位置，可换个角度重抓，或{near}再试")
        common = max(set(reasons), key=reasons.count)
        if common.startswith("复测杯口后"):
            raise ValueError(common)
        if not common:
            raise ValueError(f"够得到的倾倒位置，两边之间大多不足 {ARMS_GAP * 1000:.0f} mm。换个高度或角度重抓再试")
        raise ValueError(f"够得到的倾倒位置都会碰到东西，最常见的是 {self.queues._explain(common)}。先腾出空间再试")

    @staticmethod
    def _arrived(row, paths):
        for arm, rows in paths.items():
            off = np.abs(joints(row, arm) - rows[-1])
            if off.max() > BEHIND:
                raise CallFailed("Blocked", (
                    f"{arm} 第 {off.argmax() + 1} 关节差 {np.degrees(off.max()):.1f}°，没到倾倒位置，"
                    f"上限 {ANGLE_TOLERANCE_DEG}°。可能被挡住或拿的东西太重"
                ))

    def _receiver(self, job, frame, row=None):
        """Cup geometry at the exposure used for the reading."""
        if job.other is None:
            item = self._standing(job, frame)
            return np.array(item["center"]), UP, item["size"]
        row = frame.row if row is None else row
        if job.receiver:
            _, local, size = job.receiver
            body = self.robot.pose(job.other, row) @ np.linalg.inv(FLANGE_TCP) @ local
            return body[:3, 3], body[:3, 2], size
        body = self.scene.held_bodies(row)[job.into]
        size = self.scene.held[job.other][2]
        center = np.array(body["center"])
        return center, (np.array(body["top"]) - center) / (size[2] / 2), size

    def _angle(self, arm, q, source):
        axis = self.robot.plan.fk(arm, q)[:3, :3] @ source.tcp[2, :3]
        return float(np.arccos(np.clip(axis[2], -1, 1)))

    def _record(self, job, meter, raw, row, center, axis, phase, tilt, value, target=None):
        active = phase in ("pretilt", "probe", "hold", "control")
        details = {
            "turn": self.robot.records.turn, "arm": job.arm, "phase": phase, "stamp": raw.stamp,
            "receiver_held": job.other is not None,
            "age_ms": round((monotonic() - raw.received) * 1000), "measured": value, "target": meter.target,
            "level": meter.value if active else value, "rate": meter.rate if active else None,
            "predicted": meter.predicted if active else None, "lag_s": meter.lag if active else None,
            "tilt_deg": round(np.degrees(tilt), 2),
            "target_deg": None if target is None or meter.stop else round(np.degrees(target), 2),
            "probe": phase == "probe", "stop": meter.stop, "diagnostics": meter.gauge.diagnostics,
        }
        if meter.pulse:
            details["flow_seen"] = int(meter.flow_at is not None)
        name = meter.recorder.record(raw, row, center, axis, details)
        self.robot.emit("pour", archive=name, **details)

    def _observe(self, job, source, meter):
        """Read each exposure once, continuing through the turn and withdrawal for tail measurement."""
        sample = self.robot.device.cameras.seen()
        if sample is None:
            if not meter.retreating:
                meter.stop = meter.stop or "液位观测已中断"
            return False
        raw, row = sample
        if raw.received <= meter.at:
            return False
        center, axis, _ = self._receiver(job, self.scene.frame, row)
        tilt = self._angle(job.arm, joints(row, job.arm), source)
        path = meter.path
        regulating = isinstance(path, LevelPath)
        if regulating and path.returning:
            meter.retreating = True
            meter.stop = meter.stop or ("达到保持上限，液位仍未知" if meter.hold_after is not None else
                                        "探流后仍看不清液面" if meter.probing else "达到调角或保持上限")
        if meter.retreating or meter.stop:
            meter.at = raw.received
            value = meter.gauge.fraction(raw, center, axis)
            if meter.pulse and meter.flow_at is None and meter.gauge.flowing:
                meter.flow_at, meter.onset = raw.received, tilt
            if meter.flow_at is not None and meter.below_at is None and tilt < meter.onset:
                meter.below_at = raw.received
            self._record(job, meter, raw, row, center, axis, "return", tilt, value)
            return True
        value = meter.read(raw, center, axis, tilt)
        meter.review(tilt, probing_path=regulating)
        phase, target = "pretilt", CHECK
        if meter.hold_after is not None:
            phase, target = "hold", meter.angle
        elif regulating:
            if meter.probing:
                phase, target = "probe", None if meter.stop else path.probe()
            else:
                phase, target = "control", meter.angle if meter.observed else None
                if meter.observed and not meter.stop:
                    path.aim(meter.angle)
        self._record(job, meter, raw, row, center, axis, phase, tilt, value, target)
        return True

    @contextmanager
    def _monitor(self, job, source, meter):
        """One observer across the lip check, planning, pouring and withdrawal. Never block the writer."""
        if not meter:
            yield
            return
        done = Event()

        def watch():
            while not done.wait(1 / HZ):
                with meter.lock:
                    path = meter.path
                    if self.queues.halt and not meter.retreating:
                        meter.stop = self.queues.halt
                    self._observe(job, source, meter)
                    if meter.retreating:
                        continue
                    if meter.hold_after is not None and monotonic() - meter.hold_after >= MAX_AGE:
                        meter.stop = meter.stop or meter.unresolved
                    if meter.stop and path is not None:
                        path.brake()
                        meter.retreating = True

        observer = self.queues.aside.submit(watch)
        try:
            yield
        finally:
            done.set()
            observer.result()

    def _final_level(self, job, meter):
        """Only fresh, upright views count towards the reported height."""
        after, readings = monotonic(), []
        for _ in range(3):
            frame = self.scene.current(after)
            after = np.nextafter(frame.received, np.inf)
            center, axis, _ = self._receiver(job, frame)
            value = meter.gauge.fraction(frame.raw, center, axis)
            source = Vessel.held(self.robot.plan, job.arm, frame.row, frame.world.held[job.arm])
            tilt = self._angle(job.arm, joints(frame.row, job.arm), source)
            self._record(job, meter, frame.raw, frame.row, center, axis, "final", tilt, value)
            if value is not None:
                readings.append(value)
        return float(np.median(readings)) if len(readings) >= 2 else None

    @staticmethod
    def _poured(passed):
        return "还没倒出" if passed is None else f"已倒 {passed:.1f} 秒" if passed else "可能已倒出一些"

    def _right(self, job, track, went, passed, reason):
        """Upright again exactly the way it came, from as far as it got. What still drips falls into the other vessel."""
        if not track:
            return
        arm = job.arm
        try:
            self.robot.run_path({arm: Retraced.of(np.vstack(track)[::-1], np.vstack(went)[::-1])})
        except Paused:
            raise
        except Exception as exc:
            why = "；".join(filter(None, (reason, self.queues._reason(exc))))
            raise CallFailed("Blocked", (
                f"{self._poured(passed)}，{arm} 手里的{self.queues.label(job.key)}仍倾斜，没能扶正。"
                f"先用 goto 转回竖直，水平抓着时是 pitch=0, roll=0。{why}"
            )) from exc

    def _pulses(self, job, place, off, seconds, target):
        """Only ask the model at rest. A new stroke needs both a jet and an explicit below-target answer."""
        arm, remaining, held = job.arm, seconds, 0
        frame = self.scene.current(monotonic())
        baseline = scale(frame.raw, *self._receiver(job, frame))
        reached = self.robot.check_fill([baseline], target, self.queues.abort)
        self.queues.check()
        seen = False
        reason = "倒前复核"
        while reached is False and remaining > 0:
            frame = self.scene.current(monotonic())
            center, axis, size = self._receiver(job, frame)
            source, _ = self._vessels(job, frame, frame.row)
            gauge = Level(frame.raw, center, size, axis, held=job.other is not None, flow_only=True)
            meter = Meter(gauge, target, recorder=self.robot.pour_log(size), pulse=True)
            meter.at = frame.raw.received
            tilt = self._angle(arm, joints(frame.row, arm), source)
            self._record(job, meter, frame.raw, frame.row, center, axis, "baseline", tilt, None)
            ticks, off = self._pour(job, place, round(remaining * HZ), meter)
            held += ticks
            seen |= meter.flow_at is not None
            reached = None
            reason = meter.stop
            if meter.stop != FLOW_SEEN:
                break

            # Charge the observed time above the onset angle, including camera delay and reversal.
            remaining -= (meter.below_at or monotonic()) - meter.flow_at
            clear = 0
            after = monotonic()
            for _ in range(3):
                frame = self.scene.current(after)
                after = np.nextafter(frame.received, np.inf)
                center, axis, size = self._receiver(job, frame)
                gauge.fraction(frame.raw, center, axis)
                tilt = self._angle(arm, joints(frame.row, arm), source)
                self._record(job, meter, frame.raw, frame.row, center, axis, "final", tilt, None)
                clear = clear + 1 if gauge.flow_state == "clear" else 0
            if clear < 2:
                reason = "扶正后未确认止流"
                break
            current = scale(frame.raw, center, axis, size)
            reached = self.robot.check_fill([baseline, current], target, self.queues.abort)
            self.queues.check()
            reason = "已到出液时间上限" if remaining <= 0 and reached is False else "扶正后复核"
            self.robot.emit("pour_review", target=target, reached=reached, stamp=frame.raw.stamp)

        result = {True: "已到", False: "未到", None: "未知"}[reached]
        evidence = "已检测到出液" if seen else "未检测到出液"
        message = f"{reason}。{evidence}，目标 {target:.0%}，判定{result}。"
        self.robot.log(f"倾倒 · {message}")
        return {arm: {
            "status": "completed", "reason": "", "message": message, "seconds": round(held / HZ, 2),
            "spout_off_deg": off, "level": None, "flow_seen": int(seen), "target_reached": reached,
        }}

    def _run(self, job, seconds, level):
        device, arm = self.robot.device, job.arm
        frame, row = self.scene.current(monotonic()), device.state()
        item = frame.items[job.into]
        if not job.other and item.get("visible") and item.get("depth_source") == "lingbot":
            rim = rim_center(frame.raw, item)
            if rim is not None:
                model = frame.world.models[job.into]
                self.scene.observe_feature(job.into, name="rim", local_xyz=model.rotation.T @ (rim - model.center),
                                           stamp=frame.raw.stamp, camera="head")
                job = replace(job, item=item, rim=rim)
                self.robot.log(f"杯口复核 · 中心 {np.round(rim * 1000).astype(int).tolist()} mm")
        place, way = self._choose(job, frame, row)
        self.queues.send(row, way.rows)
        row = device.state()
        self._arrived(row, way.rows)
        if job.other:
            job = self._measure_receiver(job)
            frame, row = self.scene.current(), device.state()
            target = self.robot.plan.fk(arm, way.rows[arm][-1])
            error = np.linalg.norm(target[:3, 3] - self.robot.pose(arm, row)[:3, 3])
            job = replace(job, tracking_error=error)
            place, _ = self._choose(job, frame, row)
            self.robot.log(f"倾倒选位 · 接近误差 {error * 1000:.1f} mm，双侧最小间距 {place.between * 1000:.2f} mm")
        off = round(float(np.degrees(place.off)), 1)
        self.robot.log(
            f"倾倒 · 方向 {np.degrees(place.direction) % 360:.0f}°，离嘴 {off:g}°，高 {place.above * 1000:.0f} mm · "
            f"到位 {len(way.rows[arm]) / HZ:.1f} 秒"
        )
        if level is not None and self.robot.check_fill is not None:
            return self._pulses(job, place, off, seconds, level)
        meter = None
        if level is not None:
            frame = self.scene.current(monotonic())
            center, axis, size = self._receiver(job, frame)
            source, _ = self._vessels(job, frame, frame.row)
            gauge = Level(frame.raw, center, size, axis, held=job.other is not None)
            meter = Meter(gauge, level, recorder=self.robot.pour_log(size),
                          flight=np.sqrt(2 * place.above / GRAVITY))
            tilt = self._angle(arm, joints(frame.row, arm), source)
            meter.read(frame.raw, center, axis, tilt)
            self._record(job, meter, frame.raw, frame.row, center, axis, "baseline", tilt, meter.value)

        held, seen = 0, None
        if not meter or not meter.stop:
            held, off = self._pour(job, place, round(seconds * HZ), meter)
        if meter:
            seen = self._final_level(job, meter)
            reading = f"{seen:.0%}" if seen is not None else "未知"
            reason = meter.stop or "已到调角或保持时间上限"
            self.robot.log(f"倾倒 · {reason} · 扶正后液面 {reading} · 保持 {held / HZ:.2f} 秒")
            message = f"{reason}。容器已直立，目标 {level:.0%}，复核液面 {reading}。"
        elif job.limit == DEFAULT_TILT:
            message = f"按 {np.degrees(job.limit):g}° 目标倾倒一次，未停留，已按倾倒速度的 1.5 倍扶正并退至杯侧。"
        else:
            message = f"保持倾倒 {held / HZ:.2f} 秒，已扶正并退至杯侧。"
        return {arm: {
            "status": "completed", "reason": "", "message": message + "看图核对入杯和洒漏。",
            "seconds": round(held / HZ, 2), "spout_off_deg": off, "level": None if seen is None else round(seen, 2),
        }}

    def _pour(self, job, place, ticks, meter):
        """One approach to the lip, one controlled pour, one withdrawal."""
        device, arm = self.robot.device, job.arm
        frame, row = self.scene.current(), device.state()
        source, cup = self._vessels(job, frame, row)
        check = lip_check(job.limit)
        with planning_view(self.robot, frame, arm):
            first = self._tilt(job, frame, row, source, cup, place, 0, check)
        track, went, passed = [], [], 0.0 if meter else None
        cruise = None
        off = round(float(np.degrees(place.off)), 1)

        def tilt(row, rows, *, regulate=False, return_now=False):
            nonlocal cruise
            path = self.queues.supported(row, rows, BEHIND)[arm]
            if job.limit == DEFAULT_TILT:
                angles = [self._angle(arm, q, source) for q in rows[arm]]
                path, planned, cruise = pace_for_return(path, rows[arm], angles, track[-1] if return_now else None, cruise)
                if return_now:
                    path = Retraced.round_trip(path, planned, track[-1], went[-1])
            if meter:
                with meter.lock:
                    if meter.stop:
                        return 0
                    if regulate:
                        angles = [self._angle(arm, q, source) for q in rows[arm]]
                        meter.review(angles[0], probing_path=True)
                        probe = meter.probing and meter.hold_after is None
                        target = None if meter.hold_after is not None else METERED if probe else meter.angle
                        path = LevelPath(path, angles, target, ticks, probe=probe, rate=SLEW)
                    else:
                        path = PourPath(path)
                    meter.path = path
            before = self.queues.coordinator.went.get(arm)
            try:
                self.robot.run_path({arm: path})
            finally:
                # An early stop changes the sample count. Pair only commands actually sent with their feedback.
                actual = self.queues.coordinator.went.get(arm)
                if actual is not before:
                    count = len(actual)
                    # commands() samples before send_tick(). Only sent advances on a successful send.
                    if not np.array_equal(path[count - 1], self.queues.coordinator.sent[arm]):
                        count -= 1
                    if return_now and count > path.turn:
                        # On a partial return only the unsent tail leads upright. Never tip again.
                        track.clear()
                        went.clear()
                        if count < len(path):
                            track.append(path[count - 1:][::-1])
                            went.append(path.off[count - 1:][::-1])
                    elif count:
                        outward, offsets = path.outward(actual[:count]) if regulate else (path[:count], actual[:count])
                        track.append(outward)
                        went.append(offsets)
            if regulate:
                return path.held(count)

        def flow():
            nonlocal passed, ticks
            tilt(row, first.rows)
            if meter and meter.stop:
                return
            self._arrived(device.state(), {arm: track[-1]})
            if self.queues.halt:
                raise CallFailed("Blocked", self.queues.halt)
            begin = check
            if meter and meter.path.braking:
                # A visible stream may start before the lip check. Resume from the actual angle.
                waiting = self.queues.pause(ticks, lambda: meter.hold_after is None or meter.stop or self.queues.halt)
                ticks -= waiting
                passed = waiting / HZ
                if not ticks or meter.stop or self.queues.halt:
                    return
                begin = self._angle(arm, joints(device.state(), arm), source)
            fresh = self.scene.current(monotonic()) if job.spout is not None else self.scene.current()
            if meter:
                with meter.lock:
                    meter.path = None
                    self._observe(job, source, meter)
                if meter.stop:
                    return
            at = device.state()
            _, receiver = self._vessels(job, fresh, at)
            with planning_view(self.robot, fresh, arm):
                second = self._tilt(job, fresh, at, source, receiver, place, begin, job.limit)
            if self.queues.halt:
                return
            if meter:
                with meter.lock:
                    self._observe(job, source, meter)
                if meter.stop:
                    return
                if not meter.probing and not meter.observed and meter.hold_after is None:
                    meter.stop = "预倾时看不清液面"
                    return
            device.station_phase("pour")
            if meter:
                mode = "见流回倾" if meter.pulse else "按液位连续调角"
                self.robot.log(f"{mode} · 目标 {meter.target:.0%}"
                               f" · 探流目标 {np.degrees(PROBE_RATE):g}°/s · 上限 {np.degrees(METERED):g}°")
                passed += tilt(at, second.rows, regulate=True) / HZ
                if meter.probing and not meter.stop:
                    meter.stop = "探流后仍看不清液面"
            else:
                passed = 0.0
                self.robot.log(f"倾倒 · 计划倾角 {np.degrees(job.limit):g}°")
                tilt(at, second.rows, return_now=job.limit == DEFAULT_TILT)
                if ticks:
                    passed = self.queues.pause(ticks, lambda: self.queues.halt) / HZ

        with self.queues.uninterrupted(), self._monitor(job, source, meter):
            try:
                flow()
            except Paused:
                raise  # Esc stops everything where it is
            except Exception as exc:
                if meter:
                    meter.retreating = True
                self._right(job, track, went, passed, self.queues._reason(exc))
                raise CallFailed("Blocked", f"{self._poured(passed)}，容器已扶正。{self.queues._reason(exc)}") from exc
            if meter:
                meter.retreating = True
            self._right(job, track, went, passed, "")
        if self.queues.halt:
            raise CallFailed("Blocked", f"{self._poured(passed)}，容器已扶正。{self.queues.halt}")
        return round(passed * HZ), off

    @staticmethod
    def _seconds(label, known, seconds, ml):
        """How long to pour. What the call asks for goes before what is known about the vessel."""
        if seconds is not None and ml is not None:
            raise ValueError("seconds 和 ml 只能选一项")
        if ml is not None:
            if "ml_per_s" not in known:
                raise ValueError(f"没有{label}的实测流量，不能按毫升倒，可改用 seconds 或 level")
            seconds = float(ml) / known["ml_per_s"]
        seconds = float(known.get("seconds", DRAIN_S) if seconds is None else seconds)
        if not 0 < seconds < np.inf:
            raise ValueError("seconds 和 ml 须大于 0")
        return seconds

    def __call__(self, arm, into, *, seconds=None, ml=None, level=None):
        q = self.queues
        if arm not in ARMS:
            raise ValueError("arm 选择 left 或 right")
        if level is not None and not 0 < level <= 1:
            raise ValueError("level 是液面占杯高的比例，应在 0 到 1 之间")
        other = ARMS[1 - ARMS.index(arm)]
        q.join()  # nothing may hold up the arm that rights the vessel
        frame, held = self.scene.current(), self.scene.held.copy()
        if arm not in held:
            raise ValueError(f"{arm} 没有拿着容器")
        key, item = held[arm][0], frame.items.get(into)
        if item is None or into == key:
            raise ValueError("into 须是另一个已找到的容器")
        carried = held.get(other, (None,))[0] == into
        if not carried and (not item.get("visible") or item.get("remembered")):
            raise ValueError(f"看不到{item['label']}，不能对准杯口，可移开挡住它的东西再试")
        for token in (key, into):
            model = frame.world.models.get(token)
            if model and {"top", "width"}.intersection(model.geometry.missing):
                raise ValueError(f"未确认{q.label(token)}的顶部位置或宽度，请让相机看清上沿")
        bodies = self.scene.held_bodies(self.robot.device.state())
        for side in (arm, other) if carried else (arm,):
            body = held[side][0]
            pickup = self.scene.pickup_items[side]["center"]
            if pickup is None:
                raise ValueError(f"{side} 抓取时的支撑高度未知，无法确认提离")
            if bodies[body]["center"][2] - pickup[2] < LIFTED_M:
                raise ValueError(f"{side} 手里的{q.label(body)}还立在原处，先提起 0.08 米再倒")
        vessel = q.vessel(key)
        if seconds is None and ml is None and level is None:
            limit, seconds = DEFAULT_TILT, 0.0
        else:
            limit = METERED if level is not None else FULL
            seconds = self._seconds(q.label(key), vessel, seconds, ml)

        def run():
            job = Job(arm, key, into, item, other if carried else None, q.spout(key),
                      vessel.get("jet_m_s", FLOW), limit=limit)
            return self._run(job, seconds, level)

        def text():
            if limit == DEFAULT_TILT:
                return f"倒入 {item['label']}，倾至 {np.degrees(limit):g}° 即以 1.5 倍速回收"
            until = f"约 {ml:g} 毫升，" if ml is not None else f"液面到 {level:.0%} 为止，最长 " if level is not None else ""
            return f"倒入 {item['label']}，{until}{seconds:g} 秒"

        return q.submit(arm, "pour", run, True, text)
