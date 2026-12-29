"""Lower a held object. Either stop signal ends the descent without opening the hand."""

from dataclasses import replace
from threading import Event, Thread
from time import monotonic

import numpy as np

from ..action import current, monitor_scope
from ..config import HZ
from ..l0 import motion
from ..l0.joint_planner import _rate_ratio
from ..l0.kinematics import DEFAULT_TCP_OFFSET
from ..l1.follow import BRAKE, LivePath
from ..l1.object_geometry import held_geometry, support_below
from ..l1.plan_view import planning_view

SPEED = 0.02  # metres a second
BEYOND_M = 0.03  # how far below the expected support the hand may still be sent
SHOULDER = 1  # J2 carries the hand's weight, and its lever does not change on the way straight down
UNLOADED = 3.0  # J2 effort drop in the arm's own unit. It also passed 3 in two of eight descents in air.
SMOOTH_S = 0.1  # low pass, the raw effort swings by 0.5 while moving
WINDOW_M, STOPPED_M = 0.010, 0.003  # a hand that is held up comes down less than this with that much command
START_S = 0.3  # friction turns round first, which takes 2 off the effort by itself


class Contact:
    """Either sign warrants stopping. Neither proves the object is supported."""

    def __init__(self):
        self.began = self.last = self.level = None
        self.most = self.unloaded = 0.0
        self.way = []  # (command, hand), metres below the start
        self.followed = np.inf  # how far the hand came down with the last WINDOW_M of command
        self.stop_reason = "行程结束"

    def __call__(self, at, effort, command, hand):
        effort = abs(effort)
        if self.began is None:
            self.began, self.last, self.level = at, at, effort
        self.level += (effort - self.level) * (1 - np.exp(-(at - self.last) / SMOOTH_S))
        self.last = at
        if at - self.began >= START_S:
            self.most = max(self.most, self.level)
            self.unloaded = self.most - self.level
        self.way.append((command, hand))
        earlier = [h for c, h in self.way if c <= command - WINDOW_M]
        if earlier and max(h for _, h in self.way) >= STOPPED_M:
            self.followed = hand - earlier[-1]
        reasons = []
        if self.unloaded > UNLOADED:
            reasons.append("J2 负载减轻")
        if self.followed < STOPPED_M:
            reasons.append("下降受阻")
        if reasons:
            self.stop_reason = "、".join(reasons)
        return bool(reasons)

    @property
    def followed_mm(self):
        return round(float(self.followed) * 1000, 1) if np.isfinite(self.followed) else None


class Descent(LivePath):
    """Shorten the live path at the first stop signal."""

    def __init__(self, robot, arm, rows, depth):
        """`depth` is how far below the start each row takes the hand."""
        super().__init__(rows, None, None)
        self.robot, self.arm, self.depth = robot, arm, depth
        self.contact, self.log = Contact(), []
        self.monitor = monitor_scope.get()
        self.action = (current.get() or {}).get("id")
        self.original, self.distance = self._rows, depth
        self.speed = 100
        self.over = Event()
        self.thread = Thread(target=self._feel, name="place-" + arm, daemon=True)

    def observation(self):
        label = f"{self.arm} 下放 · 速度上限 {self.speed}%"
        if not self.log:
            return label
        at, _, command, hand, drop, followed = self.log[-1]
        follow = f"{followed * 1000:.1f} mm" if np.isfinite(followed) else "未知"
        return (f"{label} · 关节反馈 {monotonic()-at:.2f}s 前 · 指令 {command*1000:.1f} mm，"
                f"实降 {hand*1000:.1f} mm，最近 10 mm 指令实降 {follow}，负载降幅 {drop:.2f}（关节反馈原单位）")

    def retime(self, percent):
        """Resample only the unsent suffix along the original path, including its depth feedback."""
        if self.speed == percent:
            return
        rows, depth = self._rows, self.depth
        # Leave the writer's current snapshot intact through the next tick.
        start = self.sent + 2
        if start >= len(rows) or self.over.is_set():
            return
        step = self.distance[-1] / (len(self.distance) - 1)
        target = step * percent / 100
        initial = depth[start - 1] - depth[start - 2] if start > 1 else target
        ramp = np.linspace(initial, target, BRAKE)
        remaining = self.distance[-1] - depth[start - 1]
        ramp = ramp[:np.searchsorted(np.cumsum(ramp), remaining) + 1]
        cruise = max(0, int(np.ceil((remaining - ramp.sum()) / target)))
        # Distribute the fractional last tick over the suffix to avoid a sudden deceleration.
        progress = np.cumsum(np.r_[ramp, np.full(cruise, target)])
        samples = depth[start - 1] + remaining * (progress / progress[-1])
        tail = np.column_stack([np.interp(samples, self.distance, q) for q in self.original.T])
        updated = np.vstack((rows[:start], tail))
        if _rate_ratio(updated[max(0, start - 2):]) > 1:
            raise ValueError("下放调速超出关节速度或加速度限制")
        with self._lock:
            if self._rows is rows and self.sent < start and not self.over.is_set():
                self.depth = np.r_[depth[:start], samples]
                self._rows = updated
                self.speed = percent

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.thread.join()

    def _feel(self):
        stamp = start = None
        while not self.over.wait(0.005):
            sample = self.robot.device.joint_feedback(self.arm)
            if self.sent < 0 or sample.source_timestamp_ns == stamp:
                continue
            stamp = sample.source_timestamp_ns
            height = self.robot.plan.fk(self.arm, sample.joints)[2, 3]
            start = height if start is None else start
            now = monotonic(), sample.effort[SHOULDER], self.depth[self.sent], start - height
            felt = self.contact(*now)
            self.log.append((*now, self.contact.unloaded, self.contact.followed))
            if felt:
                with self._lock:
                    self._rows = self._rows[: self.sent + 1]
                return


def lowest_z(world, arm, tcp):
    """Project all local shapes onto lift_link Z in the measured (or trial) grasp."""
    _, local, _ = world.held[arm]
    geometry = held_geometry(world, arm)
    center = tcp[:3, 3] + tcp[:3, :3] @ (local[:3, 3] - DEFAULT_TCP_OFFSET)
    bottom = geometry.lowest_z(center, tcp[:3, :3] @ local[:3, :3])
    if bottom is None:
        raise ValueError("持物最低点未知，请让相机看清物体上下沿和侧壁")
    return bottom


def support_z(frame, arm, tcp, foot):
    _, local, size = frame.world.held[arm]
    center = tcp[:3, 3] + tcp[:3, :3] @ (local[:3, 3] - DEFAULT_TCP_OFFSET)
    half = abs(tcp[:3, :3] @ local[:3, :3]) @ np.asarray(size) / 2
    return support_below(getattr(frame, "exposure", None), frame.world.table, center[:2], half[:2], foot,
                         exclude=getattr(frame, "robot_mask", None))


def trace(robot, arm, begin, frame, knots):
    held = {side: body for side, body in frame.world.held.items() if side != arm}
    # What the hand holds is meant to touch what is below. The hand and the arm are not.
    world = replace(frame.world, held=held)
    with planning_view(robot, frame, arm):
        return motion.trace(begin, world, {arm: knots}, gentle=True)


def descend(robot, arm, rows):
    fall = np.array([-robot.plan.fk(arm, q)[2, 3] for q in rows])
    even = np.linspace(fall[0], fall[-1], max(2, int(np.ceil((fall[-1] - fall[0]) / SPEED * HZ)) + 1))
    path = Descent(robot, arm, np.column_stack([np.interp(even, fall, rows[:, j]) for j in range(6)]), even - even[0])
    robot.descents[arm] = path
    try:
        if path.monitor:
            path.retime(path.monitor.speed)
        with path:
            robot.run_path({arm: path})
    finally:
        del robot.descents[arm]
    directory = robot.graph.directory
    np.savez(directory / f"place-{arm}-{len([*directory.glob(f'place-{arm}-*.npz')]) + 1:02d}.npz", log=np.array(path.log))
    contact = path.contact
    follow = "跟随位移未知" if contact.followed_mm is None else f"最近 10 mm 指令手降 {contact.followed_mm} mm"
    robot.log(f"{arm} 下放 · {contact.stop_reason}，J2 负载下降 {contact.unloaded:.2f}，{follow}，未松爪")
    return path
