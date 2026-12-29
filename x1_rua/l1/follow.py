"""Follow a moving target by replacing the part of a joint path that has not been sent yet.

The hand keeps its planned motion relative to the target. Only the target's own track is updated,
so an approach that was checked once keeps its shape while the target moves.
"""

from dataclasses import dataclass, replace
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np
from scipy.interpolate import CubicSpline

from ..config import ARMS, HZ
from ..l0.joint_planner import _rate_ratio
from .plan_view import planning_view

MOVING = 0.02  # m/s, faster targets need prediction
LEAD = round(0.3 * HZ)  # ticks between now and the first replaced one, for solving and checking
BLEND = round(0.6 * HZ)
SHORT_BLEND = round(0.2 * HZ)
BRAKE = round(0.3 * HZ)  # slow down after the last tick that has to match the target
KNOT = 5  # ticks between inverse kinematics solutions
UPDATE_M = 0.003  # smaller corrections are measurement noise
LAG_M = 0.03  # the target may be this far from its predicted place while the path can still be corrected
CONTACT_M = 0.012  # afterwards a target at rest may only be nudged by the fingers
STALE_S = 0.8
LOOKAHEAD_S = 2.0  # typical time to reach a target, for the first plan
LOOKAHEAD_M = 0.25


def speed(item):
    return float(np.linalg.norm(item.get("velocity") or (0.0, 0.0, 0.0)))


def ahead(frame, key):
    """The same scene with one moving target where the hand can expect to meet it."""
    item = frame.items[key]
    shift = np.asarray(item["velocity"]) * LOOKAHEAD_S
    shift *= min(1.0, LOOKAHEAD_M / max(float(np.linalg.norm(shift)), 1e-9))
    items = frame.items | {key: dict(item, center=tuple((np.asarray(item["center"]) + shift).tolist()))}
    objects = tuple(
        replace(o, center=o.center + shift) if o.name == key else o for o in frame.world.objects
    )
    world = replace(frame.world, objects=objects)
    if model := item.get("model"):
        transform = model.pose.transform.copy()
        transform[:3, 3] += shift
        prediction = replace(model, pose=replace(model.pose, transform=transform, source="predicted"))
        models = frame.models | {key: prediction}
        items[key].update(model=prediction, top=prediction.point("top"), bottom=prediction.point("bottom"))
        return replace(frame, items=items, models=models, world=replace(world, models=models))
    return replace(frame, items=items, world=world)


def without(world, key):
    """The final approach is fixed relative to a moving target and was checked when it was planned."""
    return replace(world, objects=tuple(o for o in world.objects if o.name != key))


@dataclass(frozen=True)
class Track:
    center: np.ndarray
    velocity: np.ndarray
    at: float  # monotonic time of the observation

    @property
    def moving(self):
        return float(np.linalg.norm(self.velocity)) > MOVING

    def place(self, time):
        return self.center + self.velocity * (time - self.at) if self.moving else self.center


class LivePath:
    """Joint rows of one arm. The execution loop reads them tick by tick, a follower replaces the rest."""

    def __init__(self, rows, key, track, *, grip=False):
        self._rows = np.asarray(rows, dtype=float)
        self._lock = Lock()
        self.key, self.track = key, track
        self.sent = -1
        self.arrival = len(self._rows) - 1  # the hand is in place from this tick on
        self.grip_from = self.arrival if grip else 0

    def __len__(self):
        return len(self._rows)

    def __array__(self, dtype=None, copy=None):
        return np.array(self._rows, dtype=dtype)

    def __getitem__(self, index):
        with self._lock:
            if isinstance(index, (int, np.integer)) and index >= 0:
                self.sent = max(self.sent, int(index))
            return self._rows[index]

    def copy(self):
        return self._rows.copy()

    def snapshot(self):
        """A splice replaces the array. A reader keeps the exact version it checked."""
        with self._lock:
            return self._rows

    def mark_sent(self, index):
        with self._lock:
            self.sent = max(self.sent, index)

    def splice(self, start, rows):
        """Replace everything from one tick on. Refuse if that tick has already been sent."""
        with self._lock:
            if start <= self.sent:
                return False
            self._rows = np.vstack((self._rows[:start], rows))
            return True

    def holds(self, item, time):
        """Whether an observation agrees with the track this path was built for."""
        if not item.get("visible"):
            return False
        if self.sent >= self.arrival and item.get("source") == "occluded":
            return True  # the closing hand covers it, contact decides
        if self.track.moving and self.sent < self.arrival and time - self.track.at > STALE_S:
            return False
        limit = LAG_M if self.track.moving or self.sent < self.arrival - LEAD else CONTACT_M
        return bool(np.linalg.norm(np.subtract(item["center"], self.track.place(time))) <= limit)

    def world(self, world):
        return without(world, self.key) if self.track.moving else world


class Follower:
    """Rebuild one arm's remaining path for every new observation of its target."""

    def __init__(self, robot, scene, arm, key, rows, planned, check, *, hold_s=0.0):
        """`planned` is the target centre the rows were planned for. `check` names what a joint suffix would touch."""
        self.scene, self.arm, self.check = scene, arm, check
        self.robot = robot
        self.plan = robot.plan
        self.log = robot.log
        self.hold = round(hold_s * HZ)
        poses = np.array([self.plan.fk(arm, q) for q in rows])
        planned = np.asarray(planned, float)
        self.grip = poses[-1][:3, 3] - planned  # hand relative to the target once in place
        self.aim = np.tile(poses[-1][:3, 3], (len(rows), 1))  # where the hand would be if already in place
        self.offset = poses[:, :3, 3] - self.aim
        self.turn = poses[:, :3, :3]
        self.path = LivePath(rows, key, Track(planned, np.zeros(3), monotonic()), grip=hold_s > 0)
        self.stop = Event()
        self.thread = Thread(target=self._run, name="follow-" + arm, daemon=True)
        self.seen = None
        self.rejected = ""

    def __enter__(self):
        self.thread.start()
        return self.path

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def _run(self):
        while not self.stop.is_set():
            with self.scene.cv:
                self.scene.cv.wait(0.05)
                frame = self.scene.frame
                if frame is None or frame.seq == self.seen or not self.scene.moving:
                    continue
            self.seen = frame.seq
            try:
                self.update(frame)
                self.rejected = ""
            except Exception as exc:  # noqa: BLE001 - the path planned before stays valid
                if not self.rejected:
                    self.log(f"{self.arm} 跟踪修正未采用 · {exc}")
                self.rejected = str(exc) or type(exc).__name__

    def goal(self):
        """Pose of the hand at the end of the current path."""
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = self.turn[-1], self.aim[-1]
        return pose

    def update(self, frame, *, start=None):
        """Move the remaining path to the predicted target. Before dispatch, start=0 replaces all of it."""
        item, live = frame.items.get(self.path.key, {}), self.path
        if not item.get("visible") or item.get("source") == "occluded":
            return
        velocity = np.asarray(item.get("velocity") or (0.0, 0.0, 0.0), float)
        track = Track(np.asarray(item["center"], float), velocity, frame.received)
        now, sent = monotonic(), live.sent
        first = max(sent, 0) + LEAD if start is None else start
        if first >= live.arrival:
            return  # too late to change the approach, coast on the last prediction
        last = live.arrival + self.hold + (BRAKE if track.moving else 0)
        size = max(last + 1, len(live))
        pad = size - len(live)
        old = np.pad(np.asarray(live), ((0, pad), (0, 0)), mode="edge")
        aim = np.pad(self.aim, ((0, pad), (0, 0)), mode="edge")
        offset = np.pad(self.offset, ((0, pad), (0, 0)), mode="edge")
        turn = np.pad(self.turn, ((0, pad), (0, 0), (0, 0)), mode="edge")
        ticks = np.arange(first, size)
        # Seconds after the observation, slowing to a stop once the hand no longer has to match the target.
        braked = np.clip(ticks - (last - BRAKE), 0, BRAKE)
        lead = (ticks - max(sent, 0)) / HZ + now - frame.received
        lead -= (np.maximum(ticks - (last - BRAKE), 0) - braked + braked**2 / (2 * BRAKE)) / HZ
        predicted = track.center + (velocity * lead[:, None] if track.moving else 0.0) + self.grip
        change = predicted - aim[first:]
        needed = change[live.arrival - first :]
        if float(np.linalg.norm(needed, axis=1).max()) < UPDATE_M:
            live.track = track
            return
        span = min(BLEND, max(SHORT_BLEND, live.arrival - first))
        u = np.clip((ticks - first) / span, 0.0, 1.0)
        aim[first:] += (u * u * (3 - 2 * u))[:, None] * change
        rows = self._solve(first, old, aim + offset, turn)
        before = old[max(0, first - 2) : first]
        if _rate_ratio(np.vstack((before, rows))) > 1.0:
            raise ValueError("目标移动过快，手臂跟不上")
        rest = np.vstack((frame.row[7 * ARMS.index(self.arm) :][:6], old[max(sent, 0) : first], rows))
        world = without(frame.world, live.key) if track.moving else frame.world
        # Every replacement, including the initial update, must pass the same MoveIt query.
        with planning_view(self.robot, frame, self.arm, on_success=True):
            if reason := self.check(frame.row, world, self.arm, live.key, rest):
                raise ValueError(reason)
            if not live.splice(first, rows):
                raise ValueError("修正来得太晚")
        live.track, self.aim, self.offset, self.turn = track, aim, offset, turn

    def _solve(self, first, old, position, turn):
        """Solve a few ticks and spread the joint correction smoothly over the rest."""
        knots = np.unique(np.r_[np.arange(first, len(old), KNOT), len(old) - 1])
        delta, last = [np.zeros(6)], np.zeros(6)
        for n in knots[1:]:
            last = self.plan.solve(self.arm, old[n] + last, position[n], turn[n]) - old[n]
            delta.append(last)
        ticks = np.arange(first, len(old))
        if len(knots) < 2:
            return old[first:]
        curve = CubicSpline(knots, np.array(delta), bc_type="clamped")
        lower, upper = self.plan.kin.limits(self.arm)
        return np.clip(old[first:] + curve(ticks), lower, upper)
