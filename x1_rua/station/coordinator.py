"""One writer for X1. Independent trajectories join and leave on the same 50 Hz clock."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from queue import SimpleQueue
from threading import Thread
from time import monotonic

import numpy as np

from ..action import current
from ..config import ARMS, HZ
from ..l0.device import Paused, grip_start
from ..l0.motion import ArmConflict
from ..l1.follow import LivePath
from ..l1.plan_view import StationDisplay
from ..l1.scene import JOINT_TOLERANCE
from .squeeze import Closing, Release

PERIOD = 1 / HZ
GRIP_TICKS = round(0.75 * HZ)  # same time allowed for contact feedback as X1.execute
ENTRY_TICKS = round(0.4 * HZ)  # a newcomer starts this long after its check began, one check takes 0.1 to 0.2 s
# How far ahead the deviation of this moment counts on a way travelled before. Longer than a check and a stop take, and
# every new deviation is checked at once.
NEAR_TICKS = round(0.5 * HZ)


class Retraced(np.ndarray):
    """A path the arm has just travelled, backwards. `off` is how far it was from each row then, measured minus sent.

    A loaded wrist sticks and hangs behind to the other side once it turns back. What it was off by at the turn says
    nothing about the rest of the way, what it was off by there does.
    """

    off = None
    turn = 0  # index of the last outward command when both directions share a stream

    @classmethod
    def of(cls, rows, off):
        path = np.array(rows, dtype=float).view(cls)
        path.off = off
        return path

    @staticmethod
    def back(rows):
        """Skip the turn and retrace three outward intervals every two ticks."""
        rows = np.asarray(rows)
        mid = (rows[-2::-3] + rows[-3::-3]) / 2
        return np.stack((mid, rows[-4::-3]), axis=1).reshape(-1, rows.shape[1])

    @classmethod
    def round_trip(cls, rows, planned, previous, offsets):
        """Both segments share the pretilt point."""
        off = planned - rows
        path = cls.of(np.vstack((rows, cls.back(rows), cls.back(previous))),
                      np.vstack((off, cls.back(off), cls.back(offsets))))
        path.turn = len(rows) - 1
        return path

    @property
    def measured(self):
        return np.asarray(self) + self.off


@dataclass(eq=False)
class Stream:
    paths: dict
    grips: dict
    monitor: object
    done: Future = field(default_factory=Future)
    tick: int = 0
    rows: dict = field(default_factory=dict)
    fingers: dict = field(default_factory=dict)
    lag: dict = field(default_factory=dict)
    checked: dict = field(default_factory=dict)  # the lag the last check assumed
    sag: dict = field(default_factory=dict)  # measured minus sent joints the last check assumed
    went: dict = field(default_factory=dict)  # measured minus sent joints at each tick so far
    origin: dict | None = field(default_factory=current.get)
    deferred: bool = False
    replaced: bool = False  # another path since the last refresh, not only a deviation from it

    def preview(self, arm, planned):
        """Read by the display. Use the geometric plan before load compensation and the measured lag."""
        path = self.paths[arm]
        if isinstance(path, LivePath):
            rows = path.snapshot()
        elif isinstance(path, Retraced):
            rows = path.measured
        else:
            rows = path if planned is None else planned
        reached = min(self.tick, len(rows)) - 1 - self.lag.get(arm, 0)
        return rows, max(0, reached)

    def prepare(self, device, row):
        """Project the same constrained gripper setpoints used by the writer."""
        start = grip_start(self.paths)
        for arm, goal in self.grips.items():
            actual = row[7 * ARMS.index(arm) + 6]
            if not np.isfinite(actual):
                raise RuntimeError(f"{arm} 夹爪反馈无效")
            previous = min(device.gripper_targets.get(arm, 1.), actual)
            limited = partial(device.task.constraints.gripper_target, arm, elapsed_s=PERIOD)
            if isinstance(goal, Closing | Release):
                self.fingers[arm] = goal.plan(limited, previous, start)
                continue
            schedule = [None] * start
            while True:
                step = limited(previous, goal)
                if step == previous and step != goal:
                    raise RuntimeError(f"{arm} 夹爪约束未向目标推进")
                schedule.append(step)
                if step == goal:
                    break
                previous = step
            self.fingers[arm] = schedule

    def refresh(self, row):
        """Align the remaining paths with feedback. True when something differs from what was last checked.

        An arm holds its place a little off the angles it was sent, and that is no news for as long as it stays the same.
        """
        changed = self.replaced = False
        for arm, path in self.paths.items():
            rows = path.snapshot() if isinstance(path, LivePath) else path
            if self.rows.get(arm) is not rows:
                self.rows[arm] = rows
                changed = self.replaced = True
            offset = 7 * ARMS.index(arm)
            actual = row[offset:offset + 6]
            sent = min(self.tick, len(rows)) - 1
            if sent < 0:
                self.lag[arm] = self.checked[arm] = 0
                self.sag[arm] = actual - rows[0]
                continue
            if isinstance(rows, Retraced) and self.tick == rows.turn:
                changed = True  # recheck the return with the outward readings, without pausing the writer
            # Search backwards only to the last confirmed sample. A repeated pose
            # in a shake must never be matched to an earlier stroke.
            off = (actual - rows[max(0, sent - self.lag[arm] - 1):sent + 1])[::-1]
            error = np.max(abs(off - self.sag[arm]), axis=1)
            self.lag[arm] = behind = int(np.argmin(error)) if error[0] > JOINT_TOLERANCE else 0
            if error[behind] > JOINT_TOLERANCE:
                self.sag[arm] = off[behind]
                changed = True
            # One tick is the spacing of the samples that are checked.
            if abs(behind - self.checked[arm]) > 1:
                self.checked[arm] = behind
                changed = True
        return changed

    @property
    def grasped(self):
        """Nothing is left but a hand that has felt its body and only looks once more. The arm may go on."""
        return not self.paths and all(isinstance(goal, Closing) and goal.felt for goal in self.grips.values())

    @property
    def length(self):
        return max(
            [len(p) for p in self.rows.values()]
            + [max(len(steps), grip_start(self.paths) + GRIP_TICKS) for steps in self.fingers.values()]
        )

    def project(self, paired, *, measured, wait=0):
        """Pad only the prediction, never an arm's execution or completion time. The stream starts after `wait` rows."""
        for arm, path in self.rows.items():
            offset = 7 * ARMS.index(arm)
            start = max(0, self.tick - self.lag.get(arm, 0)) if measured else self.tick
            rest = np.asarray(path[start:])
            if len(rest):
                rest = rest + self.sag[arm]
                if isinstance(path, Retraced):
                    turn = max(0, path.turn - start)
                    far = np.clip((np.arange(len(rest)) - turn) / NEAR_TICKS, 0, 1)[:, None]
                    rest += far * (path.off[start:] - self.sag[arm])
                paired[wait:wait + len(rest), offset:offset + 6] = rest
                paired[wait + len(rest):, offset:offset + 6] = rest[-1]
        for arm, schedule in self.fingers.items():
            offset = 7 * ARMS.index(arm) + 6
            for i, goal in enumerate(schedule[self.tick:]):
                if goal is not None:
                    paired[wait + i, offset] = goal
            if self.tick < len(schedule):
                paired[wait + len(schedule) - self.tick:, offset] = schedule[-1]

    def commands(self, device, row, joints, grips):
        for arm, rows in self.rows.items():
            if self.tick < len(rows):
                self.monitor(arm, device.joint_feedback(arm), rows[max(0, self.tick - 1)])
                joints[arm] = rows[self.tick]
                offset = 7 * ARMS.index(arm)
                self.went.setdefault(arm, []).append(row[offset:offset + 6] - rows[self.tick])
                if isinstance(rows, Retraced) and self.tick < rows.turn:
                    # Match the whole and half ticks sampled by Retraced.back.
                    group, phase = divmod(rows.turn - self.tick, 3)
                    index = rows.turn + 2 * group
                    if phase == 0:
                        rows.off[index] = self.went[arm][-1]
                    elif phase == 1:
                        rows.off[index + 1] = (self.went[arm][-2] + self.went[arm][-1]) / 2
                if isinstance(self.paths[arm], LivePath):
                    self.paths[arm].mark_sent(self.tick)
        for arm, steps in self.fingers.items():
            if isinstance(self.grips[arm], Closing | Release):
                self.grips[arm].feel(device.gripper_frames(arm), row[7 * ARMS.index(arm) + 6], self.tick)
            if self.tick < len(steps) and steps[self.tick] is not None:
                if not np.isfinite(row[7 * ARMS.index(arm) + 6]):
                    raise RuntimeError(f"{arm} 夹爪反馈无效")
                grips[arm] = steps[self.tick]


class TrajectoryCoordinator:
    """Only this thread admits streams and writes to the device. The checks run beside it and never hold up a tick."""

    def __init__(self, robot, scene, abort):
        self.robot, self.scene, self.abort = robot, scene, abort
        self.device = robot.device
        self.incoming = SimpleQueue()
        self.active = []
        self.sent = {}  # joints last sent to each arm in this task
        self.went = {}  # measured minus sent joints at each tick of the last path of each arm
        self.log, self.logs = [], 0
        self.checks = ThreadPoolExecutor(max_workers=1, thread_name_prefix="station-check")
        self.thread = Thread(target=self._run, name="station-executor", daemon=True)
        self.thread.start()

    def execute(self, paths, grips, *, monitor):
        stream = Stream(paths, grips or {}, monitor)
        display = getattr(self.robot, "perception", None)
        with display.executing(stream) if paths and isinstance(display, StationDisplay) else nullcontext():
            self.incoming.put(stream)
            return stream.done.result()

    def close(self):
        self.incoming.put(None)
        self.thread.join()
        self.checks.shutdown(wait=True)

    def routes(self):
        """Rows each moving arm still has to travel, for planning the other one."""
        out = {}
        for stream in self.active.copy():
            for arm, rows in stream.rows.items():
                if len(rest := np.asarray(rows)[stream.tick:]) > 1:
                    out[arm] = rest
        return out

    def cancelled(self):
        return self.abort.is_set() or self.robot.cancel.is_set() or self.scene.closing()

    def _check(self, row, active, held, entering=None):
        """Start checking both arms against each other over all that is left, from where they really are."""
        world = replace(self.scene.frame.world, held=held)
        streams = [(s, 0) for s in active] + ([(entering, ENTRY_TICKS)] if entering else [])
        length = max(s.length - s.tick + wait for s, wait in streams)
        lag = max(max(s.lag.values(), default=0) for s, _ in streams)
        # Check the actual command sequence first. When one arm trails, also check
        # the time shift inferred from the feedback against the other arm.
        pairs = []
        for measured in ((False, True) if lag else (False,)):
            paired = np.tile(row, (length + (lag if measured else 0), 1))
            for stream, wait in streams:
                stream.project(paired, measured=measured, wait=wait)
                for arm in stream.rows:
                    # Near a stop the assumed deviation would carry the prediction where no joint can go.
                    joints = np.s_[wait:, 7 * ARMS.index(arm):7 * ARMS.index(arm) + 6]
                    paired[joints] = np.clip(paired[joints], *self.robot.plan.kin.limits(arm))
            pairs.append(paired)

        def run():
            for paired in pairs:
                self.robot.graph.planner.coordinate(row, world, paired, self.cancelled)

        return self.checks.submit(run)

    def _run(self):
        while True:
            first = self.incoming.get()
            if first is None:
                return
            active, waiting = [], [first]
            self.active = active
            try:
                self._stream(active, waiting)
            except Exception as exc:
                for stream in active + waiting:
                    if not stream.done.done():
                        stream.done.set_exception(exc)
            self._save_log()

    def _save_log(self):
        """When each tick was sent, how long sending took, and the joints sent and measured. Written while nothing moves."""
        if self.log:
            self.logs += 1
            at, took, checking, sent, row = zip(*self.log, strict=True)
            np.savez_compressed(
                self.robot.graph.directory / f"dispatch-{self.logs:02d}.npz",
                at=at, took=took, checking=checking, sent=np.array(sent), row=np.array(row),
            )
            self.log = []

    @staticmethod
    def _admit(active, stream):
        """A new order for a hand ends what it still did for the last one."""
        active[:] = [s for s in active if not s.grips.keys() & stream.grips.keys()]
        active.append(stream)

    def _stream(self, active, waiting):
        previous_held = {}
        recheck = False
        review = None  # check of the running streams
        entry = None  # check of a newcomer beside them, and the tick it was checked to start at
        count = 0
        deadline = monotonic()
        while active or waiting:
            if self.cancelled():
                raise Paused()
            while not self.incoming.empty():
                candidate = self.incoming.get()
                if candidate is None:
                    self.incoming.put(None)
                    raise Paused()
                waiting.append(candidate)
            for stream in waiting:
                if not stream.deferred:
                    self.device.start_stream(stream.paths)
            row = self.device.state()
            with self.scene.cv:
                held = self.scene.held.copy()
            replaced = held.keys() != previous_held.keys() or any(held[a] is not previous_held[a] for a in held)
            recheck |= replaced
            previous_held = held
            for stream in active:
                recheck |= stream.refresh(row)
                replaced |= stream.replaced
            if not active:
                review = None
            if review and review.done():
                review.result()  # a conflict stops both arms here
                review = None
            if replaced:
                entry = None  # the newcomer was checked beside something else
            if recheck and review is None:
                review = self._check(row, active, held) if active else None
                recheck = False
            if waiting and all(stream.done.done() for stream in active):
                # Nothing moves yet, so the first check may take its time.
                waiting[0].prepare(self.device, row)
                waiting[0].refresh(row)
                self._check(row, waiting[:1], held).result()
                self._admit(active, waiting.pop(0))
                entry = None  # it was for this one, never for the next in the queue
                deadline = monotonic()
            elif waiting and not waiting[0].deferred:
                if entry and entry[0].done():
                    try:
                        entry[0].result()
                        if count == entry[1]:
                            self._admit(active, waiting.pop(0))
                            entry = None
                            recheck = True  # both once more, from where they are by now
                    except ArmConflict as exc:
                        # Keep the running trajectory. Re-evaluate the newcomer at the
                        # measured end pose, before sending any of its commands.
                        waiting[0].deferred = True
                        self.robot.log(f"双臂轨迹冲突，推迟新动作 · {exc}")
                        entry = None
                elif entry is None or count >= entry[1]:
                    waiting[0].prepare(self.device, row)
                    waiting[0].refresh(row)
                    entry = self._check(row, active, held, waiting[0]), count + ENTRY_TICKS

            joints, grips = {}, {}
            for stream in active:
                stream.commands(self.device, row, joints, grips)
            if self.cancelled():
                raise Paused()
            # Processing belongs to this tick. Never catch up after a slow RPC.
            now = monotonic()
            if grips or now - deadline >= PERIOD:
                deadline = now
            deadline += PERIOD
            self.device.send_tick(joints, grips)
            self.sent |= joints
            for stream in active:
                if stream.origin is not None and not stream.origin.get("sent"):
                    if joints.keys() & stream.paths.keys() or grips.keys() & stream.grips.keys():
                        stream.origin["sent"] = True
                        self.robot.emit("first_command", turn=stream.origin["turn"], rpc=stream.origin["id"],
                                        arm=stream.origin.get("arm"))
                self.went |= stream.went
            self.log.append((
                now, monotonic() - now, bool(review or entry),
                np.concatenate([joints.get(a, np.full(6, np.nan)) for a in ARMS]), row,
            ))
            count += 1
            if not getattr(self.device, "simulated", False):
                self.robot.cancel.wait(max(0., deadline - monotonic()))
            if self.cancelled():
                raise Paused()
            for stream in active.copy():
                stream.tick += 1
                ended = stream.tick >= stream.length
                if stream.done.done():
                    for arm, goal in stream.grips.items():
                        if goal.resting or ended:
                            self.robot.goals[arm] = float(goal)
                elif ended or stream.grasped:
                    stream.done.set_result(stream.tick)
                if ended:
                    active.remove(stream)
                    recheck = True
