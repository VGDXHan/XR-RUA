"""Observation and attachment lifetime for one X1 connection. No control session while idle."""

import os
from threading import Event, Thread
from types import SimpleNamespace

from .config import ARMS
from .l0.planner import Planner
from .l1.plan_view import StationDisplay
from .model import message
from .prompts import read
from .recovery import DeviceRecord
from .station.scene import FindQueue, StationScene
from .station.slip import LOST_S, SlipWatch, same_grasp


def _silent(*args, **kwargs):
    pass


class PhysicalState:
    """The station tracker outlives tasks. The kernel, motion queues and RPCs do not."""

    def __init__(self, device):
        self.device = device
        self.scene = self.watch = self.model = None
        self.display = None
        self.initial = None
        self.targets, self.changed, self.sent = {}, {}, {}
        self.felt = set()
        self.notify = print
        self.closed = Event()
        self.warnings = {}
        identity = os.getenv("RUA_DEVICE_ID", "").strip()
        self.record = DeviceRecord(identity, os.getenv("RUA_WORKSPACE_ID", "").strip()) if identity else None

    def save(self, *changed):
        if self.record is None or self.scene is None:
            return
        for arm in changed:
            self.record.pending.pop(arm, None)
            self.record.notes.pop(arm, None)
        try:
            self.record.write(self.initial, self.scene)
        except OSError as exc:
            self.notify(f"未能保存物理状态，{exc}")

    def _observer(self, plan, vision):
        return SimpleNamespace(
            device=self.device, graph=self.device.graph, plan=plan, cancel=self.closed,
            vision=vision, records=SimpleNamespace(turn=0), call_id=None,
            perception=self.display, draw_scene=_silent, log=_silent, emit=_silent,
        )

    def observe(self, stack):
        """Use the station's regular observation pipeline before the first task, with no control session."""
        plan = Planner()
        self.display = stack.enter_context(StationDisplay(plan.kin))
        observer = self._observer(plan, SimpleNamespace(segment=None, completion=None))
        self.scene = StationScene(observer, 0, persistent=True, idle=True)

    def restore(self, robot):
        """Prepare the reference pose before the task takes its first state sample."""
        home = getattr(self.device, "home_joints", None)
        if home is None and self.initial is None and self.record and self.record.initial is not None:
            self.initial = robot.initial.copy()
            self.initial.reshape(2, 7)[:, :6] = self.record.initial
        if home is None and self.initial is not None:
            robot.initial = self.initial.copy()
            robot.origin = {arm: robot.pose(arm, robot.initial) for arm in ARMS}
        robot.goals.update(self.targets)
        robot.goal_changed.update(self.changed)
        robot.felt.update(self.felt)

    def attach(self, robot):
        if self.display is not None:
            self.display.reset()
        if self.initial is None:
            self.initial = robot.initial.copy()
        self.model = robot.identify.model if robot.identify is not None else None
        if self.scene is not None and self.watch is None:
            # The first task starts its own observation epoch, as before. Never run two epochs concurrently.
            self.scene.close()
            self.scene = None
        if self.scene is None:
            self.scene = StationScene(robot, robot.generation, persistent=True)
            robot.live_scene = self.scene
            if self.record:
                self.record.recover(self.scene)
                self.save()
            self.watch = SlipWatch(self.device, self.scene, self._slipped, unavailable=self._unavailable)
        else:
            scene = self.scene
            with scene.cv:
                scene.robot = robot
                scene.finds = FindQueue(scene)
                scene.published.clear()
                scene.capture_times.clear()
                scene.sources.clear()
                scene.last_sources.clear()
                scene.ticks = 0
        robot.live_scene = self.scene
        return self.scene

    def detach(self, robot):
        """Keep the same tracker IDs, geometry and camera stream, without retaining the previous session."""
        scene = self.scene
        if scene is None or scene.robot is not robot:
            return
        scene.finds.join(cancel=True)
        scene.finds.worker.shutdown(wait=True, cancel_futures=True)
        self.changed = robot.goal_changed.copy()
        self.felt = robot.felt.copy()
        if robot.coordinator is not None:
            self.sent = {arm: row for arm, row in robot.coordinator.sent.items() if arm in scene.held}
        with scene.cv:
            self.save()
            scene.finds = scene.preview = None
            for tracker in scene.trackers.values():
                tracker.on_selection = None
            scene.robot = self._observer(
                robot.plan, SimpleNamespace(segment=robot.vision.segment, completion=robot.vision.completion),
            )
            robot.live_scene = None

    def released(self, arms):
        """Measured manual release. A hand opened by the operator supplies no evidence of a landing place."""
        scene = self.scene
        if scene is None:
            return
        with scene.cv:
            for arm in arms:
                self.warnings.pop(arm, None)
                self.felt.discard(arm)
                self.sent.pop(arm, None)
                if arm in scene.held:
                    scene.release(arm, None)
                scene.contact.pop(arm, None)
                scene.reached.pop(arm, None)
                scene.pickup_items.pop(arm, None)
            self.save(*arms)
            scene.cv.notify_all()

    def home(self):
        """Manual Home has verified rest and both empty, closed grippers."""
        self.initial = self.device.state().copy()
        if (home := getattr(self.device, "home_joints", None)) is not None:
            self.initial.reshape(2, 7)[:, :6] = home
        self.released(ARMS)
        self.targets.clear()
        self.changed.clear()

    def alerts(self):
        notes = list(self.record.notes.values()) if self.record else []
        return notes + [text for arm, (held, text) in self.warnings.copy().items()
                        if same_grasp(held, self.scene.held.get(arm))]

    def _slipped(self, arm, resistance):
        if queues := self.device.queues:
            queues._slipped(arm, resistance)
        else:
            self._warn(arm, f"夹爪阻力 {resistance:.2f}，持续偏低超过 {LOST_S:g} 秒")

    def _unavailable(self, arm, reason):
        if self.device.queues is None:
            self._warn(arm, f"夹爪反馈不可用，{reason}")

    def _warn(self, arm, reason):
        held = self.scene.held.get(arm)
        if self.closed.is_set() or held is None or arm in self.watch.opening:
            return
        name = self.scene.trackers[held[0]].label
        text = f"持物告警 · {arm} {name} · {reason}，请检查是否仍夹牢。"
        self.warnings[arm] = (held, text)
        self.notify(text)
        model = self.model
        if model is not None:
            Thread(target=self._analyze, args=(model, arm, held, text), name="holding-check", daemon=True).start()

    def _analyze(self, model, arm, held, text):
        """Text-only answer from GLM. There is no agent, Python kernel or tool dispatch here."""
        with self.scene.cv:
            try:
                pictures = [self.scene.fresh().raw.rgb]
            except ValueError:
                pictures = []
        try:
            messages = [message("system", read("runtime/holding.txt")), message("user", text, pictures)]
            reply = model.answer(messages, self.closed, timeout=8)
        except (RuntimeError, ValueError) as exc:
            reply = f"分析失败，{exc}"
        if reply and not self.closed.is_set() and same_grasp(held, self.scene.held.get(arm)):
            self.notify(f"持物分析 · {arm} · {reply}")

    def close(self):
        self.closed.set()
        self.model = None
        if self.watch is not None:
            self.watch.close()
        if self.scene is not None:
            self.scene.close()
