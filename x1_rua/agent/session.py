"""Own the resources for one task, including partially initialized sessions."""

import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime
from functools import partial
from threading import Condition

from rua_harness.kernel.host import CallFailed, Kernel

from ..duplex import Ledger, StopToken
from ..history import History
from ..identify import Identifier
from ..l0.device import checkpoint
from ..l1.robot import Robot
from ..model import ASTRA
from ..skills import references
from ..station.fill import check_fill
from ..station.pour_log import PourLog
from ..task_state import decision_snapshot, publish
from ..trace import archive, current
from .context import ContextBuilder
from .events import Timeline
from .inbox import Inbox
from .policy import Policy

REMARK = "用户插话，本轮已停下"


class Session:
    def __init__(
        self,
        device,
        instruction,
        cancel,
        engines,
        notify,
        show,
        *,
        task_factory,
        spec,
        log_root,
        state_file,
        draw_scene,
        model,
        draw_perception=None,
        inbox=None,
        conversation=None,
    ):
        self.device, self.cancel = device, cancel
        self.notify = notify
        self.engines = engines
        self.monitors = set()
        self.monitor_workers = set()
        self.policy = (
            Policy(model) if model is not None else Policy(engines, legacy_log=self.log)
        )
        self.directory = log_root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.directory.mkdir(mode=0o700, parents=True)
        self.events = Timeline(self.directory)
        self.state_file, self.snapshot = state_file, None
        self.turn = 0
        self.next_step = 1
        self.next_views = None
        self.robot = Robot(device, instruction, cancel, engines.segment, self.log, show)
        self.robot.emit = self.events.emit
        if self.robot.graph and hasattr(self.robot.graph, "sam3"):
            self.robot.vision.segment = self.robot.graph.sam3
        else:
            self.robot.vision.completion = getattr(engines, "dense", None)
        if draw_scene:
            self.robot.draw_scene = draw_scene
        self.draw_perception = draw_perception
        self.spec = spec
        self.task = task_factory(instruction, self.robot)
        if self.task.spec != spec:
            raise ValueError("任务与权限清单不匹配")
        self.task_no = None
        self.inputs = None
        self.conversation = conversation
        if self.task.skilled:
            if self.conversation is None:
                from ..conversation import Conversation

                self.conversation = Conversation(log_root)
            self.robot.object_ids = self.conversation.ids
            prompts = self.task.prompts
            prompts.active_skills = tuple(k for k in self.conversation.skills if k in prompts.catalog)
            if prompts.active_skills:
                prompts.reload()
        self.asking = StopToken(cancel)  # side questions end with the session
        if hasattr(model, "answer"):
            if getattr(model, "model", None) == ASTRA:
                self.robot.check_fill = partial(check_fill, model, directory=self.directory, notify=self.log)
            self.robot.identify = Identifier(
                model, references, self.directory, self.log, self.asking
            )
        self.ledger = None
        self.pending_motion = {}  # source turn -> archive until its last ticket settles
        self.draft = None
        self.failures = 0
        self.variables = {}
        self.scene_handles = {}
        self.changed = Condition()  # guards the current turn, what it was told and its draft
        self.work = None  # the turn that can be interrupted
        self.reasons = []  # new feedback to append without losing the last execution and images
        self.inbox = inbox or Inbox()
        self.inbox.on_text = self.remarked

    def cancel_monitors(self):
        for monitor in tuple(self.monitors):
            monitor.close()

    def shutdown_monitors(self):
        with self.changed:
            self.cancel_monitors()
            workers = self.monitor_workers.copy()
        for worker in workers:
            worker.join()

    def interrupt(self, reason):
        """Stop what goes on and think again with the reason. Any thread may call it at any time."""
        with self.changed:
            self.cancel_monitors()
            work = self._hold()
            if work is None:
                self.reasons.append(reason)
                self.stop_between_turns(reason)
        self._stop(work, reason)

    def remarked(self):
        """The user said something. A turn that starts just now has taken it already."""
        with self.changed:
            self.cancel_monitors()
            work = self._hold() if self.inbox.texts else None
            if work is None and self.inbox.texts:
                self.stop_between_turns(REMARK)
        self._stop(work, REMARK)

    def stop_between_turns(self, reason):
        queues = getattr(self.task, "queues", None)
        if queues and any(not job.done() for job in queues.jobs.values()):
            queues.interrupt(reason)

    def _hold(self):
        """The current turn, kept open until its arms have been told to stop."""
        if self.work is not None:
            self.work.halting += 1
        return self.work

    def _stop(self, work, reason):
        if work is None:
            return
        try:
            work.interrupt(reason)
        finally:
            with self.changed:
                work.halting -= 1
                self.changed.notify_all()
        self.log(reason)
        self.events.emit("interrupt", turn=work.ledger.turn, reason=reason)

    def hear(self, texts):
        """The main model receives remarks verbatim with the current state."""
        turn = max(self.turn - 1, 1)
        for text in texts:
            if self.conversation:
                self.conversation.user(text, self.turn)
            self.log("用户补充 · " + text)
            self.context.instruction += f"\n用户在第 {turn} 轮补充：{text}"

    def end_task(self, summary, status):
        """A last remark can arrive after the final decision or just before a pause."""
        if self.conversation:
            for text in self.inbox.take():
                self.conversation.user(text, self.turn + 1)
            self.conversation.end_task(summary, status)
            self.conversation.checkpoint(getattr(self.device, "physical", None))

    def log(self, line):
        try:
            with (self.directory / "task.log").open("a", encoding="utf-8") as f:
                f.write(time.strftime("%H:%M:%S  ") + line + "\n")
        except OSError:
            pass
        self.notify(line)

    def compress(self, messages, stop):
        path = self.directory / datetime.now().strftime("compression_%H%M%S_%f")
        self.events.emit(
            "request", turn=self.turn, kind="compression", source=path.name
        )
        with archive(path, self.notify, stop):
            return self.policy.compress(messages, stop)

    @contextmanager
    def archive_turn(self, source):
        self.inputs = None
        try:
            with archive(self.directory / source, self.notify, self.cancel) as record:
                trace = current.get()
                if self.conversation:
                    record.update(conversation=self.conversation.id, task_no=self.task_no,
                                  conversation_turn=self.conversation.next_turn)
                yield record
        finally:
            if self.conversation and self.inputs:
                self.conversation.record(self.turn, record, self.inputs.views, self.inputs.snapshot)
                self.inputs = None
                if any(a.get("submitted") and "ticket" in a for a in record.get("actions", ())):
                    self.pending_motion[self.turn] = trace

    def collect_motion(self):
        if not self.pending_motion:
            return
        queues = self.task.queues
        queues.collect()
        for turn, trace in list(self.pending_motion.items()):
            calls = trace.info["actions"]
            if Ledger.settle(calls, queues.outcomes):
                trace.save(trace.finish)
                self.conversation.update_actions(trace.info["conversation_turn"], calls)
            if not any(a.get("submitted") and "ticket" in a for a in calls):
                del self.pending_motion[turn]

    def preview(self, inputs):
        self.inputs = inputs
        if self.state_file is not None:
            self.snapshot = decision_snapshot(
                self.directory.name,
                self.turn,
                inputs.block,
                inputs.request,
                inputs.cameras,
                inputs.latest,
            )
            self.snapshot["task"] = self.spec.name
            if self.task.skilled:
                self.snapshot["activeSkills"] = list(self.task.prompts.active_skills)
            self.snapshot["stateViews"] = list(inputs.state_views)
            publish(self.state_file, self.snapshot, self.log)

    @contextmanager
    def open(self):
        with ExitStack() as stack:
            checkpoint(self.cancel)
            robot, task = self.robot, self.task
            writer = stack.enter_context(ThreadPoolExecutor(1, thread_name_prefix="pour-log"))
            robot.pour_log = partial(PourLog, self.directory, writer, emit=self.events.emit)
            stack.callback(self.asking.revoked.set)
            if robot.graph and hasattr(robot.graph,"sam3"):
                stack.callback(robot.graph.unbind)
            physical = getattr(self.device, "physical", None) if task.skilled else None
            if physical and physical.display is not None:
                robot.perception = physical.display
            elif self.draw_perception is not None and not getattr(self.device, "simulated", False):
                from ..l1.perception_view import PerceptionRenderer

                # Join the display worker only after the control session has ended.
                robot.perception = stack.enter_context(PerceptionRenderer(self.draw_perception, robot.plan.kin))
            self.kernel = Kernel(
                self.directory / "cells",
                robot.dispatch,
                proxy=getattr(task, "kernel_proxy", "rua_harness.benches.robotwin.proxy"),
                idle_s=20,
                total_s=180,
            )
            self.kernel.cancelled = self.cancel.is_set
            stack.callback(self.kernel.close)
            if physical:
                stack.callback(physical.detach, robot)
            if self.spec.control:
                stack.callback(self.device.end)
                self.device.begin(self.cancel, constraints=task.constraints)
            self.kernel.start()
            compression = task.prompts.compression
            enabled = compression and self.policy.compress
            self.history = History(
                self.compress if enabled else None, compression, self.log
            )
            stack.callback(self.history.close)
            if not physical:
                stack.callback(robot.close_scene)
            self.pool = stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-units")
            )
            self.producer = stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-lookahead")
            )
            _, self.instruction = task.context(robot)
            prefix = (
                "仿真任务 · "
                if getattr(self.device, "simulated", False)
                else "实机任务 · "
            )
            self.log(prefix + self.instruction)
            task.setup(self.kernel, robot)
            if hasattr(task, "queues"):
                task.queues.on_slip = self.interrupt
            robot.api.freeze(task.enabled_tools)
            self.context = ContextBuilder(
                robot, task, self.instruction, {}, conversation=self.conversation,
                compress=self.compress if self.policy.compress else None, log=self.log,
            )
            stack.callback(self.shutdown_monitors)
            completed = False
            try:
                yield self
                completed = not self.cancel.is_set()
            finally:
                if self.draft:
                    self.draft.discard("session_closed")
                if self.pending_motion:
                    queues = task.queues
                    if not completed:
                        queues.abort.set()
                    try:
                        queues.join()
                    except CallFailed as exc:
                        self.log(exc.text)
                    finally:
                        self.collect_motion()
                if self.snapshot is not None:
                    self.snapshot["phase"] = "ended" if completed else "interrupted"
                    publish(self.state_file, self.snapshot, self.log)
