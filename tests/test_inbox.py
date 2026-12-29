"""Interrupting and supplementing instructions, with a fake station. No GPU, no network, no hardware."""

import json
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rua_harness.kernel.host import CallFailed

from tests.test_rua import FakeDevice, Responses, tool_reply
from tests.test_scene import Synthetic
from x1_rua.agent.events import read_events
from x1_rua.agent.inbox import Inbox
from x1_rua.agent.tools import Effect
from x1_rua.agent.types import Verdict
from x1_rua.runtime import run_session
from x1_rua.tasks.base import Task
from x1_rua.tasks.catalog import COCKTAIL


class Queues:
    """Arms whose motions last until `hold` is set. The parts of Motion that the session uses."""

    def __init__(self, cancel):
        self.cancel = cancel
        self.hold = Event()
        self.hold.set()
        self.begun = Event()
        self.abort = Event()
        self.halt = self.trouble = ""
        self.jobs, self.done = {}, []
        self.scene = Mock()
        self.workers = {arm: ThreadPoolExecutor(1) for arm in ("left", "right")}
        self.told = []

    def interrupt(self, reason):
        self.told.append(reason)
        self.halt = self.halt or reason
        self.abort.set()

    def resume(self):
        self.halt = ""
        self.abort.clear()

    def move(self, arm, name="", *, wait=True):
        previous = self.jobs.get(arm)

        def run():
            if previous:
                previous.result()
            self.begun.set()
            while not self.hold.wait(0.002):
                if self.abort.is_set() or self.cancel.is_set():
                    raise CallFailed("Blocked", self.halt or "动作已取消")
            if self.abort.is_set() or self.trouble:
                raise CallFailed("Blocked", self.halt or self.trouble or "动作已取消")
            self.done.append(f"{arm} {name}")

        self.jobs[arm] = self.workers[arm].submit(run)
        return self.wait() if wait else "已下发"

    def wait(self):
        errors = []
        for arm in list(self.jobs):
            try:
                self.jobs.pop(arm).result()
            except CallFailed as exc:
                errors.append(exc.text)
        if errors:
            raise CallFailed("Blocked", "；".join(errors))

    join = wait


class Station(Task):
    """The generic tools as task methods, so that the plain kernel proxy will do."""

    spec = COCKTAIL
    skilled = True
    enabled_tools = frozenset({"state", "look", "wait", "task.grasp"})
    proxy = """
    def grasp(self, *args, wait=True):
        return robot._call("task.grasp", args, {"wait": wait})
    def wait(self):
        return robot._call("wait", (), {})
"""

    def __init__(self, instruction, robot):
        super().__init__(instruction, robot)
        self.queues = Queues(robot.cancel)
        self.between = []  # called one after the other when a turn is over
        self.closing = []  # answers of close
        self.after_setup = lambda: None

    def setup(self, kernel, robot):
        super().setup(kernel, robot)
        robot.api.register("task.grasp", self.queues.move, Effect.MOTION)
        robot.api.bind("wait", self.queues.wait)
        self.after_setup()

    def progress(self, robot, state, scene):
        return "做过 " + "，".join(self.queues.done)

    def assess(self, output, robot, turn):
        if self.between:
            self.between.pop(0)()
        return "", None

    def close(self, summary):
        return self.closing.pop(0) if self.closing else ""

    def evaluate(self):
        return Verdict.UNKNOWN, {"moves": len(self.queues.done)}


class Model:
    """Answers each request with code, a reply, or what a function returns. It streams like GLM."""

    lookahead = False

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def generate(self, history, cancel, *, tools, max_tokens=4096, on_prefix=None):
        self.requests.append("".join(p.get("text", "") for p in history[1]["content"]))
        self.system = history[0]["content"][0]["text"]
        answer = self.answers.pop(0) if self.answers else "pass"
        if callable(answer):
            answer = answer(cancel)
        if answer is None or cancel.is_set():
            return None
        if isinstance(answer, dict):
            return answer
        on_prefix(json.dumps({"code": answer}, ensure_ascii=False)[:-2])
        return tool_reply("python", {"code": answer})


def until(check, seconds=5):
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() > deadline:
            raise AssertionError("waited in vain")
        time.sleep(0.002)


def generating(cancel):
    """A request that goes on until it is cancelled."""
    until(cancel.is_set)


def finish(status="done", summary="做完了"):
    return tool_reply("finish", {"status": status, "summary": summary})


class SessionCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.device = FakeDevice()
        self.device.graph = SimpleNamespace()
        self.addCleanup(self.device.close)
        self.cancel = Event()
        self.inbox = Inbox()
        self.setup = lambda task: None
        self.logs = []

    def factory(self, instruction, robot):
        self.task = Station(instruction, robot)
        self.setup(self.task)
        return self.task

    def run_session(self, model, limit=None):
        engines = SimpleNamespace(require_policy=lambda: model, segment=Responses.segment, dense=None)
        self.model = model
        return run_session(
            self.device, "测试", self.cancel, engines, self.logs.append, Mock(), log_root=self.root,
            max_turns=limit or len(model.answers), task_factory=self.factory, inbox=self.inbox,
        )

    def start(self, model, limit=None):
        """Run in the background. Returns a function that waits for the result."""
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        self.addCleanup(self.cancel.set)
        self.task = None
        future = pool.submit(self.run_session, model, limit)
        until(lambda: future.done() or self.task and hasattr(self.task.queues, "on_slip"))
        return lambda: future.result(10)

    def record(self, turn):
        return json.loads(next(self.root.glob(f"*/round_{turn:03d}/execution.json")).read_text())

    def events(self, kind):
        return [e for e in read_events(next(self.root.glob("*/events.jsonl"))) if e["event"] == kind]


class InboxTests(unittest.TestCase):
    def test_each_remark_stops_the_turn_and_remains_available(self):
        inbox = Inbox()
        inbox.on_text = Mock()
        inbox.send("慢一点")
        inbox.send("左边的")
        self.assertEqual(inbox.on_text.call_count, 2)
        self.assertEqual(inbox.take(), ["慢一点", "左边的"])
        self.assertFalse(hasattr(inbox, "ask"))


class InterruptTests(SessionCase):
    def moving(self, task):
        task.queues.hold.clear()

    def test_a_remark_during_a_motion_stops_it_and_reaches_the_next_request(self):
        self.setup = self.moving
        code = "task.grasp('left', wait=False)\ntask.grasp('right', wait=False)\ntask.wait()\ntask.grasp('left')"
        result = self.start(Model(code, "print('重新想')"))
        until(lambda: self.task.queues.begun.is_set())
        until(lambda: self.events("decision"))  # all of the code has come
        self.inbox.send("换成右手")
        result()
        request = self.model.requests[1]
        self.assertIn("[Instruction · 第 2 轮]\n测试\n用户在第 1 轮补充：换成右手", request)
        self.assertIn("Blocked: 用户插话", request)
        self.assertRegex(request, r"未执行（取消）：[^\n]*L4\b")
        self.assertNotIn("L4 task.grasp 成功", request)
        self.assertEqual(self.task.queues.done, [])
        self.assertEqual(len(self.task.queues.told), 1)
        self.assertFalse(self.task.queues.halt)  # the next turn may move again

    def test_a_handler_in_the_code_cannot_go_on_after_an_interruption(self):
        self.setup = self.moving
        code = "for _ in range(3):\n    try:\n        task.grasp('left')\n    except Blocked:\n        pass"
        result = self.start(Model(code, "pass"))
        until(lambda: self.task.queues.begun.is_set())
        self.task.queues.on_slip("left 没夹牢")
        result()
        self.assertEqual([a["status"] for a in self.record(1)["actions"]], ["INTERRUPTED"])
        self.assertIn("Blocked: left 没夹牢", self.model.requests[1])

    def test_a_remark_while_the_model_writes_keeps_the_last_observation(self):
        result = self.start(Model("print('杯子在右边')", generating, "pass"))
        until(lambda: len(self.model.requests) == 2)
        self.inbox.send("快一点")
        result()
        request = self.model.requests[2]
        self.assertIn("杯子在右边", request)
        self.assertIn("### 第 1 轮", request)
        self.assertIn("用户在第 2 轮补充：快一点", request)
        self.assertIn("用户插话", request)
        self.assertEqual(self.record(2)["error"], "Blocked: 用户插话，本轮已停下")

    def test_interruptions_are_not_failures(self):
        self.setup = self.moving

        def poke():
            for turn in range(1, 6):
                until(lambda turn=turn: len(self.model.requests) == turn and self.task.queues.begun.is_set())
                self.task.queues.begun.clear()
                self.task.queues.on_slip(f"第 {turn} 次")
            until(lambda: len(self.model.requests) == 6)

        result = self.start(Model(*["task.grasp('left')"] * 5, "pass"))
        poke()
        self.assertEqual(result().stop_reason, "limit")

    def test_between_two_turns_nothing_is_lost_and_nothing_is_stopped(self):
        def setup(task):
            task.between = [lambda: task.queues.on_slip("left 没夹牢"), lambda: self.inbox.send("放低一点")]

        self.setup = setup
        self.run_session(Model("print('一')", "print('二')", "print('三')"))
        self.assertIn("print('一')", self.model.requests[1])
        self.assertNotIn("[Execution Events]", self.model.requests[1])
        self.assertIn("### 执行提示\nleft 没夹牢", self.model.requests[1].split("[Observations]")[1])
        self.assertNotIn("left 没夹牢", self.model.requests[2])
        self.assertIn("用户在第 2 轮补充：放低一点", self.model.requests[2])
        self.assertNotIn("用户插话", self.model.requests[2])
        self.assertEqual(self.task.queues.told, [])
        self.assertNotIn("error", self.record(3))

    def test_a_remark_before_the_first_turn_belongs_to_the_instruction(self):
        self.setup = lambda task: setattr(task, "after_setup", lambda: self.inbox.send("用左手"))
        self.run_session(Model("pass"))
        self.assertIn("用户在第 1 轮补充：用左手", self.model.requests[0])

    def test_interrupting_while_the_last_statement_returns(self):
        """The interruption belongs to this turn or to the next one, whichever moment it hits."""
        for delay in (0, 0.001, 0.003, 0.006, 0.01, 0.02, 0.04):
            with self.subTest(delay=delay):
                sent = Event()
                self.setup = self.moving
                model = Model("task.grasp('left')\nx = 1", lambda _, sent=sent: until(sent.is_set) or "pass", "pass")
                result = self.start(model)
                until(self.task.queues.begun.is_set)
                self.task.queues.hold.set()
                time.sleep(delay)
                self.task.queues.on_slip("没夹牢")
                sent.set()
                self.assertEqual(result().stop_reason, "limit")
                self.assertIn("没夹牢", "".join(model.requests[1:]))

    def test_many_threads_interrupt_at_any_moment(self):
        """No deadlock, and every reason reaches a later request."""
        sent, over = [], Event()
        code = "task.grasp('left', wait=False)\ntask.wait()\nprint(1)"

        def poke(name):
            for i in range(12):
                time.sleep(0.002 + 0.007 * ((i * 7 + len(name)) % 5))
                sent.append(f"{name}{i}号")
                if len(name) % 2:
                    self.inbox.send(sent[-1])
                else:
                    self.task.queues.on_slip(sent[-1])

        model = Model(*[lambda _: finish() if over.is_set() else code] * 3000)
        model.lookahead = True
        result = self.start(model)
        threads = [threading.Thread(target=poke, args=(name,)) for name in ("甲", "乙乙", "丙丙丙", "丁丁丁丁")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        heard = len(model.requests)
        until(lambda: len(model.requests) > heard + 3)
        over.set()
        self.assertEqual(result().stop_reason, "task")
        self.assertEqual([text for text in sent if text not in "".join(model.requests)], [])


class DirectModel(Model):
    def answer(self, *args, **kwargs):
        raise AssertionError("the instruction and remarks go directly to the main model")


class DirectTests(SessionCase):
    def test_unconsumed_last_remark_survives_the_turn_limit(self):
        from x1_rua.conversation import Conversation

        def setup(task):
            task.between = [lambda: self.inbox.send("改用空杯")]

        self.setup = setup
        self.run_session(DirectModel("pass"))
        entry, = Conversation.list_sessions(self.root)
        chat = Conversation(self.root, entry["id"])
        self.addCleanup(chat.close)
        self.assertEqual(chat.next_turn, 2)
        self.assertIn("改用空杯", chat.context())

    def test_the_first_request_needs_no_text_only_model(self):
        self.run_session(DirectModel(finish()))
        self.assertIn("测试", self.model.requests[0])
        self.assertEqual(self.task.prompts.active_skills, ())
        self.assertEqual(self.events("read"), [])

    def test_remarks_go_to_the_main_model_without_a_second_parser(self):
        def setup(task):
            task.between = [lambda text=text: self.inbox.send(text) for text in ("还有绿瓶子", "先摇一摇", "好")]

        self.setup = setup
        self.run_session(DirectModel("pass", "pass", "pass", "pass"))
        self.assertEqual(self.task.prompts.active_skills, ())
        self.assertIn("用户在第 1 轮补充：还有绿瓶子", self.model.requests[1])
        self.assertIn("用户在第 3 轮补充：好", self.model.requests[3])
        self.assertEqual(self.events("read"), [])


class DoneTests(SessionCase):
    def test_a_task_without_fixed_targets_sees_the_scene_and_segments_nothing(self):
        camera = self.device.cameras = Synthetic()
        camera.decision_frame = lambda state, lenses: ({c: camera.frame(c) for c in lenses}, state())
        with patch.object(Responses, "segment", side_effect=AssertionError("nothing to look for")):
            self.assertEqual(self.run_session(Model(finish())).stop_reason, "task")
        self.assertEqual(self.task.targets, ())
        self.assertIn("[Observations]", self.model.requests[0])
        self.assertIn("参考系：lift_link", self.model.requests[0])

    def test_done_ends_the_task_with_its_evidence(self):
        result = self.run_session(Model("task.grasp('left')", finish(summary="已放回")))
        self.assertEqual((result.stop_reason, result.summary, result.turns), ("task", "已放回", 2))
        self.assertEqual(result.evidence, {"moves": 1})

    def test_repeating_finish_cannot_bypass_rest_check(self):
        self.setup = lambda task: task.closing.extend(["未确认关节停稳"] * 2)
        result = self.run_session(Model(finish(), finish(), finish()))
        self.assertEqual((result.stop_reason, result.turns), ("task", 3))
        self.assertIn("未确认关节停稳", self.model.requests[1])
        self.assertIn("未确认关节停稳", self.model.requests[2])

    def test_after_a_motion_it_is_checked_anew(self):
        self.setup = lambda task: task.closing.extend(["未确认关节停稳"] * 2)
        result = self.run_session(Model(finish(), "task.grasp('left')", finish(), finish()))
        self.assertEqual((result.stop_reason, result.turns), ("task", 4))

    def test_the_other_endings_stay_unfinished(self):
        result = self.run_session(Model(finish("stuck", "够不到")))
        self.assertEqual((result.stop_reason, result.summary), ("stuck", "任务未完成 · 够不到"))

    def test_a_remark_that_crosses_the_end_is_heard(self):
        def setup(task):
            close = task.close
            task.close = lambda summary: self.inbox.send("再来一杯") or close(summary)

        self.setup = setup
        result = self.run_session(Model(finish(), "pass"))
        self.assertEqual(result.stop_reason, "limit")
        self.assertIn("再来一杯", self.model.requests[1])
