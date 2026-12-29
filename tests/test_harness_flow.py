"""One instruction from the first decision to its end. Only GLM, the camera and the arms are made up.

Real are the session, its turns, the Python kernel with the station's tools, the identifier, the search for
objects, the queues of both arms with their memory and interruptions, and the watch on the grippers.
"""

import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree

from tests.test_inbox import finish, until
from tests.test_rua import FakeDevice, tool_reply
from tests.test_scene import Synthetic
from x1_rua import skills
from x1_rua.agent.inbox import Inbox
from x1_rua.config import ARMS
from x1_rua.l0.camera import Frame
from x1_rua.l0.device import Paused
from x1_rua.l0.geometry import World
from x1_rua.l1.scene import Scene
from x1_rua.l1.tracking import SceneFrame
from x1_rua.runtime import run_session
from x1_rua.station.motion import Motion
from x1_rua.station.pour import Pour
from x1_rua.station.scene import StationScene
from x1_rua.station.shake import Replay, StationShake
from x1_rua.station.slip import SlipWatch
from x1_rua.station.task import StationTask
from x1_rua.words import same_name

# The model receives the descent results before requesting release.
TAKE = """shaker = robot.find("雪克壶", prompt="metal cylinder", wait=False)
cup = robot.find("带冰杯", prompt="transparent plastic cup", wait=False)
robot.grasp(shaker, "left", wait=False)
robot.grasp(cup, "right", wait=False)
robot.goto("left", by=[0, 0, 0.08])
robot.goto("right", by=[0, 0, 0.08])
"""
POUR = """robot.pour("left", into=cup)
"""
BACK = """for arm, item in (("left", shaker), ("right", cup)):
    robot.goto(arm, item.first_pickup_center + [0, 0, 0.05], point="center", wait=False)
for arm in ("left", "right"):
    robot.goto(arm, contact=True)
"""
RELEASE = """robot.gripper("left", "open", wait=False)
robot.gripper("right", "open", wait=False)
robot.goto("left", initial=True)
robot.goto("right", initial=True)
"""
PLACES = {"雪克壶": (0.75, 0.25, 0.2), "带冰杯": (0.75, -0.15, 0.15)}
COLUMNS = {"metal cylinder": 20, "transparent plastic cup": 40}  # where SAM3 outlines them
SIZE = (0.07, 0.07, 0.15)
STEP_S = 0.15  # one motion of a hand
POUR_S = 0.4


def segment(rgb, text=None, points=None, labels=None, box=None):
    mask = np.zeros(rgb.shape[:2], bool)
    mask[20:40, COLUMNS[text] : COLUMNS[text] + 8] = True
    return [(mask, 0.9)]


class Table(StationScene):
    """Both vessels, seen whenever somebody looks and carried along by the hands."""

    def workers(self):
        return ()

    def fresh(self):
        now = time.monotonic()
        head = Frame(np.zeros((48, 64, 3), np.uint8), now, depth_source="lingbot")
        items = {}
        for key, tracker in self.trackers.items():
            arm = next((arm for arm, held in self.held.items() if held[0] == key), None)
            items[key] = {"label": tracker.label, "visible": arm is None, "attached": arm, "shape": "cylinder",
                          "center": PLACES[same_name(tracker.label)], "size": SIZE, "depth_source": "lingbot"}
        world = World(None, (), cKDTree(np.empty((0, 3))), self.held.copy())
        empty = np.empty((0, 3))
        self.frame = SceneFrame(1, now, now, self.robot.device.state(), empty, empty, items, world, raw=head)
        self.camera_frames = {"head": head}
        self.measured_masks = {k: t.mask for k, t in self.trackers.items()}
        return self.frame

    def _await_sight(self, key):
        return self.fresh().items[key]


def hold(scene, op, key, arm):
    """What a closing hand binds to it, without a measured contact."""
    if op == "detach":
        del scene.held[arm]
        return
    body = np.eye(4)
    body[:3, 3] = scene.frame.items[key]["center"]
    flange = scene.robot.plan.kin.fk_and_jacobian(arm, scene.robot.state()[arm].joints, tcp_offset=None)[0]
    scene.held[arm] = key, np.linalg.inv(flange) @ body, SIZE


class Arms(Motion):
    """The real queues. The motions themselves take a little time and always work out."""

    def __init__(self, robot):
        self.robot, self.env = robot, robot.device
        robot.generation += 1
        self.scene = robot.live_scene = Table(robot, robot.generation)
        self.workers = {arm: ThreadPoolExecutor(1) for arm in ARMS}
        self.aside = ThreadPoolExecutor(1)
        self.jobs, self.tickets, self.outcomes, self.serial = {}, {}, {}, 0
        self.abort, self.halt, self.halting, self.guarded = Event(), "", Lock(), False
        self.done, self.doing = [], []
        self.coordinator = SimpleNamespace(close=lambda: None)
        self.on_slip = self.interrupt
        self.watch = SlipWatch(self.env, self.scene, self._slipped)
        self.began, self.ended, self.asked = [], [], []
        self.placed = {}
        self.slow = Event()  # the motions last until they are stopped

    def _move(self, name, seconds=STEP_S):
        self.began.append((name, time.monotonic()))
        until_then = time.monotonic() + seconds
        while self.slow.is_set() or time.monotonic() < until_then:
            if self.abort.wait(0.005) or self.robot.cancel.is_set():
                raise Paused()
        self.ended.append((name, time.monotonic()))

    def _grasp(self, commands):
        (arm, cmd), = commands.items()
        self._ask_spout(cmd.key, arm)
        self._move(f"{arm} grasp")
        self.scene.rpc(self.scene.generation, "attach", cmd.key, arm=arm)
        return {arm: {"status": "completed", "reason": "", "attached": cmd.key, "holding": True}}

    def _execute(self, commands, trial, **options):
        (arm, cmd), = commands.items()
        self.asked.append((arm, cmd))
        self._move(f"{arm} goto")
        if cmd.by is not None:  # the hand stays where it is, so the body moves in it
            key, local, size = self.scene.held[arm]
            q = self.robot.state()[arm].joints
            flange = self.robot.plan.kin.fk_and_jacobian(arm, q, tcp_offset=None)[0]
            body = flange @ local
            body[:3, 3] += cmd.by
            self.scene.held[arm] = key, np.linalg.inv(flange) @ body, size
        return {arm: {"status": "completed", "reason": "", "reached": True}}

    def _contact(self, arm, target, wait, dry_run):
        def run():
            self._move(f"{arm} place")
            self.placed[arm] = target
            return {arm: {"status": "completed", "reason": "", "attached": self.scene.held[arm][0],
                          "stop_reason": "J2 负载减轻", "lowered_mm": 12.6, "j2_drop": 3.08, "followed_mm": 4.3}}

        return self.submit(arm, "goto", run, wait, lambda: f"下放 {self.label(self.scene.held[arm][0])}")

    def _grips(self, commands):
        (arm, (goal, _)), = commands.items()
        self._move(f"{arm} open")
        self.scene.rpc(self.scene.generation, "detach", self.scene.held[arm][0], arm=arm)
        return {arm: SimpleNamespace(opening=goal, attached=None, holding=False)}


def pour(self, job, seconds, level):
    """Flows for its time whatever happens, then rights itself and says why it could not go on."""
    q = self.queues
    with q.uninterrupted():
        q._move(f"{job.arm} pour", POUR_S)
    q.check()
    return {job.arm: {"status": "completed", "reason": "", "message": "倾倒动作已完成", "seconds": seconds}}


def skill(*names):
    return tool_reply("skill", {"names": list(names)})


class Model:
    """Streams code a few characters at a time and answers the short questions."""

    lookahead = True

    def __init__(self, *blocks):
        self.blocks = list(blocks)
        self.requests, self.began, self.ended, self.questions = [], [], [], []

    def answer(self, history, cancel, *, timeout):
        text = next(p["text"] for p in history[1]["content"] if p.get("text", "").startswith("要找的物体"))
        self.questions.append(("identify", text, time.monotonic()))
        time.sleep(0.05)
        return "雪克壶 = 1\n带冰杯 = 2" if "雪克壶、带冰杯" in text else text.split("：")[1].split("\n")[0] + " = 1"

    def generate(self, history, cancel, *, tools, max_tokens=4096, on_prefix=None):
        self.began.append(time.monotonic())
        self.requests.append(SimpleNamespace(
            system=history[0]["content"][0]["text"], text="".join(p.get("text", "") for p in history[1]["content"]),
            pictures=sum(p["type"] == "image_url" for p in history[1]["content"]),
        ))
        block = self.blocks.pop(0)
        if isinstance(block, dict):
            self.ended.append(time.monotonic())
            return block
        raw = json.dumps({"monitor": None, "views": ["head"], "code": block}, ensure_ascii=False)
        for end in range(12, len(raw), 12):
            if cancel.wait(0.004):
                return None
            on_prefix(raw[:end])
        self.ended.append(time.monotonic())
        return tool_reply("python", {"monitor": None, "views": ["head"], "code": block})


class Device(FakeDevice):
    def __init__(self):
        super().__init__()
        self.graph = SimpleNamespace(bind=lambda robot: None)
        self.effort = dict.fromkeys(ARMS, -0.4)
        self.cameras = Synthetic()
        self.cameras.decision_frame = lambda state, lenses: ({c: self.cameras.frame(c) for c in lenses}, state())

    def gripper_frames(self, arm):
        return [SimpleNamespace(received=time.monotonic(), effort=self.effort[arm])]


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("x1_rua.station.task.Motion", Arms))
        self.spout = self.enterContext(patch.object(Table, "spout_for", return_value=(-100, "strainer")))
        self.enterContext(patch.object(Pour, "_run", pour))
        self.enterContext(patch.object(Scene, "attachment", hold))
        self.device, self.cancel, self.inbox = Device(), Event(), Inbox()
        self.addCleanup(self.device.close)
        self.logs = []

    def factory(self, instruction, robot):
        self.task = StationTask(instruction, robot)
        return self.task

    def start(self, *blocks, limit=None, instruction="雪克壶的酒倒入带冰杯中"):
        """Run in the background. Returns a function that waits for the result."""
        self.model = Model(*blocks)
        self.task = None
        engines = SimpleNamespace(require_policy=lambda: self.model, require_monitor=lambda: self.observer, segment=segment, dense=None)
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        self.addCleanup(self.cancel.set)
        future = pool.submit(
            run_session, self.device, instruction, self.cancel, engines, self.logs.append, Mock(),
            log_root=self.root, max_turns=limit or len(blocks), task_factory=self.factory, inbox=self.inbox,
            state_file=self.root / "state.json",
        )
        until(lambda: future.done() or self.task and hasattr(self.task, "queues"))
        self.arms = getattr(self.task, "queues", None)
        return lambda: future.result(20)

    def record(self, turn):
        return json.loads(next(self.root.glob(f"*/round_{turn:03d}/execution.json")).read_text())

    def moving(self, name):
        until(lambda: any(name == other for other, _ in self.arms.began))

    def at(self, name):
        return next(when for other, when in self.arms.ended if other == name)

    def test_cross_turn_motion_keeps_the_other_arm_free(self):
        release = Event()
        move = Arms._move

        def gated(arms, name):
            if name == "left goto" and not release.wait(5):
                raise AssertionError("the right arm did not run independently")
            move(arms, name)

        with patch.object(Arms, "_move", gated):
            done = self.start(
                "a = robot.goto('left', initial=True, wait=False)",
                "b = robot.goto('left', initial=True, wait=False)\nrobot.goto('right', initial=True)",
                "print(a.status, b.status)\nrobot.goto('right', initial=True)",
                finish(),
            )
            try:
                until(lambda: len(self.model.requests) == 4)
                self.assertEqual([name for name, _ in self.arms.ended], ["right goto"] * 2)
                self.assertNotIn("[Execution Events]", self.model.requests[1].text)
                observed = self.model.requests[1].text.split("[Observations]")[1]
                self.assertLess(observed.index("### 还在做或排队"), observed.index("### 现场图像"))
                self.assertIn("运动票据 #1", self.model.requests[1].text)
                self.assertIn("运动票据 #2", self.model.requests[2].text)
                self.assertEqual(self.record(2)["actions"][0]["status"], "SUBMITTED")
                self.assertIn("running running", self.record(3)["output"])
            finally:
                release.set()
            self.assertEqual(done().stop_reason, "task")
        self.assertEqual([name for name, _ in self.arms.ended], ["right goto"] * 2 + ["left goto"] * 2)
        turns = next(self.root.glob("conversations/*/turns.jsonl")).read_text().splitlines()
        self.assertEqual(len(turns), 4)
        for turn in (1, 2):
            record = self.record(turn)
            call = record["actions"][0]
            self.assertEqual((call["ticket"], call["status"]), (turn, "COMPLETED"))
            data = json.loads(turns[turn - 1])["data"]
            self.assertEqual(data["actions"][0], call)
            self.assertEqual(data["readings"], record["readings"])

    def test_between_turn_remark_stops_outstanding_motion(self):
        def remark(task, output, robot, turn):
            if turn == 1:
                self.moving("left goto")
                self.inbox.send("改用另一只手")
            return "", None

        with patch.object(StationTask, "assess", remark):
            done = self.start("robot.goto('left', initial=True, wait=False)",
                              "robot.goto('right', initial=True)", finish())
            self.assertEqual(done().stop_reason, "task")
        self.assertIn("改用另一只手", self.model.requests[1].text)
        self.assertIn("用户插话", self.record(1)["actions"][0]["reason"])
        self.assertEqual(self.record(1)["actions"][0]["status"], "INTERRUPTED")
        self.assertEqual([name for name, _ in self.arms.ended], ["right goto"])

    def test_async_failure_skips_only_its_tail_and_allows_replanning(self):
        move = Arms._move
        failed = Event()

        def fail_once(arms, name):
            if name == "left goto" and not failed.is_set():
                failed.set()
                raise ValueError("目标不可达")
            move(arms, name)

        with patch.object(Arms, "_move", fail_once):
            result = self.start(
                "a = robot.goto('left', initial=True, wait=False)\n"
                "robot.goto('left', initial=True, wait=False)\nrobot.goto('right', initial=True)",
                "print(a.status)\nrobot.goto('left', initial=True)",
                finish(),
            )()
        self.assertEqual(result.stop_reason, "task")
        self.assertEqual([a["status"] for a in self.record(1)["actions"]], ["FAILED", "SKIPPED", "COMPLETED"])
        self.assertIn("目标不可达", self.model.requests[1].text)
        self.assertIn("failed", self.record(2)["output"])
        self.assertEqual([name for name, _ in self.arms.ended], ["right goto", "left goto"])

    def test_sync_motion_collects_prior_turn_and_keeps_ticket_readable(self):
        self.start("a = robot.goto('left', initial=True, wait=False)",
                   "r = robot.goto('left', initial=True)\nprint(r.reached, a.status)", finish())()
        self.assertIn("True completed", self.record(2)["output"])
        self.assertEqual(self.record(1)["actions"][0]["status"], "COMPLETED")
        self.assertIn("goto(left) 成功", self.model.requests[2].text)

    def test_replay_can_overlap_a_later_grasp_and_lift(self):
        self.device.station_phase = Mock()
        self.device.station_recording = lambda recording: recording

        def replay(playback):
            until(lambda: any(name == "right goto" for name, _ in playback.queues.ended))

        with patch.object(StationShake, "__call__", replay):
            result = self.start(
                skill("shake"),
                "s = robot.find('雪克壶', prompt='metal cylinder')\n"
                "c = robot.find('带冰杯', prompt='transparent plastic cup')\n"
                "robot.grasp(s, 'left')\nrobot.goto('left', by=[0,0,.08])",
                "a = robot.shake('left', '摇酒', wait=False)",
                "if robot.grasp(c, 'right').attached: robot.goto('right', by=[0,0,.08])",
                "robot.goto('left', initial=True)\nprint(a.status)", finish(),
            )()
        self.assertEqual(result.stop_reason, "task")
        self.assertIn("播放 摇酒 · 运动票据 #1", self.model.requests[3].text)
        self.assertIn("completed", self.record(5)["output"])
        self.assertEqual(self.record(3)["actions"][0]["status"], "COMPLETED")

    def test_proxy_help_and_raw_rpc_are_both_gated(self):
        self.start("help(robot)", "robot.pour('left', '带冰杯')", "robot._call('shake', ('left', '摇酒'), {})",
                   skill("shake"), "help(robot)", "robot._call('pour', ('left', 'O2'), {})",
                   skill("shake", "pour", "shake"), "help(robot)")()
        self.assertNotRegex(self.record(1)["output"], r"\.(pour|shake)\(")
        self.assertIn("尚未开放", self.record(2)["error"])
        for turn in (3, 6):
            self.assertIn("NotExecuted", self.record(turn)["error"])
            self.assertFalse(self.record(turn)["actions"])
        self.assertIn(".shake(", self.record(5)["output"])
        self.assertNotIn(".pour(", self.record(5)["output"])
        for method in ("shake", "pour"):
            self.assertIn(f".{method}(", self.record(8)["output"])
            self.assertEqual(self.model.requests[-1].system.count(f"robot.{method}("), 1)
        self.assertEqual(json.loads((self.root / "state.json").read_text())["activeSkills"], ["shake", "pour"])
        self.assertEqual(self.arms.began, [])

    def test_unknown_skill_does_not_partially_grant_access(self):
        self.start(skill("pour", "missing"), "help(robot)")()
        self.assertIn("目录中没有 missing", self.model.requests[1].text)
        self.assertNotIn("robot.pour(", self.model.requests[1].system)
        self.assertNotIn(".pour(", self.record(2)["output"])

    def test_a_new_task_starts_locked_on_the_same_device(self):
        self.start(skill("pour"), "help(robot)")()
        self.assertIn(".pour(", self.record(2)["output"])
        self.root = self.root / "next"
        self.start("help(robot)", "robot._call('pour', ('left', 'O2'), {})")()
        self.assertNotIn(".pour(", self.record(1)["output"])
        self.assertIn("NotExecuted", self.record(2)["error"])
        self.assertEqual(self.task.prompts.active_skills, ())

    def test_basic_grasp_and_return_do_not_require_a_skill(self):
        back = """robot.goto("left", target=shaker.last_pickup_center, point="center", contact=True)
robot.goto("right", target=cup.first_pickup_center, point="center", contact=True)"""
        result = self.start(TAKE, back, RELEASE, finish(), instruction="把雪克壶和带冰杯拿起来再放回")()
        self.assertEqual(result.stop_reason, "task")
        self.assertIn("J2 负载减轻，未松爪", self.model.requests[2].text)
        for arm, name in (("left", "雪克壶"), ("right", "带冰杯")):
            np.testing.assert_allclose(self.arms.placed[arm], PLACES[name])
        self.assertFalse(self.arms.scene.held)
        self.assertTrue(all("# 已读 Skill" not in request.system for request in self.model.requests))

    def test_image_only_and_remarks_need_no_reader(self):
        result = self.start(finish(), instruction="雪克壶在托盘的哪一侧？不要动")()
        self.assertEqual(result.turns, 1)
        self.assertEqual(self.model.questions, [])
        self.assertEqual(self.arms.began, [])

    def test_observations_after_async_find_use_one_identification_and_no_motions(self):
        code = """shaker = robot.find("雪克壶", prompt="metal cylinder", wait=False)
cup = robot.find("带冰杯", prompt="transparent plastic cup", wait=False)
for obj in (shaker, robot.find("带冰杯")):
    print(obj.label, obj.center)"""
        result = self.start(code, finish(), instruction="先定位雪克壶和带冰杯，再列出当前跟踪物体的名称和位置。不要动")()
        self.assertEqual(result.turns, 2)
        self.assertEqual(len(self.model.questions), 1)
        self.assertIn("雪克壶、带冰杯", self.model.questions[0][1])
        record = self.record(1)
        self.assertEqual([c["name"] for c in record["calls"][:3]], ["find", "find", "find"])
        self.assertIn("雪克壶", record["output"])
        self.assertIn("带冰杯", record["output"])
        observations = self.model.requests[1].text.split("[Observations]")[-1]
        self.assertIn("### 执行器实测", observations)
        tracked = observations.split("### 跟踪对象")[1].split("###")[0]
        self.assertIn("雪克壶", tracked)
        self.assertIn("带冰杯", tracked)
        self.assertNotIn("tracked_object", observations)
        self.assertEqual(self.arms.began, [])

    def test_result_access_and_turn_boundary_both_join_searches(self):
        self.start('a=robot.find("雪克壶", prompt="metal cylinder", wait=False)\nprint(a.found)\nb=robot.find("带冰杯", prompt="transparent plastic cup", wait=False)',
                   'print(a.label, b.label, b.found)')()
        self.assertIn("True", self.record(1)["output"])
        self.assertIn("雪克壶 带冰杯 True", self.record(2)["output"])
        self.assertIn("带冰杯", self.model.requests[1].text)
        self.assertEqual(len(self.model.questions), 2)

    def test_sync_motion_and_lazy_find_result(self):
        code = """shaker = robot.find("雪克壶", prompt="metal cylinder", wait=False)
r = robot.goto("right", initial=True)
print(r.reached, shaker.found, shaker.label)"""
        self.start(code, finish())()
        self.assertIn("True True 雪克壶", self.record(1)["output"])
        self.assertEqual([name for name, _ in self.arms.began], ["right goto"])

    def test_empty_segmentation_reports_the_word_without_an_extra_glm_request(self):
        code = """obj = robot.find("蓝色碗", prompt="blue bowl", wait=False)
print(obj.found, obj.reason)"""
        with patch("tests.test_harness_flow.segment", return_value=[]) as sam:
            self.start(code, finish(), instruction="定位蓝色碗")()
        self.assertEqual(sam.call_count, 1)
        self.assertEqual(sam.call_args.args[1], "blue bowl")
        self.assertIn("False 未分割出目标（blue bowl）", self.record(1)["output"])
        self.assertEqual(self.model.questions, [])

    def test_a_remark_cancels_the_candidate_question(self):
        started = Event()

        def identify(model, history, cancel, *, timeout):
            started.set()
            self.assertTrue(cancel.wait(3))

        with patch.object(Model, "answer", identify):
            done = self.start('a=robot.find("雪克壶", prompt="metal cylinder", wait=False)\na.found', finish())
            self.assertTrue(started.wait(3))
            self.inbox.send("不用找了")
            self.assertEqual(done().stop_reason, "task")
        self.assertIn("不用找了", self.model.requests[-1].text)
        self.assertEqual(self.arms.scene.trackers, {})
        self.assertEqual(self.arms.began, [])

    def test_following_references_requires_explicit_reads_and_keeps_the_last_feedback(self):
        books = self.root / "skills"
        for key, body in (("a", "需要时参考 b"), ("b", "需要时参考 c"), ("c", "独立操作正文")):
            folder = books / key
            folder.mkdir(parents=True)
            (folder / "SKILL.md").write_text(f"---\nname: {key}\ndescription: 用途\n---\n{body}")
        with patch.object(skills, "DIRECTORY", books):
            self.start("print('目标已确认')", skill("a"), skill("b"), skill("c", "a"), "pass")()
        requests = self.model.requests
        self.assertIn("需要时参考 b", requests[2].system)
        self.assertNotIn("需要时参考 c", requests[2].system)
        self.assertIn("需要时参考 c", requests[3].system)
        self.assertNotIn("独立操作正文", requests[3].system)
        self.assertIn("独立操作正文", requests[4].system)
        self.assertEqual(requests[4].system.count("需要时参考 b"), 1)
        self.assertIn("1: print('目标已确认')", requests[4].text)
        self.assertIn("目标已确认", requests[4].text)

    def test_read_drafted_while_moving_opens_only_on_adoption(self):
        result = self.start(TAKE, skill("pour"), POUR, BACK, RELEASE, finish())()
        self.assertEqual(result.stop_reason, "task")
        self.assertEqual(self.record(2)["source"], "round_001/lookahead")
        self.assertNotIn("robot.pour(", self.model.requests[1].system)
        self.assertIn("robot.pour(", self.model.requests[2].system)
        self.assertIn('1: shaker = robot.find("雪克壶"', self.model.requests[2].text)
        self.assertNotIn("[In flight]", self.model.requests[2].text)

    def shake_and_return(self, *, pour_after):
        def shake(tool, arm, name, *, wait=True):
            self.assertEqual((arm, name), ("left", "摇酒"))
            self.assertEqual(set(tool.queues.scene.held), {"left"})
            tool.queues._move("left shake")
            return {"status": "completed"}

        take = """shaker = robot.find("雪克壶", prompt="metal cylinder")
robot.grasp(shaker, "left")
robot.goto("left", by=[0, 0, 0.08])"""
        receive = """cup = robot.find("带冰杯", prompt="transparent plastic cup")
robot.grasp(cup, "right")
robot.goto("right", by=[0, 0, 0.08])
"""
        if pour_after:
            read, rest = skill("shake", "pour"), [receive + POUR, BACK, RELEASE]
        else:
            read, rest = skill("shake"), ['robot.goto("left", contact=True)', 'robot.gripper("left", "open")\nrobot.goto("left", initial=True)']
        with patch.object(Replay, "__call__", shake):
            return self.start(read, take, 'robot.shake("left", "摇酒")', *rest, finish(),
                              instruction="把雪克壶里的酒摇匀" + ("，再倒进带冰杯" if pour_after else ""))()

    def test_shake_alone_and_return_does_not_open_pour(self):
        result = self.shake_and_return(pour_after=False)
        self.assertEqual(result.stop_reason, "task")
        self.assertEqual([name for name, _ in self.arms.began],
                         ["left grasp", "left goto", "left shake", "left place", "left open", "left goto"])
        self.assertIn("J2 负载减轻，未松爪", self.model.requests[4].text)
        self.assertNotIn("robot.pour(", self.model.requests[-1].system)

    def test_batch_shake_then_pour_keeps_the_same_grasp(self):
        result = self.shake_and_return(pour_after=True)
        self.assertEqual((result.stop_reason, result.turns), ("task", 7), self.logs)
        self.assertEqual(self.record(1)["calls"], [])
        self.assertEqual([name for name, _ in self.arms.began if name.startswith("left")],
                         ["left grasp", "left goto", "left shake", "left pour", "left goto", "left place", "left open", "left goto"])
        log = next(self.root.glob("*/task.log")).read_text()
        self.assertEqual(log.count("抓前壶嘴 · 雪克壶 · 视觉估计 -100°"), 1)
        self.assertLess(log.index("抓前壶嘴"), log.index("robot.grasp"))
        self.assertFalse(self.arms.scene.held)

    def test_a_find_does_not_measure_or_authorize_a_directional_grasp(self):
        self.spout.return_value = None
        self.start("""obj = robot.find("雪克壶", prompt="metal cylinder")
robot.grasp(obj, "left")
robot.goto("left", by=[0, 0, 0.08])""", finish(), finish(), limit=2)()
        self.spout.assert_called_once()
        self.assertEqual(self.arms.began, [])
        self.assertIn("出液方向", self.record(1)["error"])
        self.assertIn("未下发", self.model.requests[-1].text)
        self.assertFalse(self.arms.scene.grasp_spouts)

    def test_right_hand_pours_an_unconfigured_bottle_without_measuring_a_spout(self):
        take = """bottle = robot.find("玻璃瓶", prompt="glass bottle", wait=False)
cup = robot.find("带冰杯", prompt="transparent plastic cup", wait=False)
robot.grasp(bottle)
robot.grasp(cup)"""
        lift = """for obj in (bottle, cup):
    robot.goto(obj.attached, by=[0, 0, .08])
robot.pour(bottle.attached, cup)"""
        place = """for obj in (bottle, cup):
    robot.goto(obj.attached, obj.last_pickup_center, point="center", contact=True)"""
        layout = {"玻璃瓶": (.75, -.25, .2), "带冰杯": (.75, .15, .15)}
        with patch.dict(PLACES, layout), patch.dict(COLUMNS, {"glass bottle": 20}), \
                patch.object(Model, "answer", return_value="玻璃瓶 = 1\n带冰杯 = 2") as identify, \
                patch.object(Pour, "_run", autospec=True, side_effect=pour) as run:
            self.start(skill("pour"), take, lift, place, RELEASE, finish(), instruction="把玻璃瓶里的水倒进带冰杯，再送回原位")()
        identify.assert_called_once()
        self.spout.assert_not_called()
        run.assert_called_once()
        job = run.call_args.args[1]
        self.assertEqual((job.arm, job.other, job.spout), ("right", "left", None))
        for arm, name in (("right", "玻璃瓶"), ("left", "带冰杯")):
            np.testing.assert_allclose(self.arms.placed[arm], layout[name])
        self.assertFalse(self.arms.scene.held)

    def test_the_pour_of_the_plan(self):
        result = self.start(skill("pour"), TAKE, POUR, BACK, RELEASE, finish(summary="已倒入并放回"))()
        model, arms = self.model, self.arms
        self.assertEqual((result.stop_reason, result.summary, result.turns), ("task", "已倒入并放回", 6), self.logs)

        # The policy itself requests both objects, with no preliminary text request.
        self.assertEqual([kind for kind, *_ in model.questions], ["identify"])
        self.assertIn("要找的物体：雪克壶、带冰杯", model.questions[0][1])
        self.assertGreater(model.questions[0][2], model.began[1])
        self.assertNotIn("robot.pour(", model.requests[0].system)
        self.assertIn("# 已读 Skill · pour", model.requests[1].system)
        self.assertNotIn("robot.shake(\"left\"", model.requests[0].system)

        # A statement runs as soon as it is written, and the next block is written while the arms move.
        self.assertEqual(len(model.requests), 6)
        self.assertLess(model.began[2], self.at("right goto"))
        self.assertIn("[In flight]", model.requests[2].text)
        self.assertIn("### 还在做或排队\nT2 · left 抓起 雪克壶", model.requests[2].text)
        self.assertEqual(self.record(3)["source"], "round_002/lookahead")

        # What comes after the pour waits for it and for a picture from after it.
        self.assertGreater(model.began[3], self.at("left pour"))
        self.assertNotIn("source", self.record(4))
        self.assertIn("pour(left)", model.requests[3].text)
        self.assertIn("倒入 带冰杯，倾至 85° 即以 1.5 倍速回收", model.requests[3].text)
        # hold() binds objects without changing the recorded gripper readings.
        for arm in ("left", "right"):
            self.assertIn(arm + " 绑定仍在，实测未确认持物", model.requests[3].text)
        self.assertGreater(model.requests[3].pictures, 0)
        taken = self.record(4)["view_stamps"]["head"]
        self.assertGreater(taken, self.at("left pour") - 0.001)

        # The model sees both descent outcomes and the new camera frame before deciding to open.
        self.assertNotIn("source", self.record(5))
        self.assertIn("J2 负载减轻，未松爪", model.requests[4].text)
        self.assertIn("J2 负载下降 3.08，最近 10 mm 指令手降 4.3 mm", model.requests[4].text)
        self.assertEqual(self.record(6)["source"], "round_005/lookahead")
        for arm, name in (("left", "雪克壶"), ("right", "带冰杯")):
            self.assertGreater(self.record(5)["view_stamps"]["head"], self.at(f"{arm} place") - 0.001)
            back = [cmd for side, cmd in arms.asked if side == arm][1]
            np.testing.assert_allclose(back.at, np.add(PLACES[name], (0, 0, 0.05)), atol=1e-6)
            self.assertEqual(back.point, "center")
            self.assertEqual([line.split(" · ")[1].split()[1] for line in arms.done if f" {arm} " in line],
                             ["抓起", "移动", *(["倒入"] if arm == "left" else []), "移到", "下放", "爪子开到", "回到起始位"])
        self.assertEqual(result.evidence["actions"], arms.done)

    def test_finish_with_full_hands_accepts_the_first_report(self):
        result = self.start(TAKE, tool_reply("finish", {"summary": "拿着就好"}))()
        self.assertEqual((result.stop_reason, result.summary, result.turns), ("task", "拿着就好", 2))
        self.assertEqual(set(self.arms.scene.held), {"left", "right"})
        self.assertEqual(self.arms.scene.pickup_items["left"]["spout"], (-100, ""))
        self.assertNotIn("spout", self.arms.scene.pickup_items["right"])
        self.assertEqual(self.record(2)["tool_calls"][0]["status"], "completed")

    def test_a_remark_in_the_middle_stops_the_arms_and_is_in_the_next_request(self):
        result = self.start(TAKE, skill("pour"), "robot.goto('left', initial=True)\nprint('重新想')", limit=2)
        self.arms.slow.set()
        self.moving("right grasp")
        until(lambda: len(self.model.requests) == 2)  # the next block is being written ahead already
        self.inbox.send("先别倒，放回去")
        self.arms.slow.clear()
        self.assertEqual(result().stop_reason, "limit")
        self.assertEqual([kind for kind, *_ in self.model.questions], ["identify"])
        request = self.model.requests[2]
        self.assertIn("用户在第 1 轮补充：先别倒，放回去", request.text)
        self.assertIn("Blocked: 用户插话，本轮已停下", request.text)
        self.assertIn("grasp(left)", request.text)
        self.assertIn("抓起 雪克壶", request.text)
        self.assertIn("grasp(left) 中断", request.text)
        self.assertNotIn("robot.pour(", request.system)
        self.assertEqual(self.task.prompts.active_skills, ())
        self.assertEqual([name for name, _ in self.arms.ended], ["left goto"])  # only what the new block asked for
        self.assertIn("重新想", self.record(2)["output"])

    def test_a_remark_while_it_pours_waits_until_the_vessel_is_upright(self):
        result = self.start(skill("pour"), TAKE, POUR, "pass")
        self.moving("left pour")
        self.inbox.send("停")
        result()
        start = next(when for name, when in self.arms.began if name == "left pour")
        self.assertGreaterEqual(self.at("left pour") - start, POUR_S)
        self.assertIn("pour(left)", self.model.requests[3].text)
        self.assertIn("倒入 带冰杯，倾至 85° 即以 1.5 倍速回收", self.model.requests[3].text)
        self.assertIn("用户插话", self.model.requests[3].text)
        self.assertIn("用户在第 3 轮补充：停", self.model.requests[3].text)
        self.assertIn("robot.pour(", self.model.requests[3].system)

    def test_async_worker_keeps_origin_during_wait_and_finds_have_own_tickets(self):
        from x1_rua.action import current
        refs = []
        original = Arms._move

        def record(obj, name):
            refs.append((name, current.get()["id"], obj.robot.call_id))
            return original(obj, name)

        with patch.object(Arms, "_move", record):
            self.start(TAKE, finish())()
        actions = {a["id"]: a for a in self.record(1)["actions"]}
        self.assertEqual(len(refs), 4)
        for name, source, actual in refs:
            self.assertEqual(source, actual)
            self.assertEqual(name.split(), [actions[source]["arm"], actions[source]["name"]])
        finds = [a for a in actions.values() if a["name"] == "find"]
        self.assertEqual({a["find_ticket"] for a in finds}, {1, 2})
        self.assertTrue(all(a["finding"]["found"] and not a.get("submitted") for a in finds))

    def test_a_lost_grip_ends_the_turn_with_its_reason(self):
        # Code that swallows the error cannot go on either.
        code = ("robot.find('雪克壶', prompt='metal cylinder')\nrobot.grasp('雪克壶', 'left')\ntry:\n    robot.goto('left', by=[0, 0, 0.08])\n"
                "except Exception:\n    pass\nprint('不该执行')")
        result = self.start(code, "print('重抓')")
        self.moving("left goto")
        self.arms.slow.set()
        self.device.effort["left"] = -0.05
        until(lambda: self.arms.halt)
        self.device.effort["left"] = -0.4
        self.arms.slow.clear()
        result()
        self.assertIn("Blocked: left 没夹牢雪克壶，夹爪阻力 0.05", self.record(1)["error"])
        self.assertNotIn("不该执行", self.record(1)["output"])
        self.assertIn("left 没夹牢雪克壶", self.model.requests[1].text)


if __name__ == "__main__":
    unittest.main()
