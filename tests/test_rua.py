"""Software tests only. No SDK connection, ROS session or GPU required."""

import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.benches.robocasa.host import CasaHost
from rua_harness.benches.robotwin.proxy import Robot as Proxy
from rua_harness.kernel.host import CallFailed

from tests.kernel_fixture import run
from x1_rua.config import ARMS, HZ
from x1_rua.l0.camera import Frame, register
from x1_rua.l0.device import X1, Paused, Recording
from x1_rua.l0.teleop.robot import JointFeedback
from x1_rua.l0.tf import resolve_tf_edges
from x1_rua.l1.robot import BASIS, Robot, rotation_of
from x1_rua.model import parse
from x1_rua.prompts import default_instruction
from x1_rua.tasks.cocktail import DONE, Cocktail

INSTRUCTION = default_instruction()


class FakeDevice(Recording):
    live = True

    def __init__(self):
        with patch("x1_rua.l0.camera.cv2.imread", return_value=np.zeros((480, 640, 3), np.uint8)):
            super().__init__()
        self.calls = []
        self.ended = False

    def joint_feedback(self, side):
        return JointFeedback(super().joint_feedback(side).joints, time.monotonic_ns())

    def execute(self, paths, grips=None, *, monitor=None):
        self.calls.append((paths, grips))
        for s, p in paths.items():
            j = ARMS.index(s) * 7
            self.initial[j : j + 6] = p[-1]
        for s, goal in (grips or {}).items():
            self.initial[ARMS.index(s) * 7 + 6] = goal or 0.36
        return max((len(p) for p in paths.values()), default=38)

    def end(self):
        self.ended = True


def tool_reply(name, args, call_id="call-1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
        }],
    }


class Responses:
    def __init__(self, *codes):
        self.codes = iter(codes)
        self.requests = []

    def generate(self, history, cancel, log, tools):
        self.requests.append(history)
        return tool_reply("python", {"code": next(self.codes)}, f"call-{len(self.requests)}")

    def observation(self, index):
        parts = self.requests[index][1]["content"]
        prefix = "\n\n[Latest observation]\n"
        start = next(i for i, part in enumerate(parts) if part.get("text", "").startswith(prefix))
        tail = parts[start + 1 :]
        return parts[start]["text"].removeprefix(prefix), tail[:next(
            (i for i, p in enumerate(tail) if p.get("type") == "text"), len(tail))]

    @staticmethod
    def segment(rgb, *args):
        pixels = np.zeros(rgb.shape[:2], bool)
        pixels[10:40, 20:60] = True
        return [(pixels, 0.8)]


class Tests(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.event = threading.Event()
        self.logs = []
        self.pics = []
        self.r = Robot(
            self.device,
            INSTRUCTION,
            self.event,
            Responses.segment,
            self.logs.append,
            lambda c, p: self.pics.append(p),
        )

    def run_task(self, engine):
        return run(
            self.device,
            INSTRUCTION,
            self.event,
            engine,
            self.logs.append,
            lambda c, p: self.pics.append(p),
            max_turns=8,
        )

    def test_tool_surface(self):
        names = {k for k in dir(Proxy) if not k.startswith("_")}
        self.assertSetEqual(names, set(self.r.api))
        self.assertFalse(names & {"shake", "goto_both", "trajectory", "lift", "drive"})
        for fn in ("_drive", "_rim_pick", "_push_arc", "_arc"):
            self.assertTrue(hasattr(CasaHost, fn))

    def test_ik_and_home(self):
        for arm, goal in [("left", (0.534, -0.006, 0.231)), ("right", (0.809, 0, 0.218))]:
            self.assertTrue(self.r.goto(arm, goal, pitch=0, yaw=0, roll=0, dry_run=True).ok)
        self.assertFalse(self.r.goto("left", (4, 4, 4), dry_run=True).ok)
        self.assertFalse(self.device.calls)
        self.assertTrue(self.r.goto("right", by=[0, 0, 0.02]).ok)
        self.assertTrue(self.r.arc("left", [0.4, 0.2, 0.2], 5, dry_run=True).ok)
        self.assertNotIn("home", self.r.api)
        with self.assertRaises(ValueError):
            self.r.goto("right", initial=True, by=[0, 0, 0.01])
        self.assertTrue(self.r.goto("right", initial=True, dry_run=True).ok)
        self.assertTrue(self.r.goto("right", initial=True).ok)
        self.assertEqual(len(self.device.calls), 2)
        p = self.device.calls[-1][0]
        np.testing.assert_allclose(p["right"][-1], self.r.state()["right"].initial_joints, atol=1e-12)

    def test_projection(self):
        k = np.array([[80.0, 0, 40], [0, 80, 30], [0, 0, 1.0]])
        depth = np.ones((60, 80), np.float32) * 0.7
        np.testing.assert_allclose(register(depth, k, k, np.eye(4), depth.shape), depth)
        pose, _ = resolve_tf_edges({"lift_link|cam": [0.2, 0.1, 0.1, 0, 0, 0, 1]}, {}, "cam", "lift_link")
        self.device.cameras.frames["head"] = Frame(np.zeros((60, 80, 3), np.uint8), 0, k, pose, depth)
        v = self.r.vision
        xyz = v.to_world("head", (40, 30)).xyz
        np.testing.assert_allclose(xyz, [0.2, 0.1, 0.8], atol=1e-6)
        np.testing.assert_allclose(v.to_pixel(xyz), [40, 30])
        self.assertEqual(v.depth().shape, (60, 80))
        self.assertEqual(v.camera().width, 80)
        m = v.find("head", at=(40, 20))
        self.assertTrue(v.measure(m[0]).found)
        self.assertTrue(v.things())
        v.look("head", masks=m, marks=[(12, 12)], grid=True)
        self.assertEqual(len(v.pictures), 1)

    def test_no_open_or_duplicate_shake(self):
        self.device.initial[13] = 1.0
        c = Cocktail(INSTRUCTION, self.r)
        with self.assertRaisesRegex(ValueError, "夹爪开度未通过检查"):
            c.shake()
        self.assertFalse(self.device.calls)
        self.r.gripper("left", "close")
        self.r.gripper("right", "close")
        plan = c.shake.plan()
        self.assertEqual(plan.send_fps, HZ)
        self.assertGreater(len(plan.rows), 450)
        self.assertTrue((np.ptp(plan.rows[:, 6:], axis=0) == 0).all())
        c.shake.prepare()
        self.r.records.turn += 1
        c.shake()
        self.assertTrue(c.shake.completed)
        self.assertEqual(list(self.device.calls[-1][0]), ["left"])
        c.shake()
        self.assertEqual(len(self.device.calls), 4)
        self.assertFalse(c.handoff(DONE, self.r)[1])

    def test_real_kernel_task_handoff(self):
        engine = Responses(
            "m=robot.find('head','shaker')[0]; robot.look(masks=m)",
            "robot.gripper('left','close'); robot.gripper('right','close'); robot.look('right_wrist'); print(m.box)",
            "print(task.prepare_shake()); print(robot.state()); robot.look('all')",
            "print(task.shake())",
            "print(task.shake())",
            "robot.goto('left', by=(0,0,.02)); robot.gripper('left','open'); robot.gripper('right','open')",
            "print('COCKTAIL_DONE')",
        )
        text = self.run_task(engine)
        self.assertIn("报告已放回", text)
        self.assertTrue(self.device.ended)
        self.assertEqual(sum("摇酒回放" in line for line in self.logs), 1)
        self.assertEqual(engine.requests[0][1]["content"][0]["text"].count(INSTRUCTION), 1)
        grip_result, images = engine.observation(2)
        self.assertEqual(grip_result.strip(), "(20, 10, 59, 39)")
        self.assertEqual(images[0]["type"], "image_url")
        self.assertIn("已到起摇位", engine.observation(3)[0])
        result, images = engine.observation(4)
        self.assertEqual(images, [])
        self.assertEqual(result.strip(), "摇酒已完成。")
        self.assertIn("无需重复执行", engine.observation(5)[0])
        self.assertEqual(len(self.device.calls), 7)

    def test_prepare_from_far_grasp_uses_recorded_joints_without_ik(self):
        # The 10:11:18 pose where swing IK missed the target by 136.5 mm.
        self.device.initial[:6] = self.r.plan.solve(
            "left", np.zeros(6), np.array([0.7936904, 0.2760780, 0.2383718]),
            BASIS.T @ rotation_of(4.1, -0.28, -0.78),
        )
        self.device.initial[[6, 13]] = [0.463, 0.350]
        self.r.goals.update(left=0.0, right=0.35)
        before = self.device.state()
        shake = Cocktail(INSTRUCTION, self.r).shake
        plan = shake.plan()
        first = plan.rows[round(plan.entry_bridge_s * HZ), :6]
        with patch.object(self.r.plan, "solve", side_effect=AssertionError("unexpected IK")):
            self.assertIn("已到起摇位", shake.prepare())
            self.assertIn("已到起摇位", shake.prepare())
        self.assertFalse(shake.completed)
        self.assertEqual(len(self.device.calls), 1)
        paths, grips = self.device.calls[0]
        self.assertIsNone(grips)
        self.assertEqual(list(paths), ["left"])
        path = paths["left"]
        np.testing.assert_allclose(path[0], before[:6])
        np.testing.assert_allclose(path[-1], first, atol=1e-10)
        self.assertLessEqual(np.max(abs(np.diff(path, axis=0))) * HZ, 0.85)
        self.assertLessEqual(np.max(abs(np.diff(path, n=2, axis=0))) * HZ**2, 3)
        self.assertEqual(shake.plan().entry_bridge_s, 0)
        np.testing.assert_array_equal(self.device.state()[6:], before[6:])
        self.assertEqual(self.r.goals, {"left": 0.0, "right": 0.35})
        self.r.records.turn += 1
        self.assertEqual(shake(), "摇酒已完成。")
        self.assertIn("无需重复执行", shake.prepare())
        self.assertEqual(len(self.device.calls), 2)

    def test_prepare_reports_missed_target_without_starting_playback(self):
        shake = Cocktail(INSTRUCTION, self.r).shake
        self.device.initial[13] = 1.0
        with self.assertRaisesRegex(ValueError, "夹爪开度未通过检查"):
            shake.prepare()
        self.device.initial[13] = 0.35
        with patch.object(self.r, "run_path", return_value=20):
            self.assertIn("未确认到达起摇位", shake.prepare())
        self.assertFalse(shake.completed)
        self.assertFalse(self.device.calls)

    def test_no_playback_from_print(self):
        c = Cocktail(INSTRUCTION, self.r)
        self.r.gripper("left", "close")
        self.r.gripper("right", "close")
        c.handoff("SHAKE_READY", self.r)
        self.assertFalse(c.shake.completed)
        self.assertEqual(len(self.device.calls), 2)

    def test_old_mask_cannot_refresh_a_failed_measurement(self):
        frame = Frame(
            np.zeros((60, 80, 3), np.uint8), 0, np.diag([400., 400., 1.]),
            np.eye(4), np.full((60, 80), 0.7, np.float32),
        )
        self.device.cameras.frames["head"] = frame
        first = self.r.dispatch("measure", ("cup",), {})
        self.assertTrue(first.found)
        self.r.vision.segment = lambda *args: []
        self.assertFalse(self.r.dispatch("measure", ("cup",), {}).found)
        self.assertIn("待复核", self.r.records.block())
        self.r.dispatch("measure", (first.masks,), {})
        self.assertIn("待复核", self.r.records.block())
        self.r.vision.segment = Responses.segment
        self.r.dispatch("measure", ("cup",), {})
        self.assertNotIn("待复核", self.r.records.block())
        self.assertEqual(self.r.records.block().count("Thing#"), 1)
        fresh = Robot(self.device, INSTRUCTION, self.event, Responses.segment, Mock(), Mock())
        self.assertEqual(fresh.records.block(), "")

    def test_ordinary_motion_keeps_live_state_out_of_tool_feedback(self):
        engine = Responses(
            "print(robot.gripper('right', 0.65))",
            "print(robot.state()); robot.look('right_wrist')",
            *["print('observe')"] * 6,
        )
        self.run_task(engine)
        result, images = engine.observation(1)
        self.assertEqual(images, [])
        self.assertIn("Grip right", result)
        self.assertNotIn("grasp point", result)
        state, images = engine.observation(2)
        self.assertIn("grasp point", state)
        self.assertEqual(images[0]["type"], "image_url")

    def test_cannot_start_without_a_live_device(self):
        for device in (None, Recording()):
            self.device = device
            engine = Responses("print('unexpected')")
            with self.assertRaisesRegex(ValueError, "请先连接"):
                self.run_task(engine)
            self.assertFalse(engine.requests)

    def test_offline_rejects_motion(self):
        self.device = Recording()
        with self.assertRaises(ValueError):
            self.device.execute({})

    def test_parser(self):
        self.assertEqual(parse("robot.goto(1,2)")[0], None)
        self.assertEqual(
            parse(tool_reply("python", {"code": "1+1"})),
            ("python", {"code": "1+1"}),
        )

    def test_cancel_pending_cell(self):
        class Slow(Responses):
            def generate(s, *args):
                threading.Timer(0.12, self.event.set).start()
                return super(Slow, s).generate(*args)

        t = time.monotonic()
        self.assertEqual(self.run_task(Slow("while True: pass")), "已暂停")
        self.assertLess(time.monotonic() - t, 4)
        self.assertTrue(self.device.ended)

    def test_cancel_during_motion(self):
        device = object.__new__(X1)
        device.cancel = self.event
        device.activate = Mock()
        device.feedback = Mock()
        device.feedback.read.return_value = SimpleNamespace(joints=np.zeros(6))
        device.robot = Mock()
        device.robot.send_joints.side_effect = lambda *args: self.event.set()
        with self.assertRaises(Paused):
            device.execute({"left": np.zeros((40, 6)), "right": np.zeros((40, 6))})
        self.assertEqual(device.robot.send_joints.call_count, 1)

    def test_no_parallel_or_text_commands(self):
        first = tool_reply("python", {"code": "x=1"})
        second = tool_reply("python", {"code": "print(x)"}, "call-2")
        first["tool_calls"].extend(second["tool_calls"])
        self.assertEqual(parse(first), (None, {}))
        self.assertEqual(parse('<tool_call>{"name":"python","arguments":{"code":"x=1"}}</tool_call>'), (None, {}))

    def test_joint_residual_yields_feedback_not_task_failure(self):
        execute = self.device.execute

        def offset(paths, *args, **kwargs):
            steps = execute(paths, *args, **kwargs)
            if paths:
                self.device.initial[5] += 0.03  # wrist rotation, virtually unchanged grasp point
            return steps

        self.device.execute = offset
        move = self.r.dispatch("goto", ("left",), {"by": (0, 0, 0.04)})
        self.assertTrue(move.ok)
        self.assertGreater(move.err_deg, 1.43)
        self.assertIsNone(self.r.fatal)

    def test_blocked_breaks_cell_and_model_can_observe(self):
        def blocked(paths, grips=None, *, monitor=None):
            raise CallFailed("Blocked", "Playback interrupted")

        self.device.execute = blocked
        engine = Responses(
            "robot.goto('left', by=(0,0,.1)); robot.gripper('left','close')",
            "print(robot.state())",
            *["print('observing')"] * 6,
        )
        self.run_task(engine)
        result, images = engine.observation(1)
        self.assertIn("Blocked", result)
        self.assertIn("gripper opening", result)
        self.assertEqual([item["type"] for item in images], ["image_url"] * 3)
        self.assertIn("grasp point", engine.observation(2)[0])
        self.assertIn("Blocked: Playback interrupted", str(engine.requests[1]))
        self.assertFalse(any(line.startswith("robot.gripper") for line in self.logs))

    def test_pause_before_output(self):
        engine = Responses("robot.gripper('left','open')")
        self.event.set()
        self.assertEqual(self.run_task(engine), "已暂停")
        self.assertFalse(self.device.calls)


if __name__ == "__main__":
    unittest.main()
