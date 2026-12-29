"""Offline contracts shared by the old entry point and the agent runtime."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.kernel.host import CallFailed

from tests.kernel_fixture import run
from tests.test_rua import FakeDevice, Responses, tool_reply
from x1_rua.agent.events import Timeline, format_timeline, metrics, read_events
from x1_rua.agent.tools import Effect
from x1_rua.l0.camera import Frame
from x1_rua.l1.robot import Robot


class AgentContracts(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.cancel = Event()

    def invoke(self, policy, **options):
        return run(
            self.device,
            "测试",
            self.cancel,
            policy,
            Mock(),
            Mock(),
            log_root=self.root,
            max_turns=2,
            **options,
        )

    def test_partial_execution_keeps_observation_without_replaying(self):
        execute = self.device.execute

        def block_second(*args, **kwargs):
            if self.device.calls:
                raise CallFailed("Blocked", "second motion")
            return execute(*args, **kwargs)

        self.device.execute = Mock(side_effect=block_second)
        policy = Responses(
            "robot.gripper('left',0.6)\nrobot.gripper('right',0.6)\nrobot.gripper('left',1)",
            "print(robot.state())",
        )
        self.assertEqual(self.invoke(policy), "已达到任务轮数，未确认完成")
        request = str(policy.requests[1])
        for marker in (
            "T1.A1 gripper COMPLETED",
            "T1.A2 gripper INTERRUPTED",
            "T1.S3 L3 SKIPPED",
        ):
            self.assertIn(marker, request)
        self.assertEqual(self.device.execute.call_count, 2)
        self.assertEqual(self.device.calls, [({}, {"left": 0.6})])
        self.assertTrue(self.device.ended)

    def test_timeline_has_call_site_and_receipt_before_statement_error(self):
        code = "# 检查两只夹爪\nfor arm in ('left', 'right'):\n    robot.gripper(arm, 0.5)\n    raise ValueError('stop')"
        self.invoke(Responses(code, "pass"))
        events = list(read_events(next(self.root.glob("*/events.jsonl"))))
        unit = next(e for e in events if e["event"] == "unit")
        start, end = [e for e in events if e["event"] == "rpc"]
        error = next(e for e in events if e["event"] == "unit_end")
        self.assertEqual((unit["line"], unit["call_index"]), (2, 0))
        self.assertEqual((start["statement"], start["line"]), (unit["unit"], 3))
        self.assertIn("Grip left:", end["receipt"]["result"])
        self.assertEqual(error["error"], "ValueError: stop")
        self.assertLess(end["seq"], error["seq"])

    def test_assignment_failure_reports_state_after_motion_once(self):
        policy = Responses(
            "print(robot.state())\nT5.S20 = robot.gripper('left', 0.6)\nrobot.goto('left',initial=True)",
            "print(robot.state())",
        )
        self.invoke(policy)
        feedback, _ = policy.observation(1)
        before, after = feedback.split("[异常后双臂实测]")
        self.assertNotIn("gripper opening 0.600", before)
        self.assertIn("gripper opening 0.600", after)
        self.assertIn("right: grasp point", after)
        self.assertIn("NameError: name 'T5' is not defined", after)
        self.assertEqual(self.device.calls, [({}, {"left": 0.6})])
        self.assertIn("T1.S2 L2 FAILED", str(policy.requests[1]))
        self.assertIn("T1.A2 gripper COMPLETED", str(policy.requests[1]))
        self.assertNotIn("从 S", str(policy.requests[1]))

    def test_trial_before_python_error_does_not_report_a_motion(self):
        policy = Responses(
            "robot.goto('left', by=[0, 0, 0.02], dry_run=True)\nprint(missing)",
            "print(robot.state())",
        )
        self.invoke(policy)
        feedback, _ = policy.observation(1)
        self.assertIn("NameError", feedback)
        self.assertNotIn("[异常后双臂实测]", feedback)
        self.assertFalse(self.device.calls)

    def test_catching_a_scene_interruption_cannot_resume_motion(self):
        from x1_rua.l1.scene import Scene

        policy = Responses(
            "s=robot.scene()\no=s.track('cup')\np=s.plan_grasp(o,'left')\n"
            "try:\n    p.execute(1)\nexcept Blocked:\n    robot.gripper('left',0.5)\n"
            "robot.gripper('right',0.5)",
            "print(robot.state())",
        )
        with (
            patch.object(Scene, "capture", lambda self: None),
            patch.object(Scene, "plan", lambda self: None),
            patch.object(Scene, "execute", side_effect=CallFailed("Blocked", "目标移动或丢失")) as execute,
            patch.object(Robot, "gripper", return_value=None) as grip,
        ):
            self.invoke(policy)
        execute.assert_called_once()
        grip.assert_not_called()
        self.assertFalse(self.device.calls)
        self.assertIn("目标移动或丢失", policy.observation(1)[0])
        self.assertEqual(len(policy.observation(1)[1]), 3)
        self.assertIn("T1.S4 L4 INTERRUPTED", str(policy.requests[1]))
        self.assertIn("T1.S5 L8 CANCELLED", str(policy.requests[1]))

    def test_unverified_completion_then_finish(self):
        policy = Responses()
        policy.generate = Mock(
            side_effect=[
                tool_reply("python", {"code": "print('COCKTAIL_DONE')"}),
                tool_reply("finish", {"status": "stuck", "summary": "无法确认"}),
            ]
        )
        self.assertEqual(self.invoke(policy), "任务未完成 · 无法确认")
        self.assertIn("尚未完成摇酒", str(policy.generate.call_args.args[0]))
        logs = sorted(self.root.glob("*/round_*/execution.json"))
        self.assertEqual(
            [json.loads(p.read_text())["tool"] for p in logs], ["python", "finish"]
        )
        self.assertFalse(self.device.calls)
        self.assertTrue(self.device.ended)

    def test_registry_matches_legacy_dispatch_without_invoking_handlers(self):
        robot = Robot(
            self.device, "test", self.cancel, Responses.segment, Mock(), Mock()
        )
        api = robot.api
        for name in [
            "look",
            "image",
            "camera",
            "find",
            "measure",
            "things",
            "to_world",
            "to_pixel",
        ]:
            self.assertEqual(api[name], getattr(robot.vision, name))
        for name in ["goto", "gripper", "wait", "state", "task", "scene"]:
            self.assertEqual(api[name], getattr(robot, name))
        self.assertEqual(api.resolve("goto", (), {}).effect, Effect.MOTION)
        self.assertEqual(api.resolve("goto", (), {"dry_run": True}).effect, Effect.TRIAL)
        self.assertEqual(api.resolve("scene", (1, "pair"), {}).effect, Effect.TRIAL)
        self.assertEqual(
            api.resolve("scene", (1, "pair"), {"dry_run": False}).effect, Effect.MOTION
        )
        with self.assertRaises(ValueError):
            api.register("task.parallel", Mock(), Effect.MOTION)
        api.freeze()
        with self.assertRaises(ValueError):
            api.bind("goto", Mock())
        self.assertFalse(self.device.calls)

    def test_setup_failure_releases_control_and_kernel(self):
        with patch("x1_rua.agent.session.Kernel") as kernel:
            kernel.return_value.start.side_effect = RuntimeError("kernel start")
            with self.assertRaisesRegex(RuntimeError, "kernel start"):
                self.invoke(Responses())
            kernel.return_value.close.assert_called_once()
        self.assertTrue(self.device.ended)

    def test_only_station_is_registered(self):
        from x1_rua.tasks.catalog import TASKS
        self.assertEqual(list(TASKS), ["cocktail"])

    def test_timeline_correlates_submissions_and_tracks_exit(self):
        self.invoke(Responses("robot.gripper('left', 0.5)", "print('private input')"))
        path = next(self.root.glob("*/events.jsonl"))
        events = list(read_events(path))
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))
        self.assertEqual(events[-1]["reason"], "limit")
        self.assertNotIn("private input", path.read_text())
        motion = [e for e in events if e["event"] == "motion"]
        self.assertEqual([e["status"] for e in motion], ["SUBMITTED", "RETURNED"])
        self.assertEqual({e["rpc"] for e in motion}, {"T1.A1"})
        self.assertEqual(metrics(path.parent)["requests"], 2)
        self.assertIn("设备执行", format_timeline(path))
        self.assertIn("没有时间线", format_timeline(self.root / "old.jsonl"))

    def test_ros_state_prefers_nearest_wrist_and_omits_stale_camera(self):
        import time
        from threading import Lock

        from x1_rua.l0.camera import RosCameras

        cameras = object.__new__(RosCameras)
        cameras.lock = Lock()
        now = time.monotonic()
        cameras.after_motion = now - .5
        head = Frame(np.zeros((2, 2, 3), dtype=np.uint8), 50., received=now)
        cameras.frame = Mock(return_value=head)
        def image(stamp, delay):
            return ({"time":stamp}, head.rgb, now-delay)
        cameras.buf = {"depth": [], "left_wrist": [image(49.99, .05), image(50.1, 0)],
                       "right_wrist": [image(50., .8), image(49., .1)]}
        frames, row = cameras.decision_frame(lambda: "joints")
        self.assertEqual(row, "joints")
        self.assertEqual(tuple(frames), ("head","left_wrist"))
        self.assertAlmostEqual(frames["left_wrist"].stamp,49.99)

    def test_event_write_failure_is_isolated(self):
        with Timeline(self.root / "nonexistent") as events:
            events.emit("start")
        self.assertTrue(events.incomplete)
