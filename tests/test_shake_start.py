"""Offline entry checks for the two Dec 19 runs. The logs only recorded max |dq|."""

import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial.transform import Rotation

from tests.test_manual import Clock, Sim
from x1_rua.config import HZ
from x1_rua.l0 import motion
from x1_rua.l0.device import Paused
from x1_rua.l0.planner import interpolate
from x1_rua.l0.teleop.robot import JointFeedback
from x1_rua.l1.robot import BASIS, Robot, rotation_of
from x1_rua.station.shake import Replay, StationShake
from x1_rua.tasks.cocktail import Cocktail, shake
from x1_rua.tasks.cocktail.poses import Attachment, pose
from x1_rua.tasks.cocktail.shake import JOINT_INSET_RAD, START_JOINT_RAD, _canonical_keyframes


class StrokeSearch(unittest.TestCase):
    def test_closest_pivot_first_then_next_clear_position(self):
        plan = Mock()
        plan.kin.limits.return_value = (-np.ones(6), np.ones(6))
        plan.fk.side_effect = [np.eye(4), pose([0.42, 0.11, 0])]
        held = Attachment(pose([0, -0.2, 0]), pose([0.08, 0.04, 0]))
        base = {"joints": [np.zeros(6)]}
        with patch.object(shake, "shifted_recipe", return_value=base) as shift, patch.object(
            shake, "check_path", side_effect=[Mock(ok=False, reason="blocked"), Mock(ok=True)]
        ):
            next(shake.stroke_candidates(plan, base, held, None, np.ones(7), lambda: False))
        attempts = [(call.args[2], call.kwargs["lateral"]) for call in shift.call_args_list]
        np.testing.assert_allclose(attempts, [(340, 0.07), (350, 0.08)])
        np.testing.assert_array_equal(plan.fk.call_args.args[1], np.ones(6))


class Arm(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        for module in ("x1_rua.l0.device", "x1_rua.l1.feedback"):
            self.enterContext(patch(f"{module}.time", self.clock))
        self.device = Sim(self.clock)
        self.device.cameras = None
        self.device.grip.update(left=0.463, right=0.350)
        self.logs = []
        self.robot = Robot(self.device, "test", self.clock, None, self.logs.append, Mock())
        self.robot.records.turn = 14
        self.robot.goals["left"] = 0.0
        # Reconstruct the rounded 10:32:47 grasp pose before the first prepare.
        self.device.q["left"] = self.robot.plan.solve(
            "left", np.zeros(6), np.array([0.691, 0.297, 0.239]), BASIS.T @ rotation_of(5, 0, -1)
        )
        self.shake = Cocktail("test", self.robot).shake


class ShakeStartTests(Arm):
    def residual(self, delta):
        # Simulate an offset, without assuming which real joint caused the logged maximum.
        def send(side, q):
            self.device.send(side, q)
            self.device.q[side] += delta

        self.device.robot.send_joints = send

    def test_recording_has_joint_clearance_and_preserves_orientation_and_stroke(self):
        raw = np.array(self.shake.recipe["joints"])
        lo, hi = self.robot.plan.kin.limits("left", JOINT_INSET_RAD)
        self.assertLess(raw[:, 1].min(), lo[1])
        frames = _canonical_keyframes(self.shake.recipe, lo, hi)
        self.assertAlmostEqual(frames[:, 1].min(), lo[1] + START_JOINT_RAD)
        np.testing.assert_array_equal(raw, self.shake.recipe["joints"])
        np.testing.assert_allclose(np.diff(raw, axis=0), np.diff(frames, axis=0), atol=1e-12)
        for old, new in zip(raw, frames, strict=True):
            before, after = (self.robot.plan.fk("left", q) for q in (old, new))
            np.testing.assert_allclose(before[:3, :3], after[:3, :3], atol=1e-12)
        plan = self.shake.plan()
        np.testing.assert_allclose(plan.start_left, frames[0])
        self.assertGreater(plan.start_left[1], 0.14)
        self.assertGreater(hi[3] - plan.start_left[3], 0.35)
        self.device.q["left"] = plan.start_left.copy()
        path = self.shake.plan().rows[:, :6]
        vertical = [self.robot.plan.fk("left", q)[2, 2] for q in path]
        tilt = np.degrees(np.arccos(np.clip(vertical, -1, 1)))
        peaks, _ = find_peaks(tilt, prominence=12, distance=HZ // 4)
        self.assertEqual(len(peaks), 3)
        self.assertAlmostEqual(tilt.max(), 40.6, delta=0.2)
        np.testing.assert_allclose(path[-1], path[0])
        self.assertGreaterEqual(path[:, 1].min(), 0.109)
        self.assertTrue(np.all((lo <= path) & (path <= hi)))
        self.assertLessEqual(np.max(abs(np.diff(path, axis=0))) * HZ, 1.5)

    def test_smaller_stroke_scales_held_pivot_and_keeps_the_full_stroke_timing(self):
        tool = pose([-0.033, 0.004, 0.02], Rotation.from_euler("y", 2, degrees=True).as_matrix())
        held = Attachment(np.eye(4), tool)
        planner, row = self.robot.plan, self.device.state()
        with patch.object(shake, "check_path", return_value=Mock(ok=True)) as check:
            _, recipe = next(shake.stroke_candidates(planner, self.shake.recording, held, None, row, lambda: False))

        def poses(frames):
            return np.stack([held.body_at(planner.fk("left", q)) for q in frames])

        def turns(path):
            return Rotation.from_matrix(path[:, :3, :3] @ path[0, :3, :3].T).as_rotvec()

        full = poses(recipe["joints"])
        checked = poses(check.call_args.args[3]["left"])
        displacements = full[:, :3, 3] - full[0, :3, 3]
        np.testing.assert_allclose(checked[:, :3, 3], full[0, :3, 3] + 0.7 * displacements, atol=1e-5)
        np.testing.assert_allclose(turns(checked), 0.7 * turns(full), atol=1e-5)

        row[:6] = recipe["start_joints"]
        smaller = self.shake.plan(row, recipe=recipe)
        original = self.shake.plan(
            row, recipe={k: v for k, v in recipe.items() if k not in ("amplitude_scale", "scaled_joints")}
        )
        self.assertEqual(smaller.duration_s, original.duration_s)
        before, after = (poses(plan.rows[:, :6]) for plan in (original, smaller))
        np.testing.assert_allclose(np.ptp(after[:, 2, 3]), 0.7 * np.ptp(before[:, 2, 3]), atol=1e-4)
        peaks = [find_peaks(np.degrees(np.arccos(path[:, 2, 2])), prominence=12)[0] for path in (before, after)]
        self.assertEqual(len(peaks[0]), 3)
        np.testing.assert_array_equal(*peaks)
        np.testing.assert_allclose(smaller.rows[[0, -1]], original.rows[[0, -1]])

    def test_first_residual_uses_measured_bridge_without_reissuing_prepare(self):
        self.residual([0, 0, 0, 0.0313, 0, 0])
        text = self.shake.prepare()
        self.assertIn("已到起摇位", text)
        self.assertIn("J4 +0.0313", text)
        self.assertIn("最近限位 J2", text)
        self.assertIn("实测", self.logs[-1])
        n = len(self.device.ops)
        self.assertGreater(n, 0)
        self.assertIn("已到起摇位", self.shake.prepare())
        self.assertEqual(len(self.device.ops), n)
        entry = self.device.q["left"].copy()
        self.robot.records.turn += 1
        self.assertEqual(self.shake(), "摇酒已完成。")
        np.testing.assert_allclose(self.device.ops[n][2], entry)
        np.testing.assert_allclose(self.device.ops[-1][2], entry)
        self.assertTrue(all(op[:2] == ("arm", "left") for op in self.device.ops))

    def test_final_logged_error_can_bridge_when_stable_and_in_range(self):
        self.residual([0, 0, 0, 0.0519, 0, 0])
        self.assertIn("已到起摇位", self.shake.prepare())
        plan = self.shake.plan()
        self.assertGreater(plan.entry_bridge_s, 0)
        np.testing.assert_allclose(plan.rows[0, :6], self.device.q["left"])
        np.testing.assert_allclose(plan.rows[round(plan.entry_bridge_s * HZ), :6], plan.start_left)

    def test_failed_prepare_does_not_repeat_motion_or_enable_shake(self):
        self.residual([0, 0, 0, 0.0679, 0, 0])
        self.assertIn("未确认到达起摇位", self.shake.prepare())
        self.assertIn("J4 +0.0679", self.robot.records.block())
        n = len(self.device.ops)
        for turn in range(15, 20):
            self.robot.records.turn = turn
            self.assertIn("复核仍未通过", self.shake.prepare())
        self.robot.records.turn += 1
        with self.assertRaisesRegex(ValueError, "尚未确认"):
            self.shake()
        self.assertFalse(self.shake.completed)
        self.assertEqual(len(self.device.ops), n)

    def test_joint_errors_are_judged_by_position_and_orientation(self):
        for delta in ([0, 0.04, 0.04, -0.04, 0, 0], [0, 0, 0, 0, 0, 0.2]):
            with self.subTest(delta=delta):
                self.shake.reset_preparation()
                self.device.q["left"] = np.zeros(6)
                self.residual(delta)
                self.assertIn("未确认到达起摇位", self.shake.prepare())

    def test_preparation_cannot_be_skipped_or_used_in_the_same_turn(self):
        with self.assertRaisesRegex(ValueError, "尚未确认"):
            self.shake()
        self.assertFalse(self.device.ops)
        self.shake.prepare()
        with self.assertRaisesRegex(ValueError, "下一轮"):
            self.shake()
        self.robot.gripper("right", 0.35)
        self.robot.records.turn += 1
        with self.assertRaisesRegex(ValueError, "尚未确认"):
            self.shake()
        self.assertFalse(self.shake.completed)

    def test_drift_after_confirmation_blocks_playback(self):
        self.shake.prepare()
        n = len(self.device.ops)
        self.robot.records.turn += 1
        self.device.q["left"][1] = 0.054
        with self.assertRaisesRegex(ValueError, "最近限位 J2"):
            self.shake()
        self.assertEqual(len(self.device.ops), n)

    def test_gripper_opens_during_recheck(self):
        self.shake.prepare()
        n = len(self.device.ops)
        self.robot.records.turn += 1
        wait = self.clock.wait

        def open_gripper(dt):
            self.device.grip["right"] = 0.95
            return wait(dt)

        self.clock.wait = open_gripper
        with self.assertRaisesRegex(ValueError, "夹爪开度未通过检查"):
            self.shake()
        self.assertEqual(len(self.device.ops), n)

    def test_unstable_or_stale_pose_cannot_confirm(self):
        self.device.q["left"] = self.shake.plan().start_left
        read = self.device.read

        def wobble(side):
            sample = read(side)
            sample.joints[3] += 0.008 * (-1) ** round(self.clock.now * HZ)
            return sample

        self.device.feedback.read = wobble
        self.assertIn("未确认停稳", self.shake.prepare())
        self.device.feedback.read = lambda side: JointFeedback(self.device.q[side], 123)
        with self.assertRaisesRegex(RuntimeError, "时间戳未更新"):
            self.shake.prepare()
        self.assertFalse(self.device.ops)

    def test_pause_during_recheck_leaves_no_permission_to_play(self):
        self.shake.prepare()
        n = len(self.device.ops)
        self.robot.records.turn += 1
        self.clock.wait = lambda dt: self.clock.set()
        with self.assertRaises(Paused):
            self.shake()
        self.assertIsNone(self.shake.prepared_turn)
        self.assertEqual(len(self.device.ops), n)


class ReplayTests(Arm):
    """The generic tool on the same arm. Only the search for a place is left out."""

    def setUp(self):
        super().setUp()
        held = {"left": ("O1", None, (0.07, 0.07, 0.2))}
        self.robot.live_scene = SimpleNamespace(held=held, closing=lambda: False, current=Mock())
        self.robot.state = lambda: {"left": SimpleNamespace(holding=self.holding)}
        self.robot.graph = SimpleNamespace(planner=SimpleNamespace(plan=self.straight))
        self.device.station_phase, self.device.station_recording = Mock(), lambda recording: recording
        self.holding, self.texts = True, []
        queues = SimpleNamespace(robot=self.robot, abort=Event(), send=self.send, submit=self.submit)
        self.tool = Replay(queues)
        self.sent = []
        self.enterContext(patch.object(StationShake, "_place", lambda shake: (shake.recording, 0.0)))

    def send(self, row, paths):
        self.sent.append(paths)
        self.device.q["left"] = paths["left"][-1]

    def straight(self, row, world, goals, **_):
        return motion.Motion({"left": interpolate(row[:6], goals["left"].joints[0])})

    def submit(self, arm, kind, run, wait, text):
        self.texts.append((arm, kind, text()))
        return run()[arm]

    def test_it_goes_to_the_start_and_plays_as_often_as_it_is_asked(self):
        for _ in range(2):
            self.sent.clear()
            result = self.tool("left", "摇酒")
            self.assertEqual((result["status"], result["message"]), ("completed", "“摇酒”已播放完"))
            played = self.sent[-1]["left"]
            np.testing.assert_allclose(played[0], self.shake.plan().start_left, atol=1e-6)
            self.assertGreater(len(played), 5 * HZ)
        self.assertEqual(self.texts[0], ("left", "shake", "播放 摇酒"))
        self.assertEqual([c.args[0] for c in self.device.station_phase.call_args_list[:2]], ["replay", "replayed"])

    def test_it_says_why_it_cannot_be_played(self):
        with self.assertRaisesRegex(ValueError, "只录了 left 手的动作"):
            self.tool("right", "摇酒")
        with self.assertRaisesRegex(ValueError, "没有名为"):
            self.tool("left", "别的")
        self.holding = None
        with self.assertRaisesRegex(ValueError, "没有拿稳"):
            self.tool("left", "摇酒")
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main()
