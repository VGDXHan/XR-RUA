"""Exercise the X1 pose tracker with a synthetic feedback stream. No SDK connection."""

import unittest
from collections import deque
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.kernel.host import Stop

from tests.test_manual import Clock, Sim
from x1_rua.config import HZ
from x1_rua.l0.device import Paused
from x1_rua.l0.planner import Planner
from x1_rua.l0.teleop.robot import JointFeedback
from x1_rua.l1 import feedback
from x1_rua.l1.robot import BASIS, Robot, rotation_of
from x1_rua.tasks.cocktail import Cocktail


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        for module in ("x1_rua.l0.device", "x1_rua.l1.feedback"):
            self.enterContext(patch(f"{module}.time", self.clock))
        self.d = Sim(self.clock)
        self.d.cameras = None
        # Approximate the measured left grasp pose from the 12:05:43 lift.
        self.d.q["left"] = Planner().solve(
            "left", np.zeros(6), np.array([0.755, 0.259, 0.207]), BASIS.T @ rotation_of(1, 0, 0)
        )
        self.d.grip["left"] = 0.45
        self.log = []
        self.r = Robot(self.d, "test", self.clock, None, self.log.append, Mock())
        self.r.goals["left"] = 0.0
        self.sent = []

    def delay_feedback(self, seconds):
        pending = deque()

        def send(side, q):
            self.sent.append((self.clock.now, q.copy()))
            pending.append((self.clock.now + seconds, q.copy()))

        def read(side):
            while pending and pending[0][0] <= self.clock.now + 1e-8:
                self.d.q["left"] = pending.popleft()[1]
            return self.d.read(side)

        self.d.robot.send_joints = send
        self.d.feedback.read = read

    def test_200ms_delay_finishes_lift_without_releasing_or_bursting(self):
        self.delay_feedback(0.2)
        move = self.r.goto("left", by=(0, 0, 0.10), path="line")
        self.assertTrue(move.ok)
        self.assertAlmostEqual(move.at[2], 0.307, delta=0.003)
        self.assertEqual(len(self.sent), move.steps)
        intervals = np.diff([t for t, _ in self.sent])
        self.assertGreaterEqual(intervals.min(), 0.02 - 1e-8)
        self.assertFalse(self.log)
        self.assertFalse(self.d.ops)  # no gripper commands
        self.assertEqual(self.r.goals["left"], 0.0)

    def test_normal_feedback_does_not_slow_the_plan(self):
        self.delay_feedback(0.04)
        move = self.r.goto("left", by=(0, 0, 0.10))
        self.assertTrue(move.ok)
        np.testing.assert_allclose(np.diff([t for t, _ in self.sent]), 0.02)
        self.assertFalse(self.log)

    def test_fresh_stationary_feedback_reports_full_error_without_blocking(self):
        self.delay_feedback(5.0)
        move = self.r.goto("left", by=(0, 0, 0.1))
        self.assertEqual(len(self.sent), move.steps)
        self.assertAlmostEqual(move.err_mm, 100)
        self.assertFalse(move.blocked)
        self.assertIsNone(move.reached)
        np.testing.assert_allclose(np.diff([t for t, _ in self.sent]), 0.02)
        self.assertFalse(self.d.ops)

    def test_pause_while_waiting_stops_before_next_command(self):
        self.delay_feedback(5.0)
        wait = self.clock.wait

        def interrupt(dt):
            wait(dt)
            if self.sent and self.clock.now - self.sent[-1][0] > 0.05:
                self.clock.set()

        self.clock.wait = interrupt
        with self.assertRaises(Paused):
            self.r.goto("left", by=(0, 0, 0.1))
        self.assertLess(self.clock.now - self.sent[-1][0], 0.1)
        self.assertFalse(self.d.ops)

    def test_frozen_source_time_is_a_feedback_failure(self):
        start = self.clock.now
        self.delay_feedback(5.0)
        self.d.feedback.read = lambda side: JointFeedback(self.d.q[side], 123)
        with self.assertRaisesRegex(Stop, "时间戳未更新"):
            self.r.dispatch("goto", ("left",), {"by": (0, 0, 0.1)})
        self.assertIsInstance(self.r.fatal, RuntimeError)
        self.assertLessEqual(self.clock.now - start, feedback.FEEDBACK_WAIT_S + 0.021)

    def test_regressing_source_time_fails_closed(self):
        self.delay_feedback(5.0)
        self.d.feedback.read = lambda side: JointFeedback(self.d.q[side], int(1e10 - self.clock.now * 1e9))
        with self.assertRaisesRegex(RuntimeError, "时间戳回退"):
            self.r.goto("left", by=(0, 0, 0.1))

    def shake_with_stationary_arm(self):
        self.d.grip["right"] = self.r.goals["right"] = 0.35
        shake = Cocktail("test", self.r).shake
        self.d.q["left"] = shake.plan().start_left
        self.assertIn("已到起摇位", shake.prepare())
        self.r.records.turn += 1
        self.d.q["left"][3] += 0.0313  # residual inside the entry bridge range
        self.delay_feedback(60.0)  # Fresh timestamps but no motion during the recording.
        return shake

    def test_playback_streams_both_bridges_and_recording_with_fresh_stationary_feedback(self):
        shake = self.shake_with_stationary_arm()
        start = self.d.q["left"].copy()
        plan = shake.plan()
        self.assertGreater(plan.entry_bridge_s, 0)
        self.assertGreater(plan.exit_bridge_s, 0)
        shake()
        self.assertTrue(shake.completed)
        np.testing.assert_array_equal(self.d.q["left"], start)
        np.testing.assert_allclose([q for _, q in self.sent], plan.rows[:, :6])
        np.testing.assert_allclose(np.diff([t for t, _ in self.sent]), 1 / plan.send_fps)
        self.assertFalse(self.d.ops)

    def test_playback_still_stops_on_frozen_feedback(self):
        shake = self.shake_with_stationary_arm()
        read = self.d.feedback.read

        def freeze(side):
            if self.sent:
                return JointFeedback(self.d.q[side], round(self.sent[0][0] * 1e9))
            return read(side)

        self.d.feedback.read = freeze
        with self.assertRaisesRegex(RuntimeError, "时间戳未更新"):
            shake()
        self.assertFalse(shake.completed)
        self.assertGreater(len(self.sent), 0)
        self.assertLessEqual(self.clock.now - self.sent[0][0], feedback.FEEDBACK_WAIT_S + 1 / HZ)

    def test_playback_rejects_a_changed_start_before_sending(self):
        shake = self.shake_with_stationary_arm()

        def move_before_first_frame():
            self.d.q["left"][0] += 0.5

        self.d.activate.side_effect = move_before_first_frame
        with self.assertRaisesRegex(RuntimeError, "moved before execution"):
            shake()
        self.assertFalse(self.sent)
        self.assertFalse(shake.completed)

    def test_playback_stops_on_joint_command_failure(self):
        shake = self.shake_with_stationary_arm()
        self.d.robot.send_joints = Mock(side_effect=RuntimeError("SDK rejected command"))
        with self.assertRaisesRegex(RuntimeError, "SDK rejected command"):
            shake()
        self.d.robot.send_joints.assert_called_once()
        self.assertFalse(shake.completed)

    def test_playback_still_honors_pause_before_next_frame(self):
        shake = self.shake_with_stationary_arm()
        send = self.d.robot.send_joints

        def pause_after_tenth(side, q):
            send(side, q)
            if len(self.sent) == 10:
                self.clock.set()

        self.d.robot.send_joints = pause_after_tenth
        with self.assertRaises(Paused):
            shake()
        self.assertEqual(len(self.sent), 10)
        self.assertFalse(shake.completed)

    def test_small_position_errors_are_reported_without_blocking(self):
        start = self.d.q["left"].copy()
        self.d.robot.send_joints = Mock()
        for dz in (0.007, 0.012, 0.020):
            with self.subTest(dz=dz):
                self.d.q["left"] = start
                move = self.r.goto("left", by=(0, 0, dz))
                self.assertAlmostEqual(move.err_mm, dz * 1000, places=3)
                self.assertIsNone(move.reached)
                self.assertTrue(move.ok)
                self.assertNotIn("short of target", str(move))
                self.assertIn(f"{dz * 1000:.0f} mm", str(move))
                self.assertFalse(move.blocked)
                self.assertNotIn("BLOCKED", str(move))

    def test_right_goto_reports_14mm_and_3deg_without_failing(self):
        self.d.execute = Mock(return_value=38)
        before = self.r.state().right
        move = self.r.goto("right", by=(0, 0, 0.014), pitch=before.angles[0] + 3, grip=0.7)
        self.assertEqual(move.at, before.xyz)
        self.assertAlmostEqual(move.err_mm, 14)
        self.assertAlmostEqual(move.err_deg, 3, delta=0.01)
        self.assertIsNone(move.reached)
        self.assertTrue(move.ok)
        self.assertIn("Move right: at ", str(move))
        self.assertIn("14 mm 3°", str(move))

    def test_final_large_offset_is_reported(self):
        self.d.execute = Mock(return_value=50)
        move = self.r.goto("left", by=(0, 0, 0.05))
        self.assertAlmostEqual(move.err_mm, 50)
        self.assertGreater(move.lag_mm, 45)
        self.assertNotIn("BLOCKED", str(move))

    def test_measured_opening_visible_even_with_full_close_target(self):
        self.assertIn("opening 0.450, target 0.000", str(self.r.state().left))
        self.d.execute = Mock(return_value=38)
        grip = self.r.gripper("left", "close")
        self.assertIn("opening 0.450, target 0.000", str(grip))
        self.assertIn("effort None, holding True (opening only)", str(grip))
