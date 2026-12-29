"""Task-local checks with real motion planning and recorded observations only."""

import unittest
from threading import Event
from unittest.mock import Mock

from tests.test_rua import FakeDevice
from x1_rua.constraints.base import Constraint
from x1_rua.constraints.manager import ConstraintManager
from x1_rua.l1.robot import Robot, holding
from x1_rua.tasks.cocktail import Cocktail
from x1_rua.tasks.cocktail.constraints import ShakeReadiness


class CocktailChecks(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.robot = Robot(self.device, "test", Event(), None, Mock(), Mock())
        self.task = Cocktail("test", self.robot)

    def test_exact_opening_boundary_on_shake_request(self):
        for left, right in ((0.90, 0.4), (0.4, 0.90), (1.0, 0.0), (0.1, float("nan"))):
            with self.subTest(left=left, right=right):
                self.device.initial[[6, 13]] = left, right
                self.assertEqual(self.task.handoff("", self.robot), ("", False))
                with self.assertRaisesRegex(ValueError, "夹爪开度未通过检查"):
                    self.task.shake()
                self.assertFalse(self.task.shake.completed)
                self.assertFalse(self.device.calls)

        # A gap check does not certify an object. Even fully shut fingers pass it.
        self.device.initial[[6, 13]] = 0.0, 0.0
        self.assertIsNone(self.task.shake.check())
        self.device.initial[[6, 13]] = 0.8999, 0.63
        self.robot.goals.update(left=1.0, right=0.63)
        self.assertIsNone(self.robot.state().right.holding)
        self.assertEqual(self.task.handoff("", self.robot), ("", False))
        self.task.shake.prepare()
        self.robot.records.turn += 1
        self.task.shake()
        self.assertEqual(len(self.device.calls), 2)
        self.assertTrue(all(set(paths) == {"left"} for paths, _ in self.device.calls))
        self.assertTrue(all(grips is None for _, grips in self.device.calls))
        self.assertEqual(self.task.handoff("", self.robot), ("", False))
        self.assertEqual(self.task.shake(), "摇酒已完成，无需重复执行。")
        self.assertEqual(len(self.device.calls), 2)
        self.assertIsNone(Cocktail("next", self.robot).shake.check())

    def test_injected_rules_do_not_leak(self):
        self.device.initial[[6, 13]] = 0.70, 0.55
        other = Cocktail("other", self.robot, constraints=(ShakeReadiness(0.60),))
        self.assertEqual(other.shake.check(), "not_ready")
        self.assertIsNone(self.task.shake.check())
        self.assertIsNone(other.constraints.check("another.tool", state=self.robot.state()))
        self.assertIsNone(ConstraintManager().check("task.shake", state=self.robot.state(), completed=True))

    def test_grip_and_lift_do_not_prompt_or_trigger_playback(self):
        self.robot.gripper("left", "close")
        self.robot.gripper("right", 0.75)
        self.assertEqual(self.task.handoff("", self.robot), ("", False))
        move = self.robot.goto("right", by=(0, 0, 0.045))
        self.assertEqual(self.task.handoff(str(move), self.robot), ("", False))
        self.assertFalse(self.robot.vision.pictures)
        self.assertFalse(self.task.shake.completed)

    def test_only_successful_playback_counts(self):
        self.device.initial[[6, 13]] = 0.34, 0.67
        self.task.shake.prepare()
        self.robot.records.turn += 1
        self.robot.run_path = Mock(side_effect=[RuntimeError("failed"), 3])
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.task.shake()
        self.assertFalse(self.task.shake.completed)
        self.task.shake.prepare()
        self.robot.records.turn += 1
        self.task.shake()
        self.assertTrue(self.task.shake.completed)

    def test_numeric_gap_alone_does_not_imply_a_grasp(self):
        self.assertIsNone(holding(0.6, 0.6))
        self.assertTrue(holding(0.55, 0.65))
        self.assertTrue(holding(0.0, 0.4))
        self.assertFalse(holding(0.0, 0.0))
        self.assertFalse(holding(1.0, 1.0))

    def test_invalid_step_is_rejected(self):
        class Overshoot(Constraint):
            def gripper_target(self, arm, previous, target, elapsed_s):
                return target - 0.1

        with self.assertRaises(RuntimeError):
            ConstraintManager((Overshoot(),)).gripper_target("left", 0.8, 0.5, 0.02)
