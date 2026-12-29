"""Replay synthetic ROS lines in memory without starting SSH or the SDK."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.kernel.host import Kernel

from tests.test_manual import Clock
from x1_rua.l0.device import X1
from x1_rua.l0.teleop.robot import FeedbackUnavailable
from x1_rua.l0.teleop.ros_feedback import ROSFeedback
from x1_rua.l1.robot import Robot


class EffortTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.enterContext(patch("x1_rua.l0.teleop.ros_feedback.time", self.clock))
        self.enterContext(patch("x1_rua.l1.robot.monotonic", self.clock.monotonic))
        f = self.feedback = ROSFeedback.__new__(ROSFeedback)
        f.lock, f.stop = Lock(), Event()
        f.stop.set()
        f.sides = ("left", "right")
        f.max_age_s = 0.5
        f.robot_state_received_at = self.clock.now
        f.error = f.robot_error = ""
        f.read = Mock(return_value=SimpleNamespace(joints=np.zeros(6)))
        d = X1.__new__(X1)
        d.feedback, d.cameras, d.execute = f, None, Mock(return_value=1)
        self.emit(1, side="right", effort=[1.961])
        self.emit(1)
        self.robot = Robot(d, "test", self.clock, None, Mock(), Mock())

    def emit(self, tick, ratio=0.4, effort=(-0.39,), side="left"):
        line = {
            "gripper_side": side,
            "names": [side + "_arm_gripper"],
            "position": [ratio * 1.53],
            "stamp": tick * 50_000_000,
            "effort": effort,
        }
        self.feedback.process = SimpleNamespace(stdout=[json.dumps(line)])
        self.feedback._run()
        self.assertFalse(self.feedback.error)

    def test_distinct_frames_and_control_change(self):
        self.assertEqual(self.robot.device.state().shape, (14,))
        self.assertAlmostEqual(self.feedback.read_gripper("left"), 0.4 * 1.53)
        for tick in (1, 2, 2, 1):
            self.emit(tick)
            self.assertIsNone(self.robot.state().left.holding)
        self.emit(3)
        state = self.robot.state()
        self.assertTrue(state.left.holding)
        self.assertEqual(state.left.effort, -0.39)
        self.assertEqual(state.right.effort, 1.961)
        self.assertIn("effort -0.39, holding True", str(state))
        self.clock.now += 0.05
        grip = self.robot.gripper("left", "close")
        self.assertIsNone(grip.holding)
        self.assertEqual(grip.effort, -0.39)
        self.assertIn("effort -0.39, holding None", str(grip))
        for tick in (4, 5, 6):
            self.emit(tick)
        self.assertTrue(self.robot.state().left.holding)
        self.assertIsNone(self.robot.gripper("left", "open").holding)

    def test_threshold_direction_and_stops(self):
        self.emit(2)
        for tick, (ratio, effort) in enumerate(
            [
                (0.4, -0.3),
                (0.4, 1.961),
                (0.05, -0.39),
                (1, -0.39),
                (0.3, -0.4),
                (0.3, -0.4),
                (0.4, -0.4),
            ],
            3,
        ):
            self.emit(tick, ratio, [effort])
            self.assertIsNot(self.robot.state().left.holding, True)

    def test_threshold_is_signed_strict_and_per_arm(self):
        for tick in (2, 3, 4):
            self.emit(tick, effort=[-0.3])
            self.emit(tick, effort=[-0.301], side="right")
        self.assertIs(self.robot.state().left.holding, False)
        self.assertIs(self.robot.state().right.holding, True)
        self.emit(5, effort=[-0.6])
        self.assertIsNone(self.robot.state().left.holding)
        for tick in (5, 6, 7):
            self.emit(tick, effort=[1.961], side="right")
        self.assertIs(self.robot.state().right.holding, False)

    def test_effort_reaches_model_kernel(self):
        for tick in (2, 3):
            self.emit(tick)
        with tempfile.TemporaryDirectory() as root:
            kernel = Kernel(
                Path(root) / "cells",
                self.robot.dispatch,
                proxy="rua_harness.benches.robotwin.proxy",
            )
            try:
                kernel.start()
                cell = kernel.run(
                    "s = robot.state()\nprint(s.left.effort, s.left.holding, s.right.effort)\n"
                    "help(robot.state)"
                )
                self.assertFalse(cell.error)
                self.assertIn("-0.39 True 1.961", cell.output)
                self.assertIn(".effort", cell.output)
            finally:
                kernel.close()

    def test_missing_invalid_and_stale(self):
        for tick, raw in enumerate(([], None, [True], [float("nan")], [float("inf")], [1, 2]), 2):
            self.emit(tick, effort=raw)
            arm = self.robot.state().left
            self.assertIsNone(arm.effort)
            self.assertIsNone(arm.holding)
            self.assertIn("opening only", str(arm))
        self.emit(8)
        self.emit(9)
        self.emit(14)
        self.assertIsNone(self.robot.state().left.holding)
        self.clock.now += 0.6
        self.feedback.robot_state_received_at = self.clock.now
        with self.assertRaises(FeedbackUnavailable):
            self.robot.state()
