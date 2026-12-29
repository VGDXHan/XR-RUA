"""Trace individual SDK position requests on the software device and simulated clock."""

import os
import tempfile
import unittest
from threading import Event
from unittest.mock import patch

import numpy as np

from tests.test_manual import Clock, Sim
from x1_rua.config import HZ
from x1_rua.constraints.manager import ConstraintManager
from x1_rua.constraints.system.gripper_speed import GripperCloseSpeed
from x1_rua.l0.device import X1, Paused


class SpeedTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.d = Sim(self.clock)
        self.enterContext(patch("x1_rua.l0.device.time", self.clock))

    def targets(self, arm):
        return [(op[3], op[2]) for op in self.d.ops if op[:2] == ("grip", arm)]

    def check_close(self, arm, start, target, rate):
        samples = self.targets(arm)
        times, ratios = np.array([start] + samples).T
        self.assertAlmostEqual(ratios[-1], target, places=6)
        self.assertTrue(np.all(np.diff(ratios) <= 0))
        self.assertTrue(np.all(-np.diff(ratios) <= rate * np.minimum(np.diff(times), 1 / HZ) + 1e-6))

    def test_close_and_open_independently_during_motion(self):
        start = self.clock.now
        self.d.grip["left"] = 0.2
        path = np.zeros((45, 6))
        steps = self.d.execute({"right": path}, {"left": 1.0, "right": 0.41})
        self.assertEqual(self.targets("left"), [(start, 1.0)])
        self.check_close("right", (start, 1.0), 0.41, 1.875)
        self.assertEqual(steps, len(path))
        self.assertEqual(sum(op[0] == "arm" for op in self.d.ops), len(path))

    def test_full_close_and_repeated_close_never_relax_a_grasp(self):
        self.d.execute({}, {"right": 0.0})
        self.check_close("right", (1.0, 1.0), 0.0, 1.875)
        self.assertGreaterEqual(self.targets("right")[-1][0] - 1.0, 1 / 1.875)
        self.d.grip["right"] = 0.55  # measured feedback with an object between fingers
        self.d.ops.clear()
        self.d.execute({}, {"right": 0.0})
        self.assertEqual([ratio for _, ratio in self.targets("right")], [0.0])

    def test_tighter_task_cap_can_extend_beyond_default_wait(self):
        self.d.constraints = ConstraintManager((GripperCloseSpeed(0.5),))
        steps = self.d.execute({}, {"left": 0.31, "right": 0.52})
        self.assertGreater(steps, round(0.75 * HZ))
        self.check_close("left", (1.0, 1.0), 0.31, 0.5)
        self.check_close("right", (1.0, 1.0), 0.52, 0.5)
        self.assertLess(self.targets("right")[-1][0], self.targets("left")[-1][0])

    def test_task_cannot_increase_system_speed(self):
        self.d.constraints = ConstraintManager((GripperCloseSpeed(5.0),))
        self.d.command_grippers({"right": 0.0})
        self.check_close("right", (1.0, 1.0), 0.0, 1.875)

    def test_end_removes_task_plugins_and_command_history(self):
        runtime = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_RUNTIME_DIR=runtime))
        device = object.__new__(X1)
        device.robot = None
        device.begin(Event(), constraints=ConstraintManager((GripperCloseSpeed(0.5),)))
        try:
            self.assertAlmostEqual(device.constraints.gripper_target("left", 1, 0, 0.1), 0.95)
            device.gripper_targets["left"] = 0.25
        finally:
            device.end()
        self.assertAlmostEqual(device.constraints.gripper_target("left", 1, 0, 0.1), 0.8125)
        self.assertFalse(device.gripper_targets)

    def test_delayed_rpc_does_not_cause_a_jump(self):
        send = self.d.set_grip

        def slow_send(*args):
            result = send(*args)
            if len(self.d.ops) == 3:
                self.clock.wait(0.18)
            return result

        self.d.set_grip = slow_send
        self.d.execute({}, {"right": 0.3})
        self.check_close("right", (1.0, 1.0), 0.3, 1.875)

    def test_cancel_interrupts_pending_steps(self):
        send = self.d.set_grip

        def cancel(*args):
            self.clock.set()
            return send(*args)

        self.d.set_grip = cancel
        with self.assertRaises(Paused):
            self.d.execute({}, {"left": 0.0, "right": 0.0})
        self.assertEqual(len(self.d.ops), 1)
        self.assertGreater(self.d.ops[0][2], 0)

    def test_monitor_interrupts_pending_steps(self):
        self.d.execute(
            {"left": np.zeros((50, 6))}, {"left": 0.0}, monitor=lambda *args: len(self.targets("left")) >= 3
        )
        self.assertEqual(len(self.targets("left")), 3)
        self.assertGreater(self.d.gripper_targets["left"], 0)

    def test_invalid_feedback_or_target_stops_before_sending(self):
        for rate in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                GripperCloseSpeed(rate)
        with self.assertRaises(ValueError):
            self.d.execute({}, {"right": -0.1})
        self.d.grip["right"] = np.nan
        with self.assertRaisesRegex(RuntimeError, "反馈无效"):
            self.d.execute({}, {"left": 0.0, "right": 0.0})
        self.assertFalse(self.d.ops)
