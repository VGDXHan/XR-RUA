"""Offline only. Exercise real streaming with fake feedback and SDK stubs."""

import csv
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PyQt5.QtTest import QTest

from x1_rua.config import ARMS, GRIPPER_FULL_OPEN
from x1_rua.gripper_calibration import C, Reading, W, Window, save_measurement, stable
from x1_rua.l0.device import X1


class FakeDevice(X1):
    def __init__(self, cancel, *, with_cameras):
        if with_cameras:
            raise AssertionError("camera stream requested")
        self.robot = self.cameras = self.lock = None
        self.goals = dict.fromkeys(ARMS, 0.5)
        self.ops = []
        self.activate = Mock()
        self.feedback = SimpleNamespace(
            read_gripper=lambda arm: self.goals[arm] * GRIPPER_FULL_OPEN,
            read_gripper_frames=lambda arm: [SimpleNamespace(
                position=self.goals[arm] * GRIPPER_FULL_OPEN, effort=-0.02, stamp=time.monotonic_ns()
            )],
            close=Mock(),
        )
        self.grippers = {
            arm: SimpleNamespace(
                get_position=lambda timeout, a=arm: SimpleNamespace(position=self.goals[a] * GRIPPER_FULL_OPEN + 0.001),
                set_position=lambda msg, timeout, a=arm: self.issue(a, msg.position),
            ) for arm in ARMS
        }

    def issue(self, arm, raw):
        self.goals[arm] = raw / GRIPPER_FULL_OPEN
        self.ops.append((arm, self.goals[arm]))
        return SimpleNamespace(is_success=True)


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_RUNTIME_DIR=folder))
        self.confirm = self.enterContext(patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes))
        self.factory = Mock(side_effect=self.make_device)
        self.w = Window(self.factory, Path(folder))
        self.w.show()
        self.addCleanup(self.shutdown)

    def make_device(self, *args, **kwargs):
        self.d = FakeDevice(*args, **kwargs)
        return self.d

    def until(self, condition):
        deadline = time.monotonic() + 4
        while not condition() and time.monotonic() < deadline:
            QTest.qWait(15)
        self.assertTrue(condition(), self.w.status.text())

    def shutdown(self):
        self.w.close()
        self.until(lambda: self.w.session is None)

    def connect(self):
        self.w.connect_btn.click()
        self.until(self.w.ready)
        self.assertEqual(self.d.ops, [])

    def test_no_camera_session(self):
        with patch("x1_rua.l0.device.ROSFeedback") as feedback, patch(
            "x1_rua.l0.device.RosCameras", side_effect=AssertionError
        ), patch.object(X1, "state"):
            X1(with_cameras=False).close()
            feedback.return_value.close.assert_called_once()

    def test_independent_commands_and_csv(self):
        left, right = self.w.panels.values()
        self.factory.assert_not_called()
        self.assertFalse(left.send.isEnabled())
        self.connect()
        self.assertFalse(right.record.isEnabled())
        self.assertEqual(left.raw.text(), "0.76600")
        next(b for b in left.findChildren(W.QPushButton) if b.text() == "0.75").click()
        self.assertEqual(left.goal.value(), 0.75)
        self.confirm.return_value = W.QMessageBox.No
        left.send.click()
        self.assertEqual(self.d.ops, [])
        self.confirm.return_value = W.QMessageBox.Yes
        left.send.click()
        self.assertFalse(right.send.isEnabled())
        self.until(self.w.ready)
        self.assertEqual({a for a, _ in self.d.ops}, {"left"})
        self.assertAlmostEqual(self.d.goals["left"], 0.75)
        self.assertGreater(len(self.d.ops), 10)
        left.goal.setValue(0.1)
        with patch.object(W.QInputDialog, "getText", return_value=("73.16", True)):
            left.record.click()
        self.d.ops.clear()
        right.goal.setValue(0.25)
        right.send.click()
        self.until(self.w.ready)
        self.assertEqual({a for a, _ in self.d.ops}, {"right"})
        self.assertAlmostEqual(self.d.goals["right"], 0.25)
        with patch.object(W.QInputDialog, "getText", return_value=("24.2", True)):
            right.record.click()
        with self.w.path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["arm"] for r in rows], ["left", "right"])
        self.assertEqual([r["command_ratio"] for r in rows], ["0.75", "0.25"])
        self.assertAlmostEqual(float(rows[0]["sdk_position"]), 0.75 * GRIPPER_FULL_OPEN + 0.001)
        self.assertAlmostEqual(float(rows[1]["sdk_ratio"]), 0.25 + 0.001 / GRIPPER_FULL_OPEN)
        self.assertEqual([r["measured_mm"] for r in rows], ["73.16", "24.2"])
        self.assertEqual(self.w.table.rowCount(), 2)

    def test_esc_cancels_ramp_and_releases_control(self):
        self.connect()
        panel = self.w.panels["left"]
        panel.goal.setValue(0)
        panel.send.click()
        self.until(lambda: len(self.d.ops) >= 2)
        QTest.keyClick(self.w, C.Qt.Key_Escape)
        self.until(lambda: self.w.session is None)
        self.assertGreater(self.d.goals["left"], 0)
        self.assertIsNone(self.d.lock)
        self.d.feedback.close.assert_called_once()
        self.assertFalse(panel.send.isEnabled())
        self.assertEqual(panel.raw.text(), "—")

    def test_invalid_sdk_stops_and_clears_values(self):
        self.connect()
        self.d.goals["left"] = float("nan")
        self.until(lambda: self.w.session is None)
        self.assertIn("位置反馈无效", self.w.status.text())
        self.assertFalse(self.w.panels["left"].record.isEnabled())
        self.assertEqual(self.d.ops, [])

    def test_stale_packet_disables_motion_and_recording(self):
        self.connect()
        panel = self.w.panels["right"]
        self.w.sent["right"] = 0.5
        self.w.receive(0, time.monotonic() - 2, self.w.last[1], True)
        self.assertEqual(panel.raw.text(), "—")
        self.assertFalse(panel.send.isEnabled())
        self.assertFalse(panel.record.isEnabled())
        self.assertFalse(self.w.path.exists())

    def test_failed_command_is_not_retried_or_recorded(self):
        self.connect()
        send = Mock(side_effect=TimeoutError("SDK timeout"))
        self.d.grippers["left"].set_position = send
        panel = self.w.panels["left"]
        panel.goal.setValue(1.0)
        panel.send.click()
        self.until(lambda: self.w.session is None)
        send.assert_called_once()
        self.assertIn("SDK timeout", self.w.status.text())
        self.assertIsNone(self.d.lock)
        self.assertFalse(panel.record.isEnabled())

    def test_feedback_and_input_validation(self):
        def history(stamps, positions):
            return [(i * 0.15, dict.fromkeys(ARMS, Reading(p, 0, None, s)))
                    for i, (s, p) in enumerate(zip(stamps, positions, strict=True))]
        self.assertTrue(stable(history(range(4), [1] * 4)))
        self.assertFalse(stable(history([1] * 4, [1] * 4)))
        self.assertFalse(stable(history(range(4), [1, 1, 1, 0.8])))
        for width in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                save_measurement(self.w.path, "left", 1, Reading(1.53, 1.53, None, 0), width)
        self.assertFalse(self.w.path.exists())
