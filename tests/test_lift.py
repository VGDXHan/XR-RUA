"""No hardware access. Use SDK message types with a fake lift service."""

import os
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from x1_rua.config import LIFT_REFERENCE_M
from x1_rua.l0.device import X1, Paused, Recording


class LiftTests(unittest.TestCase):
    def setUp(self):
        self.cancel = threading.Event()
        self.heights = []
        self.x = object.__new__(X1)
        self.x.begin = Mock()
        self.x.end = Mock()
        self.x.height = Mock(return_value=0.780)
        self.x.activate = Mock()
        self.x.state = Mock()
        self.x.lift = Mock()
        self.x.lift.set_lift_position.return_value = SimpleNamespace(is_success=True)

    def move(self):
        try:
            return self.x.move_lift_to_reference(self.cancel, self.heights.append)
        finally:
            self.x.end.assert_called_once()
            self.x.begin.assert_called_once_with(self.cancel)

    @property
    def targets(self):
        return [c.args[0].position for c in self.x.lift.set_lift_position.call_args_list]

    def test_in_position_avoids_sdk_activation(self):
        self.x.height.return_value = 0.305
        self.assertIn("未发送", self.move())
        self.x.activate.assert_not_called()
        self.assertFalse(self.targets)

    def test_requires_three_consecutive_readings(self):
        positions = [0.304, 0.304, 0.316, 0.305, 0.304, 0.304]
        self.x.lift.get_lift_position.side_effect = [SimpleNamespace(position=p) for p in positions]
        self.assertIn("已回到使用高度", self.move())
        self.assertEqual(self.heights, [0.780] + positions)
        self.assertEqual(self.targets, [LIFT_REFERENCE_M])

    def test_pause_after_command_holds_latest_height(self):
        self.x.lift.set_lift_position.side_effect = lambda *a, **kw: (
            self.cancel.set() or SimpleNamespace(is_success=True)
        )
        self.x.lift.get_lift_position.return_value = SimpleNamespace(position=0.482)
        with self.assertRaises(Paused):
            self.move()
        self.assertEqual(self.targets, [LIFT_REFERENCE_M, 0.482])
        self.assertEqual(self.heights[-1], 0.482)

    def test_pause_before_command(self):
        self.x.activate.side_effect = self.cancel.set
        with self.assertRaises(Paused):
            self.move()
        self.assertEqual(self.targets, [])

    def test_feedback_failure_does_not_retry_destination(self):
        self.x.lift.get_lift_position.side_effect = [
            TimeoutError("no feedback"),
            SimpleNamespace(position=0.534),
        ]
        with self.assertRaises(TimeoutError):
            self.move()
        self.assertEqual(self.targets, [LIFT_REFERENCE_M, 0.534])


class LiftGuiTests(unittest.TestCase):
    def test_manual_lift_only_when_connected_and_idle(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua.gui import Qt, W, Window

        app = W.QApplication.instance() or W.QApplication([])
        win = Window(preload=False, auto_connect=False)
        win.show()
        try:
            self.assertFalse(win.lift_reference_btn.isEnabled())
            fake = Recording()
            fake.live = True
            fake.move_lift_to_reference = Mock()
            win.switch(fake, 0.780)
            win.done("就绪")
            btn = win.lift_reference_btn
            self.assertTrue(btn.isEnabled())
            self.assertTrue(btn.isVisible())
            win.show_height(0.304)
            self.assertFalse(btn.isVisible())
            win.show_height(0.780)
            with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No) as confirm:
                btn.click()
                self.assertIn("0.304 m", confirm.call_args.args[2])
                self.assertEqual(confirm.call_args.args[-1], W.QMessageBox.No)
                fake.move_lift_to_reference.assert_not_called()

            def wait_on_lift(cancel, update):
                update(0.501)
                if cancel.wait(2):
                    raise Paused()
                return "超时"

            fake.move_lift_to_reference.side_effect = wait_on_lift
            with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
                btn.click()
                self.assertTrue(win.pause.isEnabled())
                self.assertTrue(win.held())
                self.assertFalse(btn.isEnabled())
                QTest.qWait(60)
                self.assertIn("0.501 m", win.hint.text())
                QTest.keyClick(win, Qt.Key_Escape)
                for _ in range(100):
                    if not win.busy:
                        break
                    QTest.qWait(10)
                self.assertTrue(btn.isEnabled())
                self.assertEqual(win.state.text(), "已暂停")
        finally:
            win.close()
            app.processEvents()
