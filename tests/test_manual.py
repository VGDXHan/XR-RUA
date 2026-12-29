"""Exercise manual controls without opening any SDK channels."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import numpy as np

from x1_rua.config import ARMS, LIFT_REFERENCE_M
from x1_rua.l0.device import X1, Paused, Recording
from x1_rua.manual import GRIP_NAMES, delayed_release, home, release_then_home


class Clock:
    def __init__(self):
        self.now = 1.0
        self.cancelled = False

    def monotonic(self):
        return self.now

    def wait(self, delay):
        self.now += max(0, delay)
        return self.cancelled

    def is_set(self):
        return self.cancelled

    def set(self):
        self.cancelled = True


class Sim(X1):
    def __init__(self, clock):
        self.cancel = clock
        self.ops = []
        self.q = {s: np.array([0.6, 0.4, -0.3, 0.1, -0.05, 0.1]) for s in ARMS}
        self.grip = dict.fromkeys(ARMS, 1.0)
        self.height_m = 0.59
        self.begin = Mock(side_effect=self.start_session)
        self.activate = Mock()
        self.end = Mock()
        self.height = lambda: self.height_m
        self.robot = SimpleNamespace(send_joints=self.send)
        self.feedback = SimpleNamespace(read=self.read, read_gripper=lambda s: self.grip[s] * 1.53)
        self.grippers = {
            s: SimpleNamespace(set_position=lambda msg, timeout, s=s: self.set_grip(s, msg.position / 1.53))
            for s in ARMS
        }
        self.lift = SimpleNamespace(
            get_lift_position=lambda timeout: SimpleNamespace(position=self.height_m),
            set_lift_position=self.set_height_mock,
        )

    def start_session(self, cancel, *, constraints=None):
        if constraints is not None:
            self.constraints = constraints
        self.gripper_targets = {}

    def read(self, side):
        return SimpleNamespace(joints=self.q[side].copy(), source_timestamp_ns=round(self.cancel.now * 1e9))

    def send(self, side, q):
        self.ops.append(("arm", side, q.copy()))
        self.q[side] = q.copy()

    def set_grip(self, side, value):
        self.ops.append(("grip", side, value, self.cancel.now))
        self.grip[side] = value
        return SimpleNamespace(is_success=True)

    def set_height_mock(self, msg, timeout):
        self.ops.append(("lift", msg.position))
        self.height_m = msg.position
        return SimpleNamespace(is_success=True)


class ManualTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.d = Sim(self.clock)
        for name in ("x1_rua.manual.time", "x1_rua.l0.device.time"):
            patcher = patch(name, self.clock)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_home(self):
        return home(self.d, self.clock, Mock(), Mock())

    def test_home_sequence(self):
        self.assertIn("Home 完成", self.run_home())
        ops = self.d.ops
        first_grip = next(i for i, op in enumerate(ops) if op[0] == "grip")
        self.assertTrue(all(op[0] == "arm" for op in ops[:first_grip]))
        self.assertTrue(all(op[0] == "grip" for op in ops[first_grip:-1]))
        self.assertEqual(ops[-1], ("lift", LIFT_REFERENCE_M))
        for s in ARMS:
            q = np.stack([op[2] for op in ops if op[:2] == ("arm", s)])
            np.testing.assert_array_equal(q[-1], self.d.home_joints)
            self.assertLessEqual(np.abs(np.diff(q, axis=0)).max() * 30, 0.3)
            targets = [1.0] + [op[2] for op in ops if op[:2] == ("grip", s)]
            self.assertLessEqual(np.abs(np.diff(targets)).max(), 0.150001)
            self.assertEqual(self.d.grip[s], 0)
        self.d.begin.assert_called_once_with(self.clock, constraints=ANY)
        self.d.end.assert_called_once()

    def test_zero_is_not_the_parked_pose(self):
        self.d.q = {s: np.zeros(6) for s in ARMS}
        self.run_home()
        for side in ARMS:
            np.testing.assert_allclose(np.degrees(self.d.q[side]), [0, 2, -4, 2, 0, 0])

    def test_already_home_issues_no_commands(self):
        self.d.height_m = LIFT_REFERENCE_M
        self.d.q = {s: np.array(self.d.home_joints) for s in ARMS}
        self.d.grip = dict.fromkeys(ARMS, 0.0)
        self.run_home()
        self.assertEqual(self.d.ops, [])
        self.d.activate.assert_not_called()

    def test_manual_home_updates_physical_reference_only_after_verification(self):
        self.d.physical = SimpleNamespace(home=Mock(), targets={})
        self.d.set_grip = Mock(return_value=SimpleNamespace(is_success=True))
        with self.assertRaisesRegex(TimeoutError, "闭合"):
            self.run_home()
        self.d.physical.home.assert_not_called()
        self.d.grip = dict.fromkeys(ARMS, 0.0)
        self.run_home()
        self.d.physical.home.assert_called_once_with()

    def test_bad_tracking_does_not_close_or_lift(self):
        self.d.robot.send_joints = Mock()
        with self.assertRaisesRegex(RuntimeError, "跟踪"):
            self.run_home()
        self.assertFalse(self.d.ops)
        self.d.end.assert_called_once()

    def test_held_grip_does_not_lift(self):
        self.d.set_grip = Mock(return_value=SimpleNamespace(is_success=True))
        with self.assertRaisesRegex(TimeoutError, "闭合"):
            self.run_home()
        self.assertEqual(self.d.height_m, 0.59)
        self.d.end.assert_called_once()

    def test_pause_during_homing(self):
        self.d.robot.send_joints = lambda *args: self.clock.set()
        with self.assertRaises(Paused):
            self.run_home()
        self.assertFalse(self.d.ops)
        self.d.end.assert_called_once()

    def test_drift_during_lift_holds_height(self):
        def drift(msg, timeout):
            self.d.q["left"][0] = 0.05
            self.d.height_m = 0.48
            self.d.ops.append(("lift", msg.position))
            return SimpleNamespace(is_success=True)

        self.d.lift.set_lift_position = drift
        with self.assertRaisesRegex(RuntimeError, "偏离"):
            self.run_home()
        self.assertEqual(self.d.ops[-2:], [("lift", LIFT_REFERENCE_M), ("lift", 0.48)])

    def test_release_timing_and_selection(self):
        for choice in GRIP_NAMES:
            with self.subTest(choice=choice):
                d = Sim(self.clock)
                d.grip = dict.fromkeys(ARMS, 0.0)
                countdown = []
                due = self.clock.now + 6
                delayed_release(d, self.clock, choice, countdown.append)
                self.assertEqual(countdown, [6, 5, 4, 3, 2, 1, 0])
                sides = ARMS if choice == "both" else (choice,)
                self.assertEqual(d.ops, [("grip", side, 1.0, due) for side in sides])
                d.end.assert_called_once()

    def run_combined(self, status):
        return release_then_home(self.d, self.clock, "left", Mock(), status, Mock(), Mock())

    def test_release_then_home(self):
        self.d.grip["left"] = 0.0
        stages = []
        start = self.clock.now
        result = self.run_combined(lambda text: stages.append((text, self.clock.now)))
        self.assertIn("Home 完成", result)
        self.assertEqual(self.d.ops[0], ("grip", "left", 1.0, start + 6))
        self.assertEqual(self.d.ops[1][0], "arm")
        self.assertEqual(self.d.ops[-1], ("lift", LIFT_REFERENCE_M))
        self.assertEqual(len(stages), 2)
        self.assertGreaterEqual(stages[0][1], start + 6)
        self.assertAlmostEqual(stages[-1][1] - stages[0][1], 1)
        self.d.begin.assert_called_once_with(self.clock, constraints=ANY)
        self.d.end.assert_called_once()

    def test_cancel_before_auto_home(self):
        with self.assertRaises(Paused):
            self.run_combined(lambda text: self.clock.set())
        self.assertEqual([op[0] for op in self.d.ops], ["grip"])
        self.d.end.assert_called_once()

    def test_unconfirmed_release_skips_home(self):
        self.d.feedback.read_gripper = lambda side: 0.0
        status = Mock()
        with self.assertRaisesRegex(TimeoutError, "未确认"):
            self.run_combined(status)
        status.assert_not_called()
        self.assertEqual([op[0] for op in self.d.ops], ["grip"])
        self.d.end.assert_called_once()

    def test_only_the_arm_measured_open_is_unbound_if_the_other_stays_closed(self):
        opening = set()
        self.d.physical = SimpleNamespace(watch=SimpleNamespace(opening=opening), released=Mock(), targets={})
        self.d.feedback.read_gripper = lambda side: 0.0 if side == "right" else self.d.grip[side] * 1.53
        self.d.grip = dict.fromkeys(ARMS, 0.0)
        with self.assertRaisesRegex(TimeoutError, "未确认"):
            delayed_release(self.d, self.clock, "both", Mock())
        self.d.physical.released.assert_called_once_with({"left"})
        self.assertEqual(opening, set())

    def test_grip_closing_during_delay_skips_home(self):
        with self.assertRaisesRegex(RuntimeError, "未保持张开"):
            self.run_combined(lambda text: self.d.grip.update(left=0.4))
        self.assertEqual([op[0] for op in self.d.ops], ["grip"])
        self.d.end.assert_called_once()

    def test_cancel_release(self):
        with self.assertRaises(Paused):
            delayed_release(self.d, self.clock, "both", lambda n: n == 1 and self.clock.set())
        self.assertFalse(self.d.ops)
        self.d.end.assert_called_once()

    def test_offline(self):
        with self.assertRaises(ValueError):
            home(Recording(), self.clock, Mock(), Mock())
        with self.assertRaises(ValueError):
            delayed_release(Recording(), self.clock, "both", Mock())


class Buttons(unittest.TestCase):
    def test_operator_controls(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua.gui import C, Qt, W, Window

        app = W.QApplication.instance() or W.QApplication([])
        w = Window(preload=False, auto_connect=False)
        w.show()
        try:
            self.assertFalse(w.home_btn.isEnabled() or w.release_btn.isEnabled())
            d = Recording()
            d.live = True
            w.switch(d, 0.59)
            w.done("就绪")
            self.assertTrue(w.home_btn.isEnabled() and w.release_btn.isEnabled())
            with patch("x1_rua.gui.home", return_value="Home 完成") as op:
                with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.No):
                    w.home_btn.click()
                    op.assert_not_called()
                with patch.object(W.QMessageBox, "question", return_value=W.QMessageBox.Yes):
                    w.home_btn.click()
                    QTest.qWait(60)
                    op.assert_called_once()

            def click_option(text):
                dialog = app.activeModalWidget()
                next(b for b in dialog.buttons() if b.text() == text).click()

            defaults = []

            def choose_both(combined):
                dialog = app.activeModalWidget()
                defaults.append(dialog.checkBox().isChecked())
                dialog.checkBox().setChecked(combined)
                click_option("双爪")

            with patch("x1_rua.gui.release_then_home", return_value="Home 完成") as combined, patch(
                "x1_rua.gui.delayed_release", return_value="双爪已张开。"
            ) as single:
                for enabled in (True, False):
                    C.QTimer.singleShot(10, lambda checked=enabled: choose_both(checked))
                    w.release_btn.click()
                    QTest.qWait(60)
                self.assertEqual(defaults, [False, False])
                combined.assert_called_once()
                single.assert_called_once()
                self.assertEqual(combined.call_args.args[2], "both")

            def wait_for_cancel(device, cancel, choice, countdown):
                countdown(6)
                if cancel.wait(1):
                    raise Paused()
                return "timeout"

            with patch("x1_rua.gui.delayed_release", side_effect=wait_for_cancel) as op:
                C.QTimer.singleShot(10, lambda: click_option("取消"))
                w.release_btn.click()
                op.assert_not_called()
                for side, name in GRIP_NAMES.items():
                    C.QTimer.singleShot(10, lambda n=name: click_option(n))
                    w.release_btn.click()
                    QTest.qWait(50)
                    self.assertEqual(op.call_args.args[2], side)
                    self.assertIn(name, w.state.text())
                    self.assertFalse(w.home_btn.isEnabled() or w.release_btn.isEnabled() or not w.held())
                    QTest.keyClick(w, Qt.Key_Escape)
                    QTest.qWait(60)
                    self.assertEqual(w.state.text(), "已暂停")
                    self.assertTrue(w.release_btn.isEnabled())
        finally:
            w.close()
            app.processEvents()

    def test_escape_always_available(self):
        import threading

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua.gui import C, Qt, W, Window

        app = W.QApplication.instance() or W.QApplication([])
        self.enterContext(patch("x1_rua.gui.configured_key", return_value="test-key"))
        w = Window(auto_connect=False)
        w.show()
        try:
            self.assertTrue(w.pause.isEnabled())
            w.prompt.setFocus()
            QTest.keyClick(w.prompt, Qt.Key_Escape)
            self.assertEqual(w.state.text(), "已暂停")
            self.assertTrue(w.pause.isEnabled())
            d = Recording()
            d.live = True
            d.height = Mock(return_value=LIFT_REFERENCE_M)
            d.close = Mock()
            started = threading.Event()
            release = threading.Event()

            def connect(cancel):
                started.set()
                release.wait(1)
                return d

            with patch("x1_rua.gui.X1", side_effect=connect):
                w.connect_btn.click()
                self.assertTrue(started.wait(1))
                self.assertTrue(w.pause.isEnabled())
                QTest.keyClick(w.records, Qt.Key_Escape)
                self.assertTrue(w.cancel.is_set())
                self.assertTrue(w.pause.isEnabled())
                w.pause.click()
                self.assertEqual(w.state.text(), "暂停中")
                release.set()
                # Drain the cancelled connection before injecting the next device.
                for _ in range(100):
                    if not w.busy:
                        break
                    QTest.qWait(10)
                self.assertFalse(w.busy)
                self.assertIsNone(w.device)
                d.close.assert_called_once()
                d.height.assert_not_called()

            w.switch(d, 0.59)
            w.done("就绪")

            def slow_height():
                w.cancel.wait(1)
                return 0.59

            with patch("x1_rua.gui.run") as run_model:
                d.height.side_effect = slow_height
                w.prompt.setPlainText("倒酒")
                QTest.keyClick(w.prompt, Qt.Key_Return)
                QTest.qWait(50)
                QTest.keyClick(w, Qt.Key_Escape)
                QTest.qWait(80)
                self.assertEqual(w.state.text(), "已暂停")
                run_model.assert_not_called()

                d.height.side_effect = None
                d.height.return_value = 0.59

                def reject():
                    if app.activeModalWidget():
                        QTest.keyClick(app.activeModalWidget(), Qt.Key_Escape)
                    elif w.busy:
                        C.QTimer.singleShot(10, reject)

                C.QTimer.singleShot(10, reject)
                w.prompt.setPlainText("倒酒")
                QTest.keyClick(w.prompt, Qt.Key_Return)
                QTest.qWait(100)
                run_model.assert_not_called()
                self.assertTrue(w.pause.isEnabled())
                self.assertFalse(w.busy)

                d.height.return_value = LIFT_REFERENCE_M
                run_model.side_effect = lambda *args, **kwargs: args[2].wait(1) or "结束"
                w.prompt.setPlainText("倒酒")
                QTest.keyClick(w.prompt, Qt.Key_Return)
                # confirm_height is a blocking queued Qt signal. Wait for its delivery and worker resume.
                for _ in range(80):
                    if run_model.called:
                        break
                    QTest.qWait(10)
                run_model.assert_called_once()
                self.assertFalse(w.cancel.is_set())
                QTest.keyClick(w.prompt, Qt.Key_Escape)
                QTest.qWait(80)
                self.assertEqual(w.state.text(), "已暂停")
                self.assertTrue(w.pause.isEnabled())
        finally:
            w.close()
            app.processEvents()
