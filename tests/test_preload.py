"""Model configuration, connection and cancellation with no external I/O."""

import os
import time
import unittest
from threading import Event
from unittest.mock import Mock, patch

from x1_rua.l0.device import Recording
from x1_rua.model import ASTRA, ChatModel


class PreloadTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RUA_MODEL=""))
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from x1_rua.gui import W

        self.app = W.QApplication.instance() or W.QApplication([])
        self.key = self.enterContext(patch("x1_rua.gui.configured_key", return_value="test-key"))
        self.http = self.enterContext(patch("httpx.AsyncClient.post"))
        self.addCleanup(self.http.assert_not_called)
        self.connect = self.enterContext(patch("x1_rua.gui.X1"))
        self.run_task = self.enterContext(patch("x1_rua.gui.run"))
        self.device = Recording()
        self.device.live = True
        self.device.height = Mock(return_value=0.304)
        self.device.close = Mock()
        self.device.begin = Mock()
        self.connect.return_value = self.device

    def open_window(self, **options):
        from x1_rua.gui import Window

        self.w = Window(**options)
        self.w.show()
        self.addCleanup(self.w.close)

    def wait_for(self, predicate):
        from PyQt5.QtTest import QTest

        deadline = time.monotonic() + 3
        while not predicate():
            self.assertLess(time.monotonic(), deadline)
            QTest.qWait(10)

    def test_local_configuration_and_reuse_across_connections(self):
        self.open_window()
        self.wait_for(lambda: not self.w.busy)
        self.assertTrue(self.w.connect_btn.isEnabled() and self.w.pause.isEnabled())
        self.connect.assert_called_once()
        self.device.height.assert_called_once()
        self.device.begin.assert_not_called()
        self.assertTrue(self.w.home_btn.isEnabled())
        self.assertTrue(all(p.pix is not None for p in self.w.panes.values()))
        policy = self.w.engines.policy
        self.assertIsInstance(policy, ChatModel)
        self.assertEqual(policy.model, ASTRA)
        self.assertEqual(self.w.status.devices["GPT"][1], "已配置")
        self.assertNotIn("test-key", self.w.records.toPlainText())
        self.assertFalse(self.w.held())
        self.w.connect_btn.click()
        self.wait_for(lambda: not self.w.busy)
        self.assertIsNone(self.w.device)
        self.assertTrue(self.w.held() and not self.w.home_btn.isEnabled())
        self.assertTrue(all(p.pix is None for p in self.w.panes.values()))
        self.device.close.assert_called_once()
        self.w.connect_btn.click()
        self.wait_for(lambda: not self.w.held())
        self.assertIs(self.w.engines.policy, policy)
        self.assertEqual(self.connect.call_count, 2)
        self.run_task.assert_not_called()

    def test_key_is_masked_and_session_only(self):
        from x1_rua.gui import W

        self.key.return_value = ""
        self.open_window()
        self.wait_for(lambda: not self.w.busy)
        self.assertTrue(self.w.held())
        self.assertTrue(self.w.home_btn.isEnabled() and self.w.key_btn.isEnabled())
        self.assertEqual(self.w.status.devices["GPT"][1], "未配置")
        with patch.object(W.QInputDialog, "getText", return_value=("mock-secret", True)) as enter:
            self.w.key_btn.click()
            self.assertEqual(enter.call_args.args[-1], W.QLineEdit.Password)
            self.assertFalse(self.w.held())
            self.assertNotIn("mock-secret", self.w.records.toPlainText())
            self.w.controls(True)
            self.assertFalse(self.w.key_btn.isEnabled())
            self.w.controls(False)
            enter.return_value = ("", False)
            self.w.key_btn.click()
            self.assertFalse(self.w.held())
            enter.return_value = ("", True)
            self.w.key_btn.click()
            self.assertTrue(self.w.held())
        self.assertIsNone(self.w.engines.policy)
        self.run_task.assert_not_called()

    def test_gpt_uses_the_selected_model_and_key_label(self):
        with patch.dict(os.environ, RUA_MODEL="gpt-6.3-astra"):
            self.open_window(auto_connect=False)
            self.w.show_status()
            self.assertEqual(self.w.engines.policy.model, "gpt-6.3-astra")
            self.assertEqual(self.w.status.devices["GPT"][1], "已配置")
            self.assertIn("OPENAI_API_KEY", self.w.key_btn.toolTip())
            self.assertNotIn("test-key", self.w.records.toPlainText())
            self.connect.assert_not_called()

    def test_switches_models_in_place_and_keeps_provider_keys_separate(self):
        self.key.side_effect = lambda model: "test-openai" if model.startswith("gpt-") else "test-glm"
        with patch.dict(os.environ, RUA_MODEL="gpt-6.3-astra"):
            self.open_window()
            self.wait_for(lambda: not self.w.busy)
            menu = self.w.model_selector
            chat = self.w.conversation
            self.assertEqual([menu.itemData(i) for i in range(menu.count())], ["gpt-6.3-astra", "glm-5.3-flash"])
            self.assertEqual(menu.currentData(), "gpt-6.3-astra")
            self.w.apply_key("session-openai")
            menu.setCurrentIndex(menu.findData("glm-5.3-flash"))
            self.assertEqual(self.w.engines.policy.model, "glm-5.3-flash")
            self.assertEqual(self.w.engines.policy._key, "test-glm")
            self.assertEqual(self.w.status.devices["GLM"][1], "已配置")
            self.w.apply_key("")
            menu.setCurrentIndex(menu.findData("gpt-6.3-astra"))
            self.assertEqual(self.w.engines.policy._key, "session-openai")
            self.assertIn("OPENAI_API_KEY", self.w.key_btn.toolTip())
            menu.setCurrentIndex(menu.findData("glm-5.3-flash"))
            self.assertIsNone(self.w.engines.policy)
            with self.assertRaisesRegex(RuntimeError, "glm-5.3-flash"):
                self.w.engines.require_policy()
            self.assertEqual(os.environ["RUA_MODEL"], "gpt-6.3-astra")
            self.assertIs(self.w.device, self.device)
            self.assertIs(self.w.conversation, chat)
            self.connect.assert_called_once()
            self.run_task.assert_not_called()
            self.w.controls(True)
            self.assertFalse(menu.isEnabled())
            self.w.controls(False)
            self.assertTrue(menu.isEnabled())

    def test_escape_inside_model_menu_only_closes_the_menu(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        self.open_window(auto_connect=False)
        menu = self.w.model_selector
        menu.showPopup()
        self.assertTrue(menu.view().isVisible())
        QTest.keyClick(menu.view(), Qt.Key_Escape)
        self.assertFalse(menu.view().isVisible())
        self.assertFalse(self.w.cancel.is_set())

    def test_model_ready_before_connection_and_manual_retry(self):
        release = Event()
        self.addCleanup(release.set)
        self.enterContext(patch("x1_rua.gui.log_error"))

        def failed(cancel):
            release.wait(3)
            raise RuntimeError("no camera")

        self.connect.side_effect = failed
        self.open_window()
        self.assertTrue(self.w.busy)
        self.assertFalse(self.w.prompt.isReadOnly())
        self.assertTrue(self.w.held())
        self.assertTrue(self.w.pause.isEnabled())
        release.set()
        self.wait_for(lambda: not self.w.busy)
        self.assertIsNone(self.w.device)
        self.assertEqual(self.w.state.text(), "连接失败")
        self.assertEqual(self.w.connect_btn.text(), "重新连接")
        self.assertIn("no camera", self.w.records.toPlainText())
        self.assertTrue(self.w.held() and not self.w.home_btn.isEnabled())
        self.assertTrue(all(p.pix is None for p in self.w.panes.values()))
        self.connect.side_effect = None
        self.w.connect_btn.click()
        self.wait_for(lambda: not self.w.held())
        self.assertIs(self.w.device, self.device)
        self.key.assert_called_once()
        self.run_task.assert_not_called()

    def test_escape_during_startup_releases_device(self):
        release, entered = Event(), Event()
        self.addCleanup(release.set)

        def connecting(cancel):
            entered.set()
            release.wait(3)
            return self.device

        self.connect.side_effect = connecting
        self.open_window()
        self.assertTrue(entered.wait(1))
        self.w.pause.click()
        release.set()
        self.wait_for(lambda: not self.w.busy)
        self.assertIsNone(self.w.device)
        self.device.close.assert_called_once()
        self.device.height.assert_not_called()
        self.assertTrue(self.w.held())
        self.run_task.assert_not_called()

    def test_timeline_and_legacy_logs_can_be_opened_together(self):
        import tempfile
        from pathlib import Path

        from x1_rua.trace_view import TraceView

        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        old = root / "logs/old/round_001"
        old.mkdir(parents=True)
        (old / "request.json").write_text("{}")
        (old / "prompt.txt").write_text("old prompt")
        sim = root / "sim-output/demo"
        session = sim / "logs/new"
        session.mkdir(parents=True)
        (session / "events.jsonl").write_text('{"version":1,"event":"start","seconds":0}')
        (sim / "report.json").write_text('{"success":true}')
        view = TraceView(root / "logs")
        self.addCleanup(view.close)
        self.assertEqual(view.sessions.count(), 2)
        view.sessions.setCurrentIndex(view.sessions.findText("仿真 · demo · new"))
        self.assertIn("仿真验收 · 通过", view.views["events.jsonl"].toPlainText())
        view.sessions.setCurrentIndex(view.sessions.findText("old"))
        self.assertIn("没有时间线", view.views["events.jsonl"].toPlainText())
        self.assertEqual(view.views["prompt.txt"].toPlainText(), "old prompt")

    def test_no_preload_does_not_read_credentials_or_connect(self):
        self.open_window(preload=False, auto_connect=False)
        self.key.assert_not_called()
        self.connect.assert_not_called()
        self.assertIsNone(self.w.engines.policy)
        self.assertTrue(self.w.held())
