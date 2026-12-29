"""Qt, recorded frames and temporary conversations only. No device, policy or planner."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch


class ConversationUI(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua import gui
        from x1_rua.l0.device import Recording

        self.gui = gui
        self.wait = QTest.qWait
        self.app = gui.W.QApplication.instance() or gui.W.QApplication([])
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.logs = root / "logs"
        self.enterContext(patch.object(gui, "ROOT", root))
        self.enterContext(patch.object(gui, "X1", side_effect=AssertionError("offline only")))
        self.run = self.enterContext(patch.object(gui, "run"))
        self.device = Recording()
        self.device.live = True
        self.device.height = lambda: gui.LIFT_REFERENCE_M
        self.device.physical = SimpleNamespace(held=object(), alerts=list)
        self.device.begin = Mock(side_effect=AssertionError("no control"))
        self.w = gui.Window(auto_connect=False, preload=False)
        self.addCleanup(self.w.close)
        self.w.engines.policy = object()
        self.w.switch(self.device, gui.LIFT_REFERENCE_M)
        self.w.controls(False)
        self.w.show()

    def until(self, check):
        deadline = time.monotonic() + 4
        while not check():
            self.assertLess(time.monotonic(), deadline)
            self.wait(20)

    def put(self, task, turn, **data):
        folder = self.logs / task / f"round_{turn:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "execution.json").write_text(json.dumps(data))
        return folder

    def words(self):
        from x1_rua.execution_panel import Step, Text

        stack = self.w.records.chat.stack
        for i in range(stack.count() - 1):
            item = stack.itemAt(i).widget()
            if item is self.w.records.preparing and item.isHidden():
                continue
            if isinstance(item, Step):
                yield item.prose.text()
            elif isinstance(item, Text):
                yield item.text()
            else:
                yield item.findChild(Text).text()

    def test_chat_home_drafts_focus_and_log_navigation(self):
        w = self.w
        panel = w.records
        self.assertTrue(panel.home.isVisible())
        example = panel.home.findChild(self.gui.W.QPushButton, "suggest")
        example.click()
        self.assertEqual(w.prompt.toPlainText(), example.text())
        self.run.assert_not_called()
        self.assertTrue(w.send_btn.isEnabled())
        w.focus_btn.click()
        self.assertTrue(w.vision.isHidden())
        self.wait(20)
        self.assertEqual(w.talk.width(), 806)
        self.assertTrue(w.pause.isVisible())
        w.focus_btn.click()
        self.assertTrue(w.vision.isVisible())
        panel.show_raw(True)
        self.assertTrue(w.back.isVisible())
        w.back.click()
        self.assertTrue(panel.home.isVisible())
        w.new_btn.click()
        self.assertFalse(w.send_btn.isEnabled())

    def test_split_view_keeps_feedback_and_manual_controls_in_focus_mode(self):
        w = self.w
        w.setStyleSheet(self.gui.STYLE)
        w.resize(970, 650)
        w.show_height(0.362)
        self.wait(20)
        w.splitter.setSizes([1, 969])
        self.wait(20)
        self.assertLess(w.status.mapTo(w, self.gui.C.QPoint()).y(), w.camera_frame.y())
        self.assertGreaterEqual(w.manual.width(), w.manual.minimumSizeHint().width())
        self.assertGreaterEqual(w.pause.width(), w.pause.minimumSizeHint().width())
        sizes = w.splitter.sizes()
        w.status.toggle()
        w.focus_btn.click()
        self.wait(20)
        self.assertEqual(w.size(), self.gui.C.QSize(970, 650))
        self.assertTrue(w.status.isVisible() and w.pause.isVisible() and w.pause.isEnabled())
        self.assertTrue(w.talk.isAncestorOf(w.status))
        w.focus_btn.click()
        self.wait(20)
        self.assertEqual(w.splitter.sizes(), sizes)
        self.assertFalse(w.status.isChecked())
        self.assertTrue(w.vision.isAncestorOf(w.status) and w.vision.isAncestorOf(w.manual))
        self.device.begin.assert_not_called()

    def test_reopen_restores_interleaved_tasks_without_replaying_them(self):
        gui, w = self.gui, self.w
        previous = gui.Conversation(self.logs)
        previous.start_task(self.logs / "first", "找杯子")
        self.put("first", 1, status="completed", tool="python", arguments={"code": "robot.ask('哪只？')"})
        (self.logs / "first/task.log").write_text("第一轮模型决策\n")
        previous.user("红色的", 2, question="哪只？")
        previous.user("只看", 2)
        self.put(
            "first", 2, status="completed", tool="finish", arguments={"status": "done", "summary": "在左边"}
        )
        previous.end_task("在左边", "done")
        previous.start_task(self.logs / "next", "再找一只")
        previous.user("停", 2)
        previous.end_task("已暂停", "cancelled")
        previous.close()

        w.records.say("另一个会话")
        w.prompt.keep("另一个会话")
        w.prompt.setPlainText("未发送")
        w.records.log("旧记录")
        held = self.device.physical.held
        # Accept the first row as soon as the asynchronous picker lists it.
        selection = gui.C.QTimer(w, interval=20)
        deadline = time.monotonic() + 4

        def select():
            picker = self.app.activeModalWidget()
            if time.monotonic() >= deadline:
                picker.reject()
            elif picker.items.isEnabled() and picker.items.topLevelItemCount():
                picker.items.setCurrentItem(picker.items.topLevelItem(0))
                picker.open_btn.click()

        selection.timeout.connect(select)
        selection.start()
        w.history_btn.click()
        selection.stop()
        self.assertEqual(w.conversation.id, previous.id)
        self.assertEqual(w.prompt.sent, ["找杯子", "红色的", "只看", "再找一只", "停"])
        self.assertEqual(w.prompt.toPlainText(), "")
        self.assertEqual(w.records.toPlainText(), "第一轮模型决策")
        self.assertEqual(
            list(self.words()),
            ["找杯子", "", "哪只？", "红色的", "只看", "在左边", "再找一只", "停", "已暂停"],
        )
        w.new_btn.click()
        self.assertNotEqual(w.conversation.id, previous.id)
        self.assertFalse(w.conversation.tasks() or w.prompt.sent or list(self.words()))
        self.assertFalse(w.records.toPlainText())
        self.assertIs(self.device.physical.held, held)
        self.device.begin.assert_not_called()
        self.run.assert_not_called()

    def test_finish_is_not_a_switch_and_busy_work_cannot_switch(self):
        w = self.w
        chat = w.conversation
        ready = Event()
        self.addCleanup(ready.set)

        def task(device, instruction, *args, on_session, conversation, **kwargs):
            directory = self.logs / instruction
            conversation.start_task(directory, instruction)
            on_session(directory)
            ready.wait(2)
            self.put(
                instruction,
                1,
                status="completed",
                tool="finish",
                arguments={"status": "done", "summary": "收到"},
            )
            conversation.end_task("收到", "done")
            return "收到"

        self.run.side_effect = task
        for instruction in ("指令一", "指令二"):
            ready.clear()
            w.prompt.setPlainText(instruction)
            w.submit_text()
            self.until(lambda expected=instruction: w.records.folder == self.logs / expected)
            self.assertFalse(w.new_btn.isEnabled() or w.history_btn.isEnabled())
            w.new_conversation()
            self.assertIs(w.conversation, chat)
            ready.set()
            self.until(lambda: not w.busy)
            self.assertTrue(w.new_btn.isEnabled() and w.history_btn.isEnabled())
            self.assertIs(self.run.call_args.kwargs["conversation"], chat)
        self.assertEqual([t["instruction"] for t in chat.tasks()], ["指令一", "指令二"])
        self.assertEqual(list(self.words()).count("收到"), 2)
        self.assertNotIn("已结束", self.words())
        w.controls(True)  # manual operation
        w.new_btn.click()
        w.done("就绪")
        self.assertIs(w.conversation, chat)

    def test_inline_question_is_not_repeated_when_the_prose_already_asks(self):
        from x1_rua.execution_panel import _spoken

        question = "还想听什么？"
        call = {"name": "ask", "arguments": {"question": question}, "status": "completed"}
        for prose, expected in (
            ("", question),
            ("讲完了。还想听什么？", "讲完了。还想听什么？"),
            ("讲完了。\n\n想再了解哪方面？", "讲完了。\n\n想再了解哪方面？"),
            ("壶先提离桌面。", "壶先提离桌面。\n\n" + question),
        ):
            row = {
                "output": [{"name": "text", "body": prose}, {"name": "ask", "body": json.dumps(call["arguments"])}],
                "status": "completed", "tool_calls": [call],
            }
            self.assertEqual(_spoken(row), (expected, [], True))

    def test_multiple_results_and_skipped_finish(self):
        calls = [
            {
                "name": "skill",
                "arguments": {"names": ["pour"]},
                "status": "completed",
                "feedback": "已读 Skill · pour",
            },
            {"name": "python", "arguments": {"code": "raise ValueError()"}, "status": "tool_error", "feedback": "执行出错"},
            {"name": "finish", "arguments": {"status": "done", "summary": "不应出现"}, "status": "skipped"},
        ]
        path = self.put("test", 1, status="tool_error", tool_calls=calls)
        output = [
            {"function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}
            for call in calls
        ]
        (path / "response.json").write_text(json.dumps({"choices": [{"message": {"tool_calls": output}}]}))
        successful = {
            "name": "finish",
            "arguments": {"status": "done", "summary": "已处理"},
            "status": "completed",
        }
        self.put("test", 2, status="completed", tool_calls=[calls[0], successful])
        panel = self.w.records
        panel.open_session(self.logs / "test")
        self.until(lambda: 2 in panel.chat.messages)
        first, second = panel.chat.messages.values()
        self.assertEqual(first.title.text(), "读取技能手册")
        self.assertEqual(first.feedback.text(), "已读 Skill · pour")
        self.assertEqual(first.extra[0].title.text(), "执行代码")
        self.assertIn("执行出错", first.extra[0].error.text())
        self.assertIn("未执行", first.extra[1].error.text())
        self.assertEqual(first.prose.text(), "")
        self.assertEqual(second.title.text(), "读取技能手册")
        self.assertEqual(second.prose.text(), "已处理")
        self.assertFalse(second.extra)

    def test_warning_survives_new_conversation_but_not_disconnection(self):
        w = self.w
        report = self.device.physical.notify
        report("持物告警")
        self.device.physical.alerts = lambda: ["持物告警"]
        w.new_btn.click()
        report("持物分析")
        self.assertEqual(list(self.words()), ["持物告警", "持物分析"])
        w.switch(None, None)
        report("旧连接")
        self.assertNotIn("旧连接", self.words())
        self.run.assert_not_called()
        self.device.begin.assert_not_called()
        self.device.close()

    def test_two_python_calls_keep_their_own_actions_and_tokens_count_once(self):
        calls = [
            {
                "name": "python",
                "arguments": {"code": "# 确认双手是否空闲\nrobot.state()"},
                "status": "completed",
                "statements": ["S1"],
                "feedback": "正常",
            },
            {
                "name": "python",
                "arguments": {"code": "# 找桌上的杯子\nrobot.find('杯子')"},
                "status": "completed",
                "statements": ["S2"],
                "feedback": "已找到",
            },
        ]
        actions = [{"name": "state", "statement_id": "S1"}, {"name": "find", "statement_id": "S2"}]
        self.put(
            "run", 1, status="completed", actions=actions, tool_calls=calls, usage={"total_tokens": 91}
        )
        panel = self.w.records
        panel.open_session(self.logs / "run")
        self.until(lambda: 1 in panel.chat.messages)
        first = panel.chat.messages[1]
        self.assertEqual(first.title.text(), "确认双手是否空闲")
        self.assertEqual(first.extra[0].title.text(), "找桌上的杯子")
        self.assertEqual(first.extra[0].feedback.text(), "已找到")
        self.assertEqual(panel.tokens, 91)
