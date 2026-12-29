"""Offline transcript and live/archive handoff with temporary, image-free session records."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua.execution_panel import ExecutionPanel, W

        self.app = W.QApplication.instance() or W.QApplication([])
        self.wait = QTest.qWait
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.panel = ExecutionPanel()
        self.addCleanup(self.panel.close)
        self.addCleanup(self.panel.shutdown)
        self.panel.resize(450, 360)
        self.panel.show()

    def said(self, panel=None):
        """Every line standing in the conversation."""
        from x1_rua.execution_panel import W

        return [i.text() for i in (panel or self.panel).chat.findChildren(W.QLabel) if i.text()]

    def until(self, check):
        deadline = time.monotonic() + 4
        while not check():
            self.assertLess(time.monotonic(), deadline)
            self.wait(20)

    def put(self, path, **data):
        file = self.folder / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(data))

    def event(self, event, **fields):
        with (self.folder / "events.jsonl").open("a") as stream:
            print(json.dumps(dict(version=1, turn=1, event=event, **fields)), file=stream)

    def test_persistent_messages_compact_feedback_and_final_error(self):
        panel = self.panel
        panel.log("已连接")
        self.assertEqual(self.said(), [])
        self.put(
            "round_001/progress.json", tool="python", arguments={"code": "p = s.plan_grasp(obj, 'left')"}
        )
        panel.open_session(self.folder)
        self.until(lambda: 1 in panel.chat.messages)
        first = panel.chat.messages[1]
        block = first.blocks[0]
        self.assertFalse(block.isVisible())
        scene = {
            "id": "P5",
            "arm": "left",
            "target": "O1",
            "feasible": False,
            "candidates": [{"reason": "开度不足"}] * 8,
        }
        self.put(
            "round_001/execution.json",
            tool="python",
            arguments={"code": "print(p.snapshot())"},
            status="completed",
            feedback="完整候选" * 1200,
            actions=[{"name": "scene.snapshot", "status": "COMPLETED", "scene": scene}],
        )
        self.until(lambda: first.error.isVisible())
        self.assertIs(first.blocks[0], block)
        self.assertEqual(block.toPlainText(), "print(p.snapshot())")
        self.assertIn("8 项", first.error.text())
        self.assertIn("开度不足", first.error.text())
        self.assertFalse(first.feedback.isVisible())
        first.expand(True)
        self.assertTrue(block.isVisible())
        self.assertFalse(panel.follow.isChecked())
        bar = panel.chat.verticalScrollBar()
        bar.setValue(0)
        self.put(
            "round_002/execution.json",
            status="tool_error",
            tool="python",
            arguments={"code": "robot.gripper('left','open')"},
            error="Traceback\nNotExecuted: 间距不足",
            feedback="NotExecuted: 间距不足",
        )
        self.put("round_003/execution.json", status="cancelled")
        panel.log("第 2 轮 · 逐条日志")
        panel.problem("相机断开")
        panel.finish("已暂停")
        self.until(lambda: not panel.timer.isActive())
        self.assertIn("未下发", panel.chat.messages[2].error.text())
        self.assertNotIn("第 2 轮 · 逐条日志", self.said())
        self.assertIn("第 2 轮 · 逐条日志", panel.toPlainText())
        self.assertIn("相机断开", self.said())
        self.assertIn("已暂停", self.said())
        self.assertEqual(len(panel.chat.messages), 3)
        self.assertEqual(bar.value(), 0)
        panel.follow.click()
        self.wait(40)
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), bar.maximum())
        self.assertIn("已连接", panel.toPlainText())
        panel.problem("相机没有画面")
        self.assertIn("相机没有画面", self.said())
        panel.show_raw(True)
        self.assertTrue(panel.raw.isVisible())
        panel.say("下一句")
        self.assertTrue(panel.chat.isVisible())

    def test_streaming_code_and_empty_results(self):
        from x1_rua.execution_panel import NO_OUTPUT

        self.assertTrue(self.panel.code_visible)
        self.put("round_001/progress.json", tool="python", arguments={"code": "robot.fi"}, streaming=True)
        self.panel.open_session(self.folder)
        self.until(lambda: 1 in self.panel.chat.messages)
        step = self.panel.chat.messages[1]
        self.until(lambda: step.preview.text() == "robot.fi▏")
        self.assertTrue(step.preview.isVisible())
        self.assertTrue(step.generating.isVisible())
        self.panel.show_code(False)
        self.assertTrue(step.preview.isHidden())
        self.put("round_001/progress.json", tool="python", arguments={"code": "robot.find("}, streaming=True)
        self.until(lambda: step.title.text() == "执行代码")
        self.until(lambda: step.preview.text() == "robot.find(▏")
        self.assertTrue(step.preview.isHidden())
        step.expand(True)
        step.expand(False)
        self.assertTrue(step.preview.isHidden())
        self.panel.show_code(True)
        self.assertTrue(step.preview.isVisible())
        code = 'robot.find("cup")'
        self.put("round_001/execution.json", status="completed", tool="python",
                 arguments={"code": code}, feedback=" {} ")
        self.put("round_002/execution.json", status="completed", tool="python",
                 arguments={"code": "robot.wait()"}, feedback=NO_OUTPUT)
        self.until(lambda: 2 in self.panel.chat.messages)
        self.assertEqual(step.preview.text(), code)
        self.assertFalse(step.preview.timer.isActive())
        self.assertFalse(step.generating.isVisible())
        for message in self.panel.chat.messages.values():
            self.assertTrue(message.result.isHidden())
            self.assertTrue(message.preview.isVisible())
        step.expand(True)
        self.assertTrue(step.preview.isHidden())
        self.assertTrue(step.blocks[0].isVisible())
        step.expand(False)
        self.assertTrue(step.preview.isVisible())

    def test_history_bubbles_and_code_controls(self):
        from x1_rua.execution_panel import Bubble, W, _display_rows

        panel = self.panel
        self.put(
            "round_001/execution.json", status="completed", execution_seconds=1.23,
            tool_calls=[{"name": "python", "status": "completed", "arguments": {"code": code}}
                        for code in ("robot.state()", "robot.wait()")],
        )
        self.put("round_002/execution.json", status="completed", tool="finish", arguments={"summary": "已收到"})
        task = {
            "directory": self.folder, "instruction": "状态如何？", "messages": [], "status": "done", "summary": "已收到"
        }
        panel.restore([(task, _display_rows(self.folder, False), "这次的日志")])
        self.wait(20)
        first, last = panel.chat.messages.values()
        user = panel.chat.findChild(Bubble, "bubble")
        self.assertEqual(user.text(), task["instruction"])
        self.assertGreater(user.x(), last.prose.x())
        self.assertEqual(last.prose.text(), task["summary"])
        self.assertFalse(last.speech.findChild(W.QLabel, "illustration").pixmap().isNull())
        self.assertFalse({"执行记录", "模型回复", "X1 Agent"}.intersection(self.said()))
        self.assertIn("2 步", self.said())
        self.assertIn("已完成", self.said())
        self.assertTrue(first.preview.isVisible() and first.extra[0].preview.isVisible())
        action = W.QAction(checkable=True)
        action.setChecked(panel.code_visible)
        action.toggled.connect(panel.show_code)
        panel.code_changed.connect(action.setChecked)
        foot = panel.chat.findChild(W.QFrame, "outcome")
        code = foot.findChild(W.QPushButton, "showCode")
        self.assertEqual(code.text(), "收起代码")
        code.click()
        self.assertFalse(action.isChecked())
        self.assertTrue(first.preview.isHidden() and first.extra[0].preview.isHidden())
        self.assertEqual(code.text(), "显示代码")
        first.head.clicked.emit()
        self.assertTrue(first.blocks[0].isVisible())
        self.assertTrue(first.extra[0].preview.isHidden())
        first.head.clicked.emit()
        self.assertTrue(first.preview.isHidden())
        action.setChecked(True)
        self.assertTrue(first.preview.isVisible() and first.extra[0].preview.isVisible())
        foot.findChild(W.QPushButton, "link").click()
        self.assertTrue(panel.raw.isVisible())
        self.assertEqual(panel.toPlainText(), "这次的日志")

    def test_early_finish_does_not_get_a_success_marker(self):
        from x1_rua.execution_panel import SOFT, W, _display_rows

        args = {"status": "keep_partial", "summary": "需要调整夹爪。"}
        self.put("round_001/execution.json", status="completed", tool="python", arguments={"code": "robot.wait()"})
        self.put("round_002/execution.json", status="completed", tool="finish", arguments=args,
                 tool_calls=[{"name": "finish", "status": "completed", "arguments": args}])
        task = {
            "directory": self.folder, "instruction": "拿起杯子", "messages": [],
            "status": "keep_partial", "summary": "任务未完成 · 需要调整夹爪。",
        }
        self.panel.restore([(task, _display_rows(self.folder, False), "")])
        self.app.processEvents()
        last = self.panel.chat.messages[2]
        self.assertEqual(self.said().count(args["summary"]), 1)
        self.assertFalse(last.head.isVisible())
        self.assertIn("1 步", self.said())
        warning = self.panel.chat.findChild(W.QLabel, "warning")
        self.assertEqual(warning.text(), "任务未完成")
        self.assertEqual(warning.palette().windowText().color().name(), SOFT)
        self.assertNotIn("已完成", self.said())
        self.assertNotIn("提前结束", self.said())

    def test_rejected_finish_keeps_its_error_and_does_not_speak_the_summary(self):
        self.put("round_001/execution.json", status="tool_error", tool="finish",
                 arguments={"status": "done", "summary": "这不是已接受的答案"}, error="未通过验收")
        self.panel.open_session(self.folder)
        self.until(lambda: 1 in self.panel.chat.messages)
        step = self.panel.chat.messages[1]
        self.assertTrue(step.head.isVisible())
        self.assertEqual(step.error.text(), "未通过验收")
        self.assertTrue(step.speech.isHidden())

    def test_post_motion_measurements_toggle_independently_of_code(self):
        from x1_rua.execution_panel import SOFT

        sample = "left: gripper opening 0.425, holding None, gap ~69.3 mm\nright: gripper opening 1.000, holding False"
        problem = "Blocked: 未触及支撑面，未松爪"
        self.put(
            "round_001/execution.json", status="tool_error", tool="python", arguments={"code": "robot.wait()"},
            feedback="执行前的读数\n[异常后双臂实测]\n\n" + sample + "\n" + problem, error=problem,
        )
        panel = self.panel
        panel.open_session(self.folder)
        self.until(lambda: 1 in panel.chat.messages)
        step = panel.chat.messages[1]
        self.assertEqual(step.brief.text(), "执行前的读数")
        self.assertTrue(step.measurements_button.isVisible())
        self.assertTrue(step.measurements.isHidden())
        step.measurements_button.click()
        self.assertTrue(step.measurements.isVisible())
        self.assertEqual(step.measurements.text(), sample)
        self.assertTrue(step.detail.isHidden())
        step.expand(True)
        self.assertTrue(step.measurements.isVisible())
        step.measurements_button.click()
        self.assertTrue(step.measurements.isHidden())
        self.assertTrue(step.detail.isVisible())
        self.assertTrue(step.error.isVisible())
        self.assertIn("未松爪", step.error.text())
        for item in (step.error, step.blocked):
            self.assertEqual(item.palette().windowText().color().name(), SOFT)

    def test_batch_measurements_stay_with_the_failed_call_in_history(self):
        from x1_rua.execution_panel import _display_rows

        sample = "left: holding True\nright: holding False"
        problem = "Blocked: 规划期间状态改变"
        calls = [
            {"name": "python", "arguments": {"code": "print(1)"}, "status": "completed", "feedback": "1"},
            {"name": "python", "arguments": {"code": "robot.wait()"}, "status": "tool_error", "feedback": problem},
            {"name": "python", "arguments": {"code": "print(2)"}, "status": "skipped"},
        ]
        self.put("round_001/execution.json", status="tool_error", tool_calls=calls, error=problem,
                 feedback="1\n[异常后双臂实测]\n" + sample + "\n" + problem)
        panel = self.panel
        panel.show_measurements(True)
        task = {
            "directory": self.folder, "instruction": "等一下", "messages": [], "status": "cancelled", "summary": "已暂停"
        }
        panel.restore([(task, _display_rows(self.folder, False), "")])
        self.app.processEvents()
        first = panel.chat.messages[1]
        failed, skipped = first.extra
        self.assertTrue(first.measurements_button.isHidden() and skipped.measurements_button.isHidden())
        self.assertTrue(failed.measurements.isVisible())
        self.assertEqual(failed.measurements.text(), sample)
        self.assertIn("规划期间状态改变", failed.error.text())
        panel.show_measurements(False)
        self.assertTrue(failed.measurements.isHidden())
        self.assertTrue(failed.error.isVisible())

    def test_short_message_fits_after_inheriting_panel_font(self):
        from x1_rua.execution_panel import Bubble

        self.panel.setStyleSheet(self.panel.styleSheet() + "QLabel#bubble { font-size:24px; }")
        self.panel.say("你是谁")
        self.wait(20)
        bubble = self.panel.chat.findChild(Bubble, "bubble")
        self.assertEqual(bubble.document.firstBlock().layout().lineCount(), 1)

    def test_long_identifier_wraps_without_altering_copy(self):
        from x1_rua.execution_panel import Bubble

        text = "long_identifier_" * 8
        self.panel.say(text)
        self.wait(20)
        bubble = self.panel.chat.findChild(Bubble)
        self.assertGreater(bubble.height(), 2 * bubble.fontMetrics().height())
        bubble.setSelection(0, len(text))
        self.assertEqual(bubble.selectedText(), text)

    def test_exact_session_reused_request_and_reset(self):
        panel = self.panel
        self.put("one/round_001/execution.json", status="completed")
        self.put(
            "one/round_001/lookahead/execution.json",
            elapsed_ms=120,
            usage={"total_tokens": 245},
        )
        self.put(
            "one/round_002/execution.json",
            source="round_001/lookahead",
            tool="python",
            arguments={"code": "print(2)"},
            status="completed",
        )
        self.put("two/round_001/execution.json", feedback="另一项任务", status="completed")
        panel.open_session(self.folder / "one")
        self.until(lambda: 2 in panel.chat.messages)
        msg = panel.chat.messages[2]
        self.assertIn("采用提前请求", msg.metrics.text())
        self.assertIn("245 tokens", msg.metrics.text())
        panel.open_session(self.folder / "two")
        self.until(lambda: 1 in panel.chat.messages)
        self.assertEqual(list(panel.chat.messages), [1])
        self.assertIn("另一项任务", panel.chat.messages[1].feedback.text())
        self.assertTrue(msg.isVisible())  # the earlier task stays in the conversation

    def test_first_comment_titles_the_entire_call_live_and_in_history(self):
        from x1_rua.execution_panel import _display_rows

        code = "# 摇匀后倒入杯中\nrobot.wait()\nrobot.shake(a, '摇酒')\nrobot.pour(a, cup)"
        self.put("round_001/progress.json", tool="python", arguments={"code": code}, streaming=True)
        self.event("unit", unit="T1.S2", line=3)
        self.event("rpc", rpc="T1.A2", statement="T1.S2", tool="shake", status="RUNNING")
        self.panel.open_session(self.folder)
        self.until(lambda: 1 in self.panel.chat.messages)
        step = self.panel.chat.messages[1]
        self.assertEqual(step.title.text(), "摇匀后倒入杯中")
        self.assertEqual(step.preview.code, code.split("\n", 1)[1])
        self.assertEqual(step.brief.text(), "")
        self.assertEqual(step.preview.highlighted, {1})
        self.assertEqual(step.blocks[0].highlighted, {1})
        self.assertEqual(step.blocks[0].first_line, 2)
        self.assertEqual(step.blocks[0].toPlainText(), step.preview.code)
        with patch("x1_rua.execution_panel.W.QApplication.clipboard") as clipboard:
            step.copy.click()
            clipboard.return_value.setText.assert_called_once_with(code)
        self.put("round_001/execution.json", tool="python", arguments={"code": code}, status="completed",
                 actions=[{"name": "shake", "operation": "T1 · left 播放 摇酒"}, {"name": "pour"}])
        self.put("round_002/execution.json", tool="python", arguments={"code": "robot.shake(a, routine)"},
                 status="tool_error", actions=[{"name": "shake", "operation": "T2 · left 播放 挥手"}])
        rows = _display_rows(self.folder, False)
        self.assertEqual([row["title"] for row in rows], ["摇匀后倒入杯中", "执行代码"])

    def test_receipt_then_blocked_before_archive_without_print(self):
        code = "# 收回左臂\nrobot.gripper('left','open')\nrobot.goto('left',initial=True)"
        self.put("round_001/progress.json", tool="python", arguments={"code": code}, streaming=True)
        self.event("unit", unit="S1", line=2)
        self.panel.open_session(self.folder)
        self.until(lambda: 1 in self.panel.chat.messages)
        step = self.panel.chat.messages[1]
        self.assertEqual(step.preview.highlighted, {0})
        self.assertTrue(step.result.isHidden())
        grip = "Grip left: opening 0.991, target 1.000, effort +0.06105, holding False  97 steps"
        self.event("rpc", rpc="A1", statement="S1", tool="gripper", status="COMPLETED", receipt={"result": grip})
        self.event("unit_end", unit="S1", error="")
        self.event("unit", unit="S2", line=3)
        self.until(lambda: step.preview.highlighted == {1})
        self.assertEqual(step.brief.text(), "左爪开度 0.991，未持物")
        step.expand(True)
        self.assertEqual(step.blocks[0].highlighted, {1})
        self.assertTrue(step.feedback.isVisible())
        problem = "水瓶 / left_arm_gripper_left_link 碰撞，调整目标或姿态"
        self.event("rpc", rpc="A2", statement="S2", tool="goto", status="INTERRUPTED",
                   receipt={"kind": "Blocked", "reason": problem})
        self.event("unit_end", unit="S2", error="Blocked: " + problem)
        self.until(lambda: step.error.text() == problem)
        self.assertFalse(step.blocks[0].highlighted)
        self.assertEqual(step.feedback.text(), "左爪开度 0.991，未持物")
        self.assertLess(step.detail.y(), step.result.y())
        self.put("round_001/execution.json", tool="python", arguments={"code": code}, status="tool_error",
                 actions=[{"name": "gripper", "result": grip}, {"name": "goto", "reason": problem}],
                 feedback="Blocked: " + problem, error="Traceback\nBlocked: " + problem)
        self.until(lambda: step.blocked.isVisible())
        step.expand(False)
        self.assertEqual(step.brief.text(), "左爪开度 0.991，未持物")
        self.assertEqual(step.error.text(), problem)
        self.assertFalse(step.preview.highlighted)

    def test_live_calls_keep_lines_and_async_receipts_in_their_own_blocks(self):
        from x1_rua.execution_panel import _display_rows

        calls = [{"name": "python", "arguments": {"code": f"robot.goto('{side}', initial=True, wait=False)"}}
                 for side in ("left", "right")]
        self.put("round_001/progress.json", tool_calls=calls)
        for i in range(2):
            self.event("unit", unit=f"S{i}", line=1, call_index=i)
            self.event("rpc", rpc=f"A{i}", statement=f"S{i}", tool="goto", status="COMPLETED",
                       receipt={"submitted": True, "ticket": i})
            self.event("unit_end", unit=f"S{i}", error="")
            self.event("motion_ticket", rpc=f"A{i}", status="RUNNING")
        self.panel.chat.sync(_display_rows(self.folder, True))
        first = self.panel.chat.messages[1]
        second = first.extra[0]
        self.assertEqual(first.preview.highlighted, {0})
        self.assertEqual(second.preview.highlighted, {0})
        self.event("motion_ticket", rpc="A1", status="COMPLETED", result="{'err_mm': 1.23}")
        self.panel.chat.sync(_display_rows(self.folder, True))
        self.assertEqual(first.preview.highlighted, {0})
        self.assertFalse(first.feedback.text())
        self.assertFalse(second.preview.highlighted)
        self.assertEqual(second.feedback.text(), "误差 1.2 mm")

    def test_nested_calls_highlight_the_call_site_and_append_in_return_order(self):
        from x1_rua.execution_panel import _display_rows

        code = "for arm in ('left', 'right'):\n    robot.goto(arm, initial=True, wait=False)"
        self.put("round_001/progress.json", tool="python", arguments={"code": code})
        self.event("unit", unit="S1", line=1)
        for i in range(2):
            self.event("rpc", rpc=f"A{i}", statement="S1", line=2, tool="goto", status="COMPLETED",
                       receipt={"submitted": True, "ticket": i})
            self.event("motion_ticket", rpc=f"A{i}", status="RUNNING")
        self.panel.chat.sync(_display_rows(self.folder, True))
        step = self.panel.chat.messages[1]
        self.assertEqual(step.preview.highlighted, {1})
        self.event("unit_end", unit="S1", error="")
        self.event("motion_ticket", rpc="A1", status="COMPLETED", result="右臂已归位")
        self.panel.chat.sync(_display_rows(self.folder, True))
        self.assertEqual(step.feedback.text(), "右臂已归位")
        self.assertEqual(step.preview.highlighted, {1})
        self.event("motion_ticket", rpc="A0", status="COMPLETED", result="左臂已归位")
        self.panel.chat.sync(_display_rows(self.folder, True))
        self.assertFalse(step.preview.highlighted)
        self.assertEqual(step.feedback.text(), "右臂已归位\n左臂已归位")

    def test_missing_or_empty_title_preserves_code_and_later_comments(self):
        from x1_rua.sim.workbench import code_block, tool_title

        for code in ("robot.motion_status()", "#   \nrobot.wait()", "x = 1\n# 说明", "\n# 第二行"):
            self.assertEqual(tool_title("python", {}, code), "执行代码")
            self.assertEqual(code_block(code), ("", code))
        self.assertEqual(code_block("# 定位并抓取\r\n# 检查夹爪\nx=1"), ("定位并抓取", "# 检查夹爪\nx=1"))
        self.assertEqual(code_block("# 定位并抓"), ("定位并抓", ""))

    def test_the_model_speaks_in_prose_and_its_answer_closes_the_task(self):
        call = {"id": "1", "type": "function"}
        for turn, content, name, args in (
            (1, "先看一下桌面。", "python", {"code": "# 看桌面\nrobot.look('head')"}),
            (2, None, "finish", {"status": "done", "summary": "桌上有一个杯子。"}),
        ):
            fn = {"name": name, "arguments": json.dumps(args)}
            reply = {"role": "assistant", "content": content, "tool_calls": [{**call, "function": fn}]}
            self.put(f"round_{turn:03}/response.json", choices=[{"message": reply}])
            self.put(f"round_{turn:03}/execution.json", status="completed", tool=name, arguments=args)
        self.panel.open_session(self.folder)
        self.until(lambda: 2 in self.panel.chat.messages)
        first, last = (self.panel.chat.messages[i] for i in (1, 2))
        self.assertEqual(first.prose.text(), "先看一下桌面。")
        self.assertEqual(first.title.text(), "看桌面")
        self.assertEqual(first.preview.text(), "robot.look('head')")
        self.assertTrue(first.preview.isVisible())
        self.assertEqual(last.prose.text(), "桌上有一个杯子。")
        self.assertTrue(last.speech.isVisible())
        self.assertFalse(last.head.isVisible())
        self.panel.finish("桌上有一个杯子。")
        self.until(lambda: not self.panel.timer.isActive())
        self.assertEqual(self.said().count("桌上有一个杯子。"), 1)  # the outcome does not repeat the answer
        self.assertNotIn("已结束", self.said())

    def test_finish_without_status_shows_only_the_accepted_summary(self):
        from x1_rua.sim.workbench import tool_title

        args = {"summary": "左手持壶。"}
        fn = {"name": "finish", "arguments": json.dumps(args)}
        reply = {"content": "另一版正文", "tool_calls": [{"type": "function", "id": "1", "function": fn}]}
        self.put("round_001/response.json", choices=[{"message": reply}])
        self.put("round_001/execution.json", status="completed", tool="finish", arguments={**args, "status": "done"})
        self.assertEqual(tool_title("finish", args, ""), "报告完成")
        self.panel.open_session(self.folder)
        self.panel.finish(args["summary"])
        self.until(lambda: not self.panel.timer.isActive())
        self.assertEqual(self.said().count(args["summary"]), 1)
        self.assertNotIn("另一版正文", self.said())
        self.assertFalse(self.panel.chat.messages[1].head.isVisible())

    def test_arrows_bring_back_what_was_sent(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        from x1_rua.execution_panel import Prompt

        prompt = Prompt()
        self.addCleanup(prompt.close)
        prompt.keep("第一句")
        prompt.keep("第二句")
        for key, text in ((Qt.Key_Up, "第二句"), (Qt.Key_Up, "第一句"), (Qt.Key_Down, "第二句"), (Qt.Key_Down, "")):
            QTest.keyClick(prompt, key)
            self.assertEqual(prompt.toPlainText(), text)
        prompt.setPlainText("正在写")
        QTest.keyClick(prompt, Qt.Key_Up)
        self.assertEqual(prompt.toPlainText(), "正在写")

    def test_bad_log_cannot_block_raw_view(self):
        with patch("x1_rua.execution_panel.transcript_rows", side_effect=OSError("unreadable")):
            self.panel.open_session(self.folder)
            self.panel.log("本轮操作")
            self.until(lambda: "对话记录暂不可用，请查看原始日志。" in self.said())
            self.assertIn("本轮操作", self.panel.toPlainText())

    def test_skill_file_call_label(self):
        from x1_rua import execution_panel
        self.assertIn("cup/references/empty.png",
                      execution_panel._gist({"name": "skill", "body": '{"files":["cup/references/empty.png"]}'}))

    def test_a_click_in_the_conversation_leads_to_typing(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        from x1_rua import gui

        w = gui.Window(auto_connect=False, preload=False)
        self.addCleanup(w.close)
        w.show()
        w.activateWindow()
        line = w.records.write("一行可以复制的文字")
        self.wait(20)
        for item in (w.talk, w.state, w.records.chat.viewport(), line):
            w.home_btn.window().setFocus()
            QTest.mouseClick(item, Qt.LeftButton)
            self.wait(20)
            self.assertIs(w.focusWidget(), w.prompt)
        w.setFocus()
        line.setSelection(0, 3)
        w.focus_prompt(line)
        self.assertIsNot(w.focusWidget(), w.prompt)

    def test_the_text_box_takes_multiple_remarks_while_a_task_runs(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest

        from tests.test_rua import FakeDevice
        from x1_rua import gui

        heard = []

        def run(device, instruction, cancel, *args, inbox, **kwargs):
            inbox.on_text = lambda: heard.append("stopped")
            heard.append(instruction)
            for _ in range(2):
                while not inbox.texts:
                    if cancel.wait(0.01):
                        raise gui.Paused()
                heard.extend(inbox.take())
            cancel.wait(5)

        self.enterContext(patch.object(gui, "run", run))
        self.enterContext(patch.object(gui, "log_error"))
        w = gui.Window(auto_connect=False, preload=False)
        self.addCleanup(w.close)
        w.engines.policy = object()
        w.switch(FakeDevice(), 0.304)
        w.device.height = lambda: 0.304
        w.controls(False)
        w.show()
        self.assertEqual(w.prompt.toPlainText(), "")
        for blank in ("", "  \n"):
            w.prompt.setPlainText(blank)
            QTest.keyClick(w.prompt, Qt.Key_Return)
            self.assertFalse(w.busy)
        w.prompt.setPlainText("雪克壶的酒倒入带冰杯中")
        QTest.keyClick(w.prompt, Qt.Key_Return)
        self.assertEqual(w.prompt.toPlainText(), "")
        self.assertIn("雪克壶的酒倒入带冰杯中", self.said(w.records))
        self.assertFalse(w.prompt.isReadOnly())
        self.until(lambda: heard)
        QTest.keyClick(w.prompt, Qt.Key_Return)  # nothing written, nothing sent
        w.prompt.setPlainText("换成右手")
        QTest.keyClick(w.prompt, Qt.Key_Return)
        self.assertEqual(w.prompt.toPlainText(), "")
        self.until(lambda: len(heard) == 3)
        w.prompt.setPlainText("左边的")
        QTest.keyClick(w.prompt, Qt.Key_Return)
        self.assertEqual(w.prompt.placeholderText(), "补充一句，回车发送")
        self.until(lambda: len(heard) == 5)
        self.assertEqual(heard, ["雪克壶的酒倒入带冰杯中", "stopped", "换成右手", "stopped", "左边的"])
        w.send_btn.click()
        self.assertTrue(w.held())
        self.until(lambda: not w.busy)
        self.assertEqual(w.prompt.toPlainText(), "")
        self.assertFalse(w.held())
        self.assertFalse(w.prompt.isReadOnly())
        w.device.live = False
        w.prompt.setPlainText("再倒一杯")
        QTest.keyClick(w.prompt, Qt.Key_Return)
        self.assertFalse(w.busy)
        self.assertIn(w.held(), self.said(w.records))
        self.assertEqual(w.prompt.toPlainText(), "再倒一杯")
