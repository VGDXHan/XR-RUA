"""Offline conversation tests. No device, engine, model endpoint or simulated robot."""

import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import numpy as np

from x1_rua.conversation import COMPRESS_AT, INPUT_LIMIT, Conversation, estimate_tokens
from x1_rua.model import message


def view(level):
    rgb = np.full((8, 8, 3), level, dtype=np.uint8)
    return message("user", "", [rgb])["content"][1]


class ConversationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.session = self.open()
        self.log = []
        self.req = [message("system", "system"), message("user", "user")]

    def open(self, session_id=None):
        if session_id:
            self.session.store.flush()
        result = Conversation(self.root, session_id)
        self.addCleanup(result.close)
        return result

    def start(self, instruction="原始任务"):
        return self.session.start_task(self.root / "task-directory", instruction)

    def turns(self, start, end):
        for n in range(start, end + 1):
            self.session.record(n, {"content": f"回执{n}。"}, {})

    def budget(self, size, compress, **kwargs):
        with patch("x1_rua.conversation.estimate_tokens", return_value=size):
            return self.session.budget(
                self.req, [], compress, self.log.append, **kwargs
            )

    def test_tasks_local_turns_and_restoration(self):
        c = self.session
        self.assertEqual(Conversation.list_sessions(self.root), [])
        self.assertEqual(self.start("原始任务\n要求"), 1)
        c.skills = ("pour", "shake")
        self.turns(1, 1)
        c.user("只看就行", 2, question="要移动吗？")
        c.user("回答简短些", 2)
        self.turns(2, 2)
        self.assertNotIn("原始任务", c.context())
        self.assertNotIn("回答简短些", c.context())
        c.end_task("已汇报", "task")
        self.assertEqual(self.start("继续"), 2)
        c.record(1, {"content": "这是第二个任务"}, {})
        self.assertIn("要移动吗？", c.context())
        self.assertIn("回答简短些", c.context())
        self.assertIn("原始任务", c.context())
        self.assertNotIn("继续", c.context())
        self.assertIn("已汇报", c.context())
        c.end_task("结束", "task")
        c.close()
        (listing,) = Conversation.list_sessions(self.root)
        self.assertEqual(listing["id"], c.id)
        self.assertEqual(listing["title"], "原始任务")
        self.assertEqual(listing["task_count"], 2)
        restored = self.open(c.id)
        self.assertEqual(restored.skills, ("pour", "shake"))
        self.assertEqual(restored.title, "原始任务")
        self.assertEqual(restored.tasks()[0]["directory"], self.root / "task-directory")
        self.assertEqual(restored.tasks()[0]["messages"][0]["question"], "要移动吗？")
        self.assertIn("这是第二个任务", restored.context())
        self.assertIn("回执1。", restored._history(1))
        self.assertNotIn("这是第二个任务", restored._history(1))
        self.assertEqual(self.open().context(), "")
        with self.assertRaises(ValueError):
            self.open("../" + c.id)

    def test_finish_answer_appears_once_in_history_and_compression(self):
        self.start()
        c = self.session
        answer = "带冰杯在托盘上。"
        args = {"status": "done", "summary": answer}
        finish = {
            "name": "finish",
            "arguments": args,
            "feedback": answer,
            "status": "completed",
        }
        c.record(
            1,
            {
                "content": "界面未显示的另一版回答",
                "tool": "finish",
                "arguments": args,
                "tool_calls": [finish],
                "feedback": answer,
            },
            {},
        )
        c.end_task(answer, "task")
        restored = self.open(c.id)
        for text in (
            restored.context(),
            restored._history(1, compressing=True),
        ):
            self.assertEqual(text.count(answer), 1)
            self.assertIn('"summary":"' + answer + '"', text)
            self.assertNotIn("另一版回答", text)
            self.assertIn("任务结束（task）", text)
        self.assertEqual(restored._turns[0]["data"]["tool_calls"][0], finish)
        self.assertEqual(restored.tasks()[0]["summary"], answer)

    def test_finish_preserves_other_receipts_and_incomplete_status(self):
        self.start()
        c = self.session
        answer = "没有看到目标。"
        outcome = "任务未完成 · " + answer
        c.record(
            1,
            {
                "tool_calls": [
                    {
                        "name": "python",
                        "status": "completed",
                        "feedback": "查找结果为空",
                    },
                    {
                        "name": "finish",
                        "status": "completed",
                        "feedback": outcome,
                        "arguments": {"status": "stuck", "summary": answer},
                    },
                ]
            },
            {},
        )
        c.end_task(outcome, "stuck")
        text = c.context()
        self.assertEqual(text.count(answer), 1)
        self.assertIn("查找结果为空", text)
        self.assertIn("任务结束（stuck）", text)

    def test_interrupted_finish_does_not_hide_the_actual_task_outcome(self):
        self.start()
        c = self.session
        c.record(
            1,
            {
                "content": "还在确认",
                "tool_calls": [
                    {
                        "name": "finish",
                        "status": "interrupted",
                        "feedback": "收到插话",
                        "arguments": {"status": "done", "summary": "原先的回答"},
                    },
                ],
            },
            {},
        )
        c.end_task("已暂停", "cancelled")
        text = c.context()
        for item in ("还在确认", "收到插话", "任务结束（cancelled）已暂停"):
            self.assertIn(item, text)

    def test_only_the_matching_reply_marks_a_question_answered(self):
        self.start()
        c = self.session
        question = "想听什么？"
        receipt = "已问用户，等回答后写下一段"
        ask = {
            "name": "ask",
            "status": "completed",
            "arguments": {"question": question},
            "feedback": receipt,
        }
        c.record(1, {"tool_calls": [ask], "feedback": receipt}, {})
        self.assertNotIn("本次提问已完成", c.context())
        c.store.flush()
        raw = (c.path / "turns.jsonl").read_bytes()
        c.user("倒酒。", 2, question=question)
        self.assertEqual((c.path / "turns.jsonl").read_bytes(), raw)
        for text in (c.context(), c._history(1, compressing=True)):
            self.assertIn("本次提问已完成", text)
            self.assertNotIn(receipt, text)
        c.record(2, {"tool_calls": [ask], "feedback": receipt}, {})
        c.end_task("已暂停", "cancelled")
        restored = self.open(c.id)
        self.assertIn("本次提问已完成", restored._history(1))
        self.assertEqual(restored.context().count("本次提问已完成"), 1)
        self.assertIn(receipt, restored.context())

    def test_cancel_before_input_preserves_user_message_without_counting_a_turn(self):
        self.start("帮我看看桌上有什么")
        c = self.session
        c.user("不用了", 1)
        c.end_task("已暂停", "cancelled")
        self.assertIn("不用了", c.context())
        self.assertEqual(c.next_turn, 1)
        self.start("这次是什么")
        c.record(1, {"arguments": {"code": 'robot.find("杯子")'}}, {})
        self.assertIn("T1 · 任务 2 第 1 轮", c.context())
        self.assertIn("任务 1 · 无模型轮次", c.context())

    def test_trailing_user_message_survives_cancellation(self):
        self.start()
        c = self.session
        self.turns(1, 2)
        c.user("先停下，下个任务再说", 3)
        c.end_task("已暂停", "cancelled")
        restored = self.open(c.id)
        self.assertEqual(restored.next_turn, 3)
        self.assertIn("先停下", restored.context())

    def test_exact_views_and_text_sources(self):
        c = self.session
        self.start()
        head, iso = view(30), view(90)
        c.record(
            1,
            {
                "started": "2026-12-25T08:01:53",
                "view_stamps": {"head": 9.4, "ref": 8.0},
                "in_flight": True,
                "reasoning_content": "隐藏文字",
                "content": "观察结果",
            },
            {"head": head, "ISO": iso, "ref": view(120)},
        )
        c.end_task("完成", "task")
        restored = self.open(c.id)
        self.assertEqual(len(list(c.path.rglob("*.jpg"))), 2)
        self.assertEqual(restored._turns[0]["views"], ["head", "ISO"])
        text = restored.context()
        self.assertIn("2026-12-25T08:01:53", text)
        self.assertIn("9.4", text)
        self.assertNotIn("8.0", text)
        self.assertIn("in_flight", text)
        self.assertNotIn("base64", restored.context())
        self.assertNotIn("隐藏文字", text)

    def test_ledger_distinguishes_status_and_submission(self):
        self.start()
        c = self.session
        c.record(
            1,
            {
                "actions": [
                    {"name": "grasp", "status": "COMPLETED", "submitted": True},
                    {"name": "goto", "status": "COMPLETED", "dry_run": True},
                    {"name": "wait", "status": "COMPLETED"},
                ]
            },
            {},
        )
        self.assertEqual(
            [(a["name"], a["status"]) for a in c.recent_actions()],
            [("grasp", "SUBMITTED"), ("goto", "DRY_RUN"), ("wait", "COMPLETED")],
        )

    def test_latest_python_not_duplicated_other_calls_retained(self):
        self.start()
        c = self.session
        calls = [
            {
                "name": "python",
                "arguments": {"code": "print(123)"},
                "feedback": "具体输出",
            },
            {
                "name": "skill",
                "arguments": {"names": ["pour"]},
                "feedback": "已读 Skill · pour",
            },
        ]
        c.record(
            1,
            {
                "content": "答复",
                "tool_calls": calls,
                "tool": "python",
                "arguments": calls[0]["arguments"],
                "feedback": "具体输出",
                "output": "具体输出",
                "actions": [{"name": "find", "status": "FAILED"}],
            },
            {"head": view(1)},
        )
        current = c.context(latest_turn=1)
        self.assertNotIn("print(123)", current)
        self.assertNotIn("具体输出", current)
        for item in ("已读 Skill · pour", "答复", "find", "FAILED", "head"):
            self.assertIn(item, current)
        self.assertIn("具体输出", c.context())
        c.end_task("结束", "task")
        self.start()
        self.assertIn("print(123)", c.context(latest_turn=1))

    def test_estimate_counts_tool_schema_and_images_not_base64(self):
        size = estimate_tokens(self.req, [])
        self.assertGreater(estimate_tokens(self.req, [{"description": "工具"}]), size)
        self.req[1]["content"].append(view(1))
        augmented = estimate_tokens(self.req, [])
        self.assertGreater(augmented, size)
        self.req[1]["content"][-1]["image_url"]["url"] += "a" * 100_000
        self.assertEqual(estimate_tokens(self.req, []), augmented)

    def test_background_prefix_across_tasks_and_late_turns(self):
        self.start()
        c = self.session
        self.turns(1, 2)
        c.end_task("结束", "task")
        self.start("当前用户指令")
        c.user("插话", 1)
        self.turns(1, 7)
        requested, release = Event(), Event()
        self.addCleanup(release.set)
        snapshots = []

        def compress(messages, stop):
            snapshots.append(messages)
            requested.set()
            release.wait(2)
            return "第一次摘要"

        at = int(COMPRESS_AT * INPUT_LIMIT)
        self.assertFalse(self.budget(at - 1, compress))
        self.assertFalse(requested.is_set())
        self.assertFalse(self.budget(at, compress, ahead=True))
        self.assertFalse(requested.is_set())
        self.assertFalse(self.budget(at, compress))
        self.assertTrue(requested.wait(1))
        self.assertEqual([m["role"] for m in snapshots[0]], ["system", "user"])
        prefix = snapshots[0][1]["content"][0]["text"]
        self.assertIn("[T5 ", prefix)
        self.assertNotIn("[T6 ", prefix)
        self.assertIn("插话", prefix)
        self.turns(8, 9)
        self.assertFalse(self.budget(at, compress))
        release.set()
        c._pending.result(timeout=1)
        self.assertFalse(self.budget(at, compress, ahead=True))
        self.assertNotIn("第一次摘要", c.context())
        self.assertTrue(self.budget(at, compress))
        context = c.context()
        self.assertIn("第一次摘要", context)
        self.assertNotIn("[T5 ", context)
        for n in range(6, 12):
            self.assertIn(f"[T{n} ", context)
        self.assertEqual(c.tasks()[1]["messages"][0]["text"], "插话")
        self.assertEqual(c._turns[0]["data"]["content"], "回执1。")
        self.assertNotIn("当前用户指令", context)
        self.assertTrue(self.budget(INPUT_LIMIT + 1, compress))
        self.assertIn("第一次摘要", snapshots[1][1]["content"][0]["text"])
        self.assertNotIn("[T8 ", snapshots[1][1]["content"][0]["text"])
        c.end_task("结束", "task")
        self.assertEqual(self.open(c.id).context(), c.context())

    def test_overflow_without_prefix_and_failed_summary_keep_raw_text(self):
        self.start()
        self.turns(1, 4)
        c = self.session
        with self.assertRaisesRegex(ValueError, "未裁剪"):
            self.budget(INPUT_LIMIT + 1, lambda messages, stop: "不可压缩")
        self.turns(5, 5)
        before = c.context()
        with self.assertRaisesRegex(ValueError, "未裁剪"):
            self.budget(INPUT_LIMIT + 1, lambda messages, stop: "")
        self.assertEqual(before, c.context())
        self.assertTrue(any("失败" in line for line in self.log))

    def test_pending_close_cannot_publish_into_restored_session(self):
        self.start()
        c = self.session
        self.turns(1, 6)
        entered = Event()

        def compress(messages, stop):
            entered.set()
            stop.wait(2)
            return "不再生效"

        self.budget(INPUT_LIMIT, compress)
        self.assertTrue(entered.wait(1))
        c.end_task("结束", "task")
        c.close()
        c._pending.result(timeout=1)
        restored = self.open(c.id)
        self.assertFalse(restored.budget(self.req, [], None, self.log.append))
        self.assertNotIn("不再生效", restored.context())
        self.assertIn("回执1。", restored.context())

    def test_overflow_wait_accepts_user_cancellation(self):
        from x1_rua.l0.device import Paused

        self.start()
        self.turns(1, 6)
        cancel = Event()

        def compress(messages, stop):
            cancel.set()
            stop.wait(2)
            return "未采用的结果"

        with self.assertRaises(Paused):
            self.budget(INPUT_LIMIT + 1, compress, cancel=cancel)
        self.assertIn("回执1。", self.session.context())
