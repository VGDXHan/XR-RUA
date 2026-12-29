"""Offline cross-task integration. No live GLM, ROS, simulator or hardware."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx

from tests import test_harness_flow as flow
from tests.test_duplex import event, stream
from tests.test_inbox import Model, finish
from tests.test_rua import tool_reply
from x1_rua.agent.events import read_events
from x1_rua.conversation import Conversation
from x1_rua.model import GLMModel, parse_calls
from x1_rua.runtime import run_session


def batch(*calls):
    return {
        "role": "assistant",
        "content": "收到。",
        "tool_calls": [
            tool_reply(name, args, f"call-{i}")["tool_calls"][0] for i, (name, args) in enumerate(calls)
        ],
    }


DONE = ("finish", {"status": "done", "summary": "好了"})
READ = ("skill", {"names": ["shake"]})


class CrossTaskTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("x1_rua.station.task.Motion", flow.Arms))
        self.device = flow.Device()
        self.addCleanup(self.device.close)
        self.chat = self.open()

    def open(self, session_id=None):
        chat = Conversation(self.root, session_id)
        self.addCleanup(chat.close)
        return chat

    def task(self, instruction, *blocks, model=None, limit=None, inbox=None):
        self.model = model or Model(*blocks)
        engines = SimpleNamespace(require_policy=lambda: self.model, segment=flow.segment)
        result = run_session(
            self.device,
            instruction,
            Event(),
            engines,
            Mock(),
            Mock(),
            log_root=self.root,
            conversation=self.chat,
            inbox=inbox,
            max_turns=limit or len(blocks),
        )
        self.chat.store.flush()
        self.directory = self.chat.tasks()[-1]["directory"]
        return result

    def saved(self, turn=1):
        return json.loads((self.directory / f"round_{turn:03d}" / "execution.json").read_text())

    def test_same_conversation_restores_skill_and_history_but_replaces_the_kernel(self):
        first = self.task("今后杯子指带冰杯", batch(READ, ("python", {"code": "x=7"}), DONE))
        self.assertEqual((first.stop_reason, first.turns), ("task", 1))
        self.assertEqual([c["status"] for c in self.saved()["tool_calls"]], ["completed"] * 3)
        original = self.chat.id
        self.chat.close()
        self.chat = self.open(original)
        self.task("那杯子指什么？", "help(robot)", "print(x)", finish())
        text = self.model.requests[0]
        self.assertIn("[History]", text)
        self.assertIn("今后杯子指带冰杯", text)
        self.assertIn("[Instruction · 第 2 轮]", text)
        self.assertIn("### 第 1 轮", text)
        self.assertIn("x=7", text)
        self.assertIn(".shake(", self.saved()["output"])
        self.assertIn("NameError", self.saved(2)["error"])
        self.chat = self.open()
        self.task("新会话", "help(robot)", finish())
        self.assertNotIn(".shake(", self.saved()["output"])
        self.assertNotIn("今后杯子", self.model.requests[0])

    def test_first_read_in_a_batch_never_unlocks_python_until_the_next_turn(self):
        self.task("先看说明", batch(READ, ("python", {"code": "help(robot)"})), "help(robot)", finish())
        self.assertNotIn(".shake(", self.saved()["output"])
        self.assertIn(".shake(", self.saved(2)["output"])
        self.assertEqual(self.chat.skills, ("shake",))

    def test_failure_skips_later_calls_without_replaying_previous_ones(self):
        result = self.task(
            "检查调用顺序",
            batch(
                ("python", {"code": "print('第一次')"}),
                ("python", {"code": "raise ValueError('失败')"}),
                READ,
                DONE,
            ),
            finish(),
        )
        self.assertEqual(result.turns, 2)
        rows = self.saved()["tool_calls"]
        self.assertEqual(
            [r["status"] for r in rows], ["completed", "tool_error", "skipped", "skipped"]
        )
        self.assertEqual(self.saved()["output"].count("第一次"), 1)
        self.assertEqual(self.chat.skills, ())
        self.assertIn("失败", self.model.requests[1])

    def test_skill_file_is_on_demand_and_not_archived_as_field_views(self):
        picture = ("skill", {"files": ["cup/references/empty.png"]})
        both = ("skill", {"names": ["cup"], "files": ["cup/references/empty.png"]})
        self.task("查一下这个物件", batch(picture), batch(both), "pass", finish())
        self.assertEqual(self.saved()["tool_calls"][0]["status"], "invalid_call")
        self.assertEqual(self.saved(2)["tool_calls"][0]["status"], "completed")
        first, second, third, fourth = self.model.requests
        self.assertNotIn("[Reference]", first + second + fourth)
        self.assertIn("[Reference]", third)
        self.assertNotIn("[Task Memory]", third)
        self.assertEqual(third.count("[Observations]"), 1)
        self.assertNotIn("[Camera]", third)
        stamp = self.saved(3)["view_stamps"]["head"]
        label = f"### 现场图像 · head · t={stamp:.6f}s"
        self.assertLess(third.index("[Observations]"), third.index(label))
        self.assertLess(third.index(label), third.index("[Reference]"))
        camera = next(e for e in read_events(self.directory / "events.jsonl")
                      if e["event"] == "camera_geometry" and e["turn"] == 3)
        self.assertEqual(camera["cameras"]["head"]["image_index"], 1)
        self.assertIn("结果：", second)
        self.assertLess(third.index("[Robot Declarations]"), third.index("[Observations]"))
        self.assertLess(fourth.index("[Robot Declarations]"), fourth.index("[Observations]"))
        self.assertNotIn("[Execution Events]", second + fourth)
        self.assertEqual(self.saved(2)["tool_calls"][0]["sources"][0]["source"], "skill")
        self.chat.store.flush()
        self.assertEqual([p.name for p in (self.chat.path / "views/T3").iterdir()], ["head.jpg"])

    def test_interleaved_sse_reads_skill_before_generation_ends(self):
        applied = Event()
        save = self.chat._save

        def changed(**changes):
            save(**changes)
            if self.chat.skills == ("shake",):
                applied.set()

        self.chat._save = changed

        def part(i, name, fragment):
            return {
                "index": i,
                "id": f"t{i}",
                "type": "function",
                "function": {"name": name, "arguments": fragment},
            }

        chunks = [
            event({"tool_calls": [part(1, "python", '{"code":"print(4)'), part(0, "skill", '{"names":[')]}),
            event({"tool_calls": [part(0, "", '"shake"]}')]}),
            applied,
            event({"tool_calls": [part(1, "", '\\nprint(5)"}'), part(2, "finish", '{"summary":"好了"}')]}),
            event(finish="tool_calls"),
            b"data: [DONE]\n\n",
        ]
        model = GLMModel("mock", model="glm-5.3-flash", transport=httpx.MockTransport(lambda request: stream(chunks)))
        result = self.task("读取手册", model=model, limit=1)
        self.assertEqual(result.stop_reason, "task")
        self.assertEqual([c["id"] for c in self.saved()["tool_calls"]], ["t0", "t1", "t2"])
        self.assertEqual(self.saved()["tool_calls"][-1]["arguments"], DONE[1])
        self.assertEqual(self.saved()["output"].strip(), "4\n5")

    def test_hold_can_end_immediately_and_async_actions_have_final_receipts(self):
        with patch.object(flow.Scene, "attachment", flow.hold), patch.object(flow.Table, "spout_for", return_value=(-100, "strainer")):
            result = self.task(
                "拿起杯子和壶，先别放", flow.TAKE, batch(DONE)
            )
        self.assertEqual((result.stop_reason, result.turns), ("task", 2))
        self.assertEqual(self.saved(2)["tool_calls"][0]["status"], "completed")
        self.assertTrue(any(a["name"] == "grasp" and a["status"] == "COMPLETED" for a in self.chat.recent_actions()))

    def test_drop_after_skill_read_preserves_it_and_skips_finish(self):
        parts = [dict(call, index=i) for i, call in enumerate(batch(READ, DONE)["tool_calls"])]
        model = GLMModel(
            "mock", model="glm-5.3-flash", transport=httpx.MockTransport(lambda request: stream([event({"tool_calls": parts})]))
        )
        result = self.task("读取手册", model=model, limit=1)
        self.assertEqual(result.stop_reason, "limit")
        self.assertEqual(self.chat.skills, ("shake",))
        self.assertEqual([c["status"] for c in self.saved()["tool_calls"]], ["completed", "skipped"])

    def test_prefix_compaction_enters_next_request_without_replacing_user_or_suffix(self):
        summary_ready = Event()

        def compress(messages, stop):
            self.assertIn("T1 ·", messages[1]["content"][0]["text"])
            self.assertNotIn("T2 ·", messages[1]["content"][0]["text"])
            summary_ready.set()
            return "T1 读取完毕"

        def wait_for_summary(cancel):
            self.assertTrue(summary_ready.wait(3))
            self.chat._pending.result(timeout=3)
            return tool_reply("python", {"code": "print('第六轮原文')"})

        model = Model("print('最早的原始回执')", *["pass"] * 4, wait_for_summary, finish())
        model.compress = compress

        def estimate(messages, tools):
            return 100000 if len(model.requests) == 5 else 8000

        with patch("x1_rua.conversation.estimate_tokens", side_effect=estimate):
            self.task("这次先别动", model=model, limit=7)
        last = model.requests[-1]
        self.assertIn("T1 读取完毕", last)
        self.assertNotIn("最早的原始回执", last)
        self.assertIn("第六轮原文", last)
        self.assertIn("### 第 2 轮", last)
        self.assertEqual(last.count("这次先别动"), 1)
        first = json.loads((self.chat.path / "turns.jsonl").read_text().splitlines()[0])
        self.assertIn("最早的原始回执", first["data"]["output"])

    def test_invalid_skill_and_finish_placement(self):
        self.assertFalse(parse_calls(batch(DONE, READ)))
        self.task("读手册", batch(("skill", {"names": ["unknown"]}), DONE), finish())
        self.assertEqual([c["status"] for c in self.saved()["tool_calls"]], ["invalid_call", "skipped"])
        self.assertIn("unknown", self.model.requests[1])

    def test_removed_tools_are_rejected_alone_and_in_a_batch(self):
        for old in (("ask", {"question": "下一步？"}), ("memory", {"add": ["用中文"]}), ("recall", {"turn": 1})):
            for calls in ((old,), (READ, old), (old, DONE)):
                self.assertFalse(parse_calls(batch(*calls)))
