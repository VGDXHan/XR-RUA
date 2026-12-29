"""GLM protocol tests with in-memory HTTP and a software device. No live calls."""

import asyncio
import base64
import json
import os
import tempfile
import time
import unittest
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import httpx
import numpy as np
from PIL import Image

from tests.kernel_fixture import run
from tests.test_rua import FakeDevice, tool_reply
from x1_rua.config import CAMS
from x1_rua.model import ENDPOINT, GLMModel, configured_key, message, parse, parse_calls
from x1_rua.prompts import Prompts
from x1_rua.runtime import Engines


def completion(reply, reason="tool_calls"):
    return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": reply}]})


class GLMTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RUA_MODEL="glm-5.3-flash"))
        self.cancel = Event()
        self.tools = Prompts().tools
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        for cam, value in zip(CAMS, (30, 70, 110), strict=True):
            self.device.cameras.frames[cam].rgb = np.full((48, 64, 3), value, dtype=np.uint8)
        self.requests = []
        self.logs = []
        self.show = Mock()
        self.key = "mock-key-never-print"
        self.trace = Path(self.enterContext(tempfile.TemporaryDirectory())) / "preview.json"

        self.enterContext(patch("x1_rua.runtime.ROOT", self.trace.parent))

    def round_path(self):
        return self.trace.parent / "logs" / json.loads(self.trace.read_text())["session"] / "round_001"

    def test_skill_requires_names_and_can_share_a_batch(self):
        names = {"names": ["shake", "pour"]}
        self.assertEqual(parse(tool_reply("skill", names)), ("skill", names))
        for args in ({}, {"names": []}, {"names": "pour"}, {"names": [" "]},
                     {"names": ["shake", 1]}, {**names, "code": "pass"}):
            self.assertEqual(parse(tool_reply("skill", args)), (None, {}))
        reply = tool_reply("skill", names)
        reply["tool_calls"] += tool_reply("python", {"code": "pass"}, "second")["tool_calls"]
        self.assertEqual([c["name"] for c in parse_calls(reply)], ["skill", "python"])
        self.assertEqual(parse(reply), (None, {}))  # the single-call helper never loses the second item

    def test_archives_wire_data_and_readable_output(self):
        reply = tool_reply("python", {"code": "print('ok')"})
        reply["reasoning_content"] = "思考字段"
        response = httpx.Response(200, json={
            "choices": [{"finish_reason": "tool_calls", "message": reply}],
            "usage": {"total_tokens": 123},
        })
        self.task(self.serve(response), limit=1)
        path = self.round_path()
        self.assertEqual(json.loads((path / "request.json").read_text()), self.requests[0])
        self.assertEqual([t["function"]["name"] for t in self.requests[0]["tools"]], ["python", "finish", "skill"])
        self.assertEqual((path / "response.json").read_bytes(), response.content)
        prompt = (path / "prompt.txt").read_text()
        self.assertIn(self.requests[0]["messages"][0]["content"], prompt)
        self.assertIn("测试任务", prompt)
        self.assertIn("print('ok')", (path / "output.txt").read_text())
        self.assertIn("思考字段", (path / "output.txt").read_text())
        images = [p for p in self.requests[0]["messages"][1]["content"] if "image_url" in p]
        self.assertEqual(len(images), 1)
        for index, block in enumerate(images, 1):
            self.assertEqual((path / f"images/{index:02d}.jpg").read_bytes(),
                             base64.b64decode(block["image_url"]["url"].split(",")[1]))
        info = json.loads((path / "execution.json").read_text())
        self.assertEqual(info["output"].strip(), "ok")
        self.assertEqual(info["usage"]["total_tokens"], 123)
        self.assertGreaterEqual(info["elapsed_ms"], 0)

    def serve(self, *replies):
        responses = iter(replies)

        def handle(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(str(request.url), ENDPOINT)
            self.assertEqual(request.headers["authorization"], f"Bearer {self.key}")
            payload = json.loads(request.content)
            self.assertEqual(payload["model"], "glm-5.3-flash")
            self.assertEqual(payload["stream"], bool(payload.get("tools")))
            self.assertEqual(payload.get("tool_stream", False), bool(payload.get("tools")))
            self.assertEqual(payload["thinking"], {"type": "enabled", "clear_thinking": True})
            self.assertEqual(payload["reasoning_effort"], "low")
            self.requests.append(payload)
            return next(responses)

        return GLMModel(self.key, transport=httpx.MockTransport(handle))

    def task(self, model, limit=4):
        engines = Engines()
        engines.policy = model
        return run(
            self.device,
            "测试任务",
            self.cancel,
            engines,
            self.logs.append,
            self.show,
            max_turns=limit,
            state_file=self.trace,
        )

    def test_only_last_submitted_code_and_observation_return_to_policy(self):
        first = tool_reply(
            "python",
            {"code": "print('已观察')\nrobot.look('right_wrist')  # prior-code"},
            "prior-call-id",
        )
        second = tool_reply("python", {"code": "print(robot.state().left.holding)"}, "b")
        finish = tool_reply("finish", {"status": "keep_partial", "summary": "本地检查结束"}, "c")
        model = self.serve(
            completion({**first, "content": "prior-reply", "reasoning_content": "hidden-reasoning"}),
            completion(second),
            completion(finish),
        )
        self.assertIn("本地检查结束", self.task(model))
        self.assertTrue(self.device.ended)
        self.assertEqual(self.device.calls, [])
        self.assertEqual(len(self.requests), 3)
        initial = self.requests[0]["messages"][1]["content"]
        self.assertIn("[Instruction · 第 1 轮]", initial[0]["text"])
        self.assertIn("[Robot Declarations]", initial[1]["text"])
        self.assertIn("[Observations]", initial[2]["text"])
        self.assertNotIn("[Agent Context]", str(initial))
        self.assertNotIn("[Task Memory]", str(initial))
        for part, value in zip(initial[4::2], (30,), strict=True):
            kind, encoded = part["image_url"]["url"].split(",", 1)
            self.assertEqual(kind, "data:image/jpeg;base64")
            with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as pic:
                self.assertAlmostEqual(pic.getpixel((0, 0))[0], value, delta=2)
        for payload in self.requests:
            self.assertEqual(payload["tools"], self.tools)
            self.assertEqual(payload["tool_choice"], "auto")
            self.assertEqual(payload["messages"][0], {"role": "system", "content": Prompts().system})
            self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
        middle = self.requests[1]["messages"][1]["content"]
        self.assertIn("prior-code", str(middle))
        self.assertIn("[Execution State]", str(middle))
        self.assertIn("right_wrist", str(middle))
        self.show.assert_called_once()
        last = self.requests[2]["messages"][1]["content"]
        self.assertIn("第 3 轮", last[0]["text"])
        self.assertIn("print(robot.state().left.holding)", str(last))
        self.assertIn("[Latest observation]\\nFalse", str(last))
        raw = self.trace.read_text()
        view = json.loads(raw)
        self.assertEqual(view["initial"], last[0]["text"])
        self.assertEqual(view["user"], "".join(p["text"] for p in last if p["type"] == "text"))
        self.assertIn("[Robot Declarations]", view["block"])
        self.assertIsNone(view["observation"])
        self.assertNotIn("previous", view)
        self.assertNotIn("base64", raw)
        self.assertIn("prior-code", str(self.logs))
        self.assertNotIn("prior-code", raw + str(last))
        for token in ("prior-call-id", "prior-reply", "tool_calls", "tool_call_id"):
            self.assertNotIn(token, raw + str(self.requests))
        for token in (self.key, "hidden-reasoning"):
            self.assertNotIn(token, raw + str(self.requests) + str(self.logs))

    def test_invalid_call_and_text_do_not_run_or_send_dangling_calls(self):
        code = "robot.gripper('right', 'close')"
        invalid = tool_reply("python", {"code": code})
        invalid["tool_calls"] *= 2
        model = self.serve(
            completion({"role": "assistant", "content": code}, "stop"),
            completion(invalid),
            completion(tool_reply("python", {"code": code, "extra": True})),
            completion(tool_reply("python", {"code": code}), "stop"),
        )
        self.task(model)
        self.assertFalse(self.device.calls)
        for req in self.requests[1:]:
            self.assertEqual([m["role"] for m in req["messages"]], ["system", "user"])
            self.assertNotIn(code, str(req["messages"]))
            self.assertNotIn("tool_calls", str(req["messages"]))
            self.assertIn(Prompts().retry, str(req["messages"][1]["content"]))

    def test_actions_in_prose_do_not_turn_an_ack_or_partial_finish_into_success(self):
        ack = tool_reply("python", {"code": 'print("submitted")'})
        ack["content"] = "# T2.S3 试提\ntask.parallel(left=[dict(opening=.4)])"
        partial = tool_reply("finish", {"status": "keep_partial", "summary": "已准备，下一轮摇酒"})
        partial["content"] = "# T4.S6 准备\nprint(task.prepare_shake())\nrobot.look('all')"
        proper = tool_reply("python", {"code": "print(robot.state())"})
        self.task(self.serve(completion(ack), completion(partial), completion(proper)), limit=3)
        self.assertFalse(self.device.calls)
        self.assertEqual(len(self.requests), 3)
        for turn in (1, 2):
            folder = self.round_path().parent / f"round_{turn:03d}"
            execution = json.loads((folder / "execution.json").read_text())
            self.assertEqual(execution["status"], "invalid_call")
            self.assertFalse(execution["actions"] or execution["statements"])
            self.assertIn("未执行", execution["feedback"])
            self.assertIn(Prompts().retry, str(self.requests[turn]["messages"][1]["content"]))
        final = json.loads((self.round_path().parent / "round_003/execution.json").read_text())
        self.assertEqual([c["name"] for c in final["calls"]], ["state"])

    def test_text_does_not_override_a_valid_native_command_or_a_stuck_exit(self):
        call = tool_reply("python", {"code": "robot.gripper('left',.5)"})
        call["content"] = "robot.gripper('right',.2)"
        stop = tool_reply("finish", {"status":"stuck", "summary":"目标丢失"})
        stop["content"] = "robot.look('all')"
        # The turn ends in a motion, so an early request overlaps it. A draft
        # that is not a python call is discarded and requested again.
        self.assertIn("目标丢失", self.task(self.serve(completion(call), completion(stop), completion(stop))))
        self.assertEqual(self.device.calls, [({}, {"left":.5})])

    def test_reject_accidental_replay_before_post(self):
        client = self.serve()
        history = [message("system", "系统"), message("user", "任务")]
        for extra in (tool_reply("python", {"code": "pass"}), message("tool", "反馈")):
            with self.assertRaisesRegex(ValueError, "本轮用户消息"):
                client.generate([*history, extra], self.cancel, tools=self.tools)
        self.assertFalse(self.requests)

    def test_strict_arguments_and_tool_ids(self):
        for args in ("{}", "[]", "null", '{"code":true}', '{"code":" "}', "{", '{"code":"a","code":"b"}'):
            invalid = tool_reply("python", {})
            invalid["tool_calls"][0]["function"]["arguments"] = args
            self.assertEqual(parse(invalid), (None, {}))
        for invalid in (
            tool_reply("python", {"code": "pass"}, ""),
            tool_reply("robot.goto", {"code": "pass"}),
            tool_reply("finish", {"status": "success", "summary": "invalid"}),
        ):
            self.assertEqual(parse(invalid), (None, {}))
        done = {"status": "done", "summary": "已倒好"}
        self.assertEqual(parse(tool_reply("finish", done)), ("finish", done))

    def test_finish_defaults_only_an_omitted_status(self):
        args = {"summary": "拿着"}
        self.assertEqual(parse(tool_reply("finish", args)), ("finish", {**args, "status": "done"}))
        for status in ("stuck", "keep_partial", "no_budget"):
            args = {"summary": "未完成", "status": status}
            self.assertEqual(parse(tool_reply("finish", args)), ("finish", args))
        for args in ({}, {"status": "done"}, {"summary": " "}, {"summary": "答", "status": None},
                     {"summary": "答", "status": ""}, {"summary": "答", "hold": True}, {"summary": "答", "x": 1}):
            self.assertEqual(parse(tool_reply("finish", args)), (None, {}))

    def test_reject_truncated_or_failed_requests_and_keep_key_private(self):
        for response in (
            completion(tool_reply("python", {"code": "robot.gripper('left', 0)"}), "length"),
            httpx.Response(200, content=b"broken"),
            httpx.Response(401, text=self.key),
            httpx.Response(429, text=self.key),
            httpx.Response(307, headers={"Location": "https://invalid.example/"}),
        ):
            with self.subTest(status=response.status_code):
                self.requests.clear()
                with self.assertRaises(RuntimeError) as error:
                    self.task(self.serve(response))
                self.assertNotIn(self.key, str(error.exception))
                path = self.round_path()
                self.assertEqual(json.loads((path / "execution.json").read_text())["status"], "error")
                for file in path.rglob("*"):
                    if file.is_file():
                        self.assertNotIn(self.key.encode(), file.read_bytes())
                self.assertEqual(len(self.requests), 1)
                self.assertFalse(self.device.calls)
                self.assertTrue(self.device.ended)

    def test_cancel_in_flight_discards_reply(self):
        async def late(request):
            self.cancel.set()
            try:
                await asyncio.sleep(3)
            except asyncio.CancelledError:
                return completion(tool_reply("python", {"code": "robot.gripper('left',0)"}))

        start = time.monotonic()
        s = self.task(GLMModel(self.key, transport=httpx.MockTransport(late)))
        self.assertIn("已暂停", s)
        info = json.loads((self.round_path() / "execution.json").read_text())
        self.assertEqual(info["status"], "cancelled")
        self.assertLess(time.monotonic() - start, 2.5)
        self.assertTrue(self.device.ended)
        self.assertFalse(self.device.calls)

    def test_timeout_without_retry(self):
        async def wait(request):
            self.requests.append(request)
            await asyncio.sleep(3)

        client = GLMModel(self.key, transport=httpx.MockTransport(wait), timeout=0.06)
        with self.assertRaisesRegex(RuntimeError, "超时"):
            history = [message("system", "系统"), message("user", "任务")]
            client.generate(history, self.cancel, tools=self.tools)
        self.assertEqual(len(self.requests), 1)

    def test_missing_key_stops_before_control(self):
        self.device.begin = Mock()
        with patch.dict(os.environ, {"HOME": str(self.trace.parent)}, clear=True):
            self.assertEqual(configured_key(), "")
            with self.assertRaisesRegex(RuntimeError, "API Key"):
                run(self.device, "测试", self.cancel, Engines(), Mock(), Mock())
        self.device.begin.assert_not_called()

    def test_explicit_environment_keys(self):
        root = self.trace.parent
        with patch.dict(os.environ, {"HOME": str(root), "ANTHROPIC_AUTH_TOKEN": "unrelated",
                                     "RUA_MODEL": "glm-5.3-flash"}, clear=True):
            self.assertEqual(configured_key(), "")
            for name in ("GLM_API_KEY", "ZHIPU_API_KEY", "BIGMODEL_API_KEY"):
                with patch.dict(os.environ, {name: "explicit"}):
                    self.assertEqual(configured_key(), "explicit")

    def test_optional_compression_has_no_tools_or_images(self):
        model = self.serve(completion({"role": "assistant", "content": "简短记录"}, "stop"))
        history = [message("system", "压缩"), message("user", "执行记录")]
        self.assertEqual(model.compress(history, self.cancel), "简短记录")
        self.assertNotIn("tools", self.requests[0])
        with self.assertRaises(ValueError):
            model.compress([message("user", "不能带图", [np.zeros((2, 2, 3), np.uint8)])], self.cancel)
        self.assertEqual(len(self.requests), 1)
