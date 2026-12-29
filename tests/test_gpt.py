"""Provider selection and OpenAI wire format, using only in-memory HTTP."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx
import numpy as np

from x1_rua.model import (
    ChatModel,
    configured_key,
    is_gpt,
    message,
    parse,
    selected_model,
)
from x1_rua.prompts import Prompts
from x1_rua.trace import archive


class GPTTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "RUA_MODEL": "gpt-6.3-astra", "OPENAI_API_KEY": "test-openai", "BIGMODEL_API_KEY": "test-glm",
        }))
        self.cancel = Event()
        self.history = [message("system", "系统"), message("user", "测试")]
        self.requests = []

    def client(self, response):
        def handle(request):
            self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
            self.assertEqual(request.headers["authorization"], "Bearer test-openai")
            payload = json.loads(request.content)
            self.assertFalse({"thinking", "tool_stream", "max_tokens"} & payload.keys())
            self.requests.append(payload)
            return response

        return ChatModel(configured_key(), transport=httpx.MockTransport(handle))

    def test_keys_are_provider_specific(self):
        self.assertTrue(is_gpt())
        self.assertEqual(configured_key(), "test-openai")
        del os.environ["OPENAI_API_KEY"]
        self.assertEqual(configured_key(), "")
        del os.environ["RUA_MODEL"]
        self.assertTrue(is_gpt())
        self.assertEqual(selected_model(), "gpt-6.3-astra")
        self.assertEqual(configured_key(), "")
        os.environ["RUA_MODEL"] = "glm-5.3-flash"
        self.assertFalse(is_gpt())
        self.assertEqual(configured_key(), "test-glm")

    def test_astra_uses_responses_low_for_images_tools_and_text(self):
        def handle(request):
            self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
            payload = json.loads(request.content)
            self.requests.append(payload)
            self.assertEqual(payload["model"], "gpt-6.3-astra")
            self.assertEqual(payload["reasoning"], {"effort": "low"})
            self.assertFalse(payload["store"])
            self.assertNotIn("messages", payload)
            if not payload["stream"]:
                self.assertNotIn("tools", payload)
                return httpx.Response(200, json={"status": "completed", "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "ok"}]},
                ]})
            self.assertEqual(payload["input"][1]["content"][1]["type"], "input_image")
            self.assertEqual([t["name"] for t in payload["tools"]], ["python", "finish", "skill"])
            event = {"type": "response.completed", "response": {"status": "completed", "output": [
                {"type": "function_call", "name": "finish", "call_id": "f1", "arguments": '{"summary":"ok"}'},
            ]}}
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=f"data: {json.dumps(event)}\n\n")

        name = "gpt-6.3-astra"
        model = ChatModel(configured_key(name), model=name, transport=httpx.MockTransport(handle))
        self.history[1] = message("user", "测试图像", [np.zeros((32, 64, 3), np.uint8)])
        with tempfile.TemporaryDirectory() as root, archive(Path(root), self.fail, self.cancel):
            reply = model.generate(self.history, self.cancel, tools=Prompts().tools)
            self.assertEqual(parse(reply), ("finish", {"status": "done", "summary": "ok"}))
            self.assertTrue((Path(root) / "images/01.jpg").is_file())
            self.assertIn("测试图像", (Path(root) / "prompt.txt").read_text())
        self.assertEqual(model.answer(self.history, self.cancel, timeout=2), "ok")

    def test_empty_model_selects_astra_and_an_invalid_id_stops_before_key_selection(self):
        os.environ["RUA_MODEL"] = ""
        self.assertEqual(configured_key(), "test-openai")
        os.environ["RUA_MODEL"] = "bogus"
        with self.assertRaisesRegex(ValueError, "RUA_MODEL"):
            configured_key()
        with self.assertRaisesRegex(ValueError, "RUA_MODEL"):
            ChatModel("test-openai")

    def test_invalid_tool_selection_is_rejected_locally(self):
        call = {"type": "function_call", "name": "skill", "arguments": "{}", "call_id": "f1"}
        event = {"type": "response.completed", "response": {"status": "completed", "output": [call]}}
        body = f"data: {json.dumps(event)}\n\n"
        model = self.client(httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=body))
        self.assertEqual(parse(model.generate(self.history, self.cancel, tools=Prompts().tools)), (None, {}))

    def test_error_names_the_selected_model_and_does_not_echo_the_key(self):
        model = self.client(httpx.Response(401, text="test-openai"))
        with self.assertRaisesRegex(RuntimeError, "gpt-6.3-astra HTTP 401") as error:
            model.answer(self.history, self.cancel, timeout=1)
        self.assertNotIn("test-openai", str(error.exception))

    def test_dropped_gpt_stream_is_reported_by_provider(self):
        model = self.client(httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="data: [DONE]\n\n"))
        with self.assertRaisesRegex(RuntimeError, "GPT 回复中断"):
            model.generate(self.history, self.cancel, tools=Prompts().tools)
