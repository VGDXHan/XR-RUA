"""OpenAI Responses decoding with in-memory HTTP only."""

import json
import unittest
from copy import deepcopy

import httpx

from x1_rua.model import parse_calls
from x1_rua.responses import read_response
from x1_rua.stream import Dropped


def stream(*events):
    text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=text)


class ResponsesTests(unittest.IsolatedAsyncioTestCase):
    async def read(self, response, prefix=None):
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response)) as client:
            return await read_response(client, "https://example.test/v1/responses", {}, {}, prefix)

    async def test_text_and_usage_exclude_reasoning(self):
        data = {
            "status": "completed",
            "output": [
                {"type": "reasoning", "summary": ["hidden"]},
                {"type": "message", "content": [{"type": "output_text", "text": "test"}]},
            ],
            "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7},
        }
        response = await self.read(httpx.Response(200, json=data))
        self.assertNotIn("hidden", response.text)
        self.assertEqual(response.json()["usage"], {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7})
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "test")

    async def test_interleaved_function_calls_use_contiguous_indices_and_call_ids(self):
        prefixes = []

        class Receiver:
            def advance(self, calls):
                prefixes.append(deepcopy(calls))

        def function(name, args):
            return {"type": "function_call", "name": name, "call_id": "call_" + name, "arguments": args}

        first = function("python", '{"code":"pass"}')
        second = function("skill", '{"names":["pour"]}')
        output = [
            {"type": "reasoning", "summary": ["hidden"]},
            {"type": "message", "content": [{"type": "output_text", "text": "ok"}]},
            first,
            second,
        ]
        result = await self.read(stream(
            {"type": "response.output_item.added", "output_index": 0, "item": output[0]},
            {"type": "response.output_text.delta", "output_index": 1, "delta": "ok"},
            {"type": "response.output_item.added", "output_index": 2, "item": function("python", "")},
            {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": '{"code":'},
            {"type": "response.output_item.added", "output_index": 3, "item": function("skill", "")},
            {"type": "response.function_call_arguments.delta", "output_index": 3, "delta": second["arguments"]},
            {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": '"pass"}'},
            {"type": "response.function_call_arguments.done", "output_index": 2, "arguments": first["arguments"]},
            {"type": "response.completed", "response": {"status": "completed", "output": output}},
        ), Receiver())
        self.assertEqual(prefixes[1][0]["function"]["arguments"], '{"code":')
        self.assertEqual(len(prefixes), 5)
        self.assertEqual(prefixes[-1][0]["function"]["arguments"], first["arguments"])
        self.assertEqual(prefixes[-1][1]["function"]["arguments"], second["arguments"])
        self.assertNotIn("hidden", result.text)
        msg = result.json()["choices"][0]["message"]
        self.assertEqual(msg["content"], "ok")
        self.assertEqual([c["id"] for c in parse_calls(msg)], ["call_python", "call_skill"])

    async def test_incomplete_stream_never_confirms_partial_output(self):
        with self.assertRaises(Dropped):
            await self.read(stream({"type": "response.output_text.delta", "delta": "partial"}))
        with self.assertRaises(Dropped):
            await self.read(stream({"type": "response.incomplete", "response": {"status": "incomplete"}}))

    async def test_http_error_is_returned_as_received(self):
        error = httpx.Response(400, json={"error": {"code": "invalid_request_error"}})
        self.assertIs(await self.read(error), error)
