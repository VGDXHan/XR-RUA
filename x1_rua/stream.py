"""Decode chat completion deltas by native tool index, preserving argument order."""

import json
import re

import httpx

# Only detect misplaced source. Never compile assistant prose into a command.
_ACTION_LINE = re.compile(
    r"(?m)^[ \t]*(?:\w+[ \t]*=[ \t]*)?(?:print[ \t]*\([ \t]*)?"
    r"(?:(?:robot|task)\.\w+|\w+\.(?:execute|pair))[ \t]*\("
)


class Dropped(RuntimeError):
    """The answer broke off on its way. What had arrived is valid, and the next request may work."""


def has_action_text(text):
    return isinstance(text, str) and bool(_ACTION_LINE.search(text))


class Deltas:
    def __init__(self, on_prefix=None):
        self.on_prefix = on_prefix
        self.calls = {}
        self.content = ""
        self.done = self.usage = None

    def feed(self, event):
        if event.get("usage"):
            self.usage = event["usage"]
        choices = event["choices"]
        if not choices:
            return
        if len(choices) != 1 or self.done is not None or choices[0].get("index", 0) != 0:
            raise ValueError
        choice = choices[0]
        delta = choice.get("delta") or {}
        if delta.get("role", "assistant") != "assistant":
            raise ValueError
        self.content += delta.get("content") or ""
        calls = delta.get("tool_calls") or []
        for part in calls:
            index = part.get("index", 0)
            if type(index) is not int or index < 0:
                raise ValueError
            call = self.calls.setdefault(index, {
                "id": None, "type": None, "function": {"name": "", "arguments": ""},
            })
            for key in ("id", "type"):
                if part.get(key):
                    if call[key] and call[key] != part[key]:
                        raise ValueError
                    call[key] = part[key]
            if call["type"] not in (None, "function"):
                raise ValueError
            fn = call["function"]
            for key in ("name", "arguments"):
                fn[key] += (part.get("function") or {}).get(key) or ""
            if len(fn["arguments"]) > 100000:
                raise ValueError
        if calls and self.on_prefix and not has_action_text(self.content) and not choice.get("finish_reason"):
            if hasattr(self.on_prefix, "advance"):
                self.on_prefix.advance(self.calls)
            elif 0 in self.calls:
                call = self.calls[0]
                if (call["function"]["name"] == "python" and call["type"] == "function"
                        and isinstance(call["id"], str) and call["id"].strip()):
                    self.on_prefix(call["function"]["arguments"])
        self.done = choice.get("finish_reason")

    def response(self):
        if self.done not in ("stop", "tool_calls"):
            raise ValueError
        msg = {"role": "assistant", "content": self.content or None}
        if self.calls:
            if sorted(self.calls) != list(range(len(self.calls))):
                raise ValueError
            msg["tool_calls"] = [self.calls[i] for i in range(len(self.calls))]
        return httpx.Response(
            200, json={"choices": [{"finish_reason": self.done, "message": msg}], "usage": self.usage}
        )


async def read_response(client, url, headers, payload, on_prefix):
    async with client.stream("POST", url, headers=headers, json=payload) as response:
        if response.status_code != 200 or "text/event-stream" not in response.headers.get(
            "content-type", ""
        ):
            await response.aread()
            return response
        parser = Deltas(on_prefix)
        try:
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return parser.response()
                parser.feed(json.loads(data))
        except (TypeError, ValueError, AttributeError, KeyError, IndexError, RecursionError):
            pass
        raise Dropped("GLM 工具流中断或格式无效")
