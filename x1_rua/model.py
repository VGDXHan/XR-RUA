"""GLM Chat Completions and OpenAI Responses. Native functions run in generation order."""

import asyncio
import base64
import json
import os
import time
from io import BytesIO

import httpx
from PIL import Image

from .responses import read_response as read_astra
from .stream import Dropped, read_response
from .trace import current
from .config import CAMS
from .view_selection import select_views

MODEL = "glm-5.3-flash"
ASTRA = "gpt-6.3-astra"
MODEL_LABELS = {ASTRA: "GPT-6.3 Astra", MODEL: "GLM-5.3-Flash"}
ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
RESPONSES_ENDPOINT = "https://api.openai.com/v1/responses"


def selected_model(variable="RUA_MODEL"):
    model = os.getenv(variable, "").strip() or ASTRA
    if model not in MODEL_LABELS:
        raise ValueError(f"{variable} 请填写 {ASTRA} 或 {MODEL}。")
    return model


def is_gpt(model=None):
    return (model or selected_model()) == ASTRA


def configured_key(model=None):
    if is_gpt(model):
        return os.getenv("OPENAI_API_KEY", "").strip()
    for name in ("BIGMODEL_API_KEY", "ZHIPU_API_KEY", "GLM_API_KEY"):
        key = os.getenv(name, "").strip()
        if key:
            return key
    return ""


def message(role, text, pictures=(), *, image_sizes=None):
    """Store text and RGB images in order. Encode each image once, including pinned start views."""
    blocks = [{"type": "text", "text": text}]
    for rgb in pictures:
        im = Image.fromarray(rgb).convert("RGB")
        if image_sizes is not None:
            image_sizes.append(im.size)
        buffer = BytesIO()
        im.save(buffer, format="JPEG", quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": role, "content": blocks}


def _unique_fields(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("重复参数")
    return data


def parse_calls(reply):
    """Read an ordered batch. IDs are unique within a single decision."""
    if not isinstance(reply, dict) or reply.get("role") != "assistant":
        return []
    calls = reply.get("tool_calls")
    if not isinstance(calls, list):
        return []
    parsed, seen = [], set()
    for call in calls:
        name, args = parse_call(call)
        if not name or call["id"] in seen or (name == "finish" and call is not calls[-1]):
            return []
        seen.add(call["id"])
        parsed.append({"id": call["id"], "name": name, "arguments": args})
    return parsed


def parse(reply):
    """Single-call compatibility interface."""
    calls = parse_calls(reply)
    if len(calls) == 1:
        return calls[0]["name"], calls[0]["arguments"]
    return None, {}


def _strings(items):
    return isinstance(items, list) and items and all(isinstance(x, str) and x.strip() for x in items)


def parse_call(call):
    invalid = (None, {})
    if not isinstance(call, dict) or call.get("type") != "function":
        return invalid
    if not isinstance(call.get("id"), str) or not call["id"].strip():
        return invalid
    fn = call.get("function")
    if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), str):
        return invalid
    try:
        args = json.loads(fn["arguments"], object_pairs_hook=_unique_fields)
    except (ValueError, RecursionError):
        return invalid
    if not isinstance(args, dict):
        return invalid
    if fn.get("name") == "python" and "code" in args and args.keys() <= {"monitor", "code", "views"}:
        monitor = args.get("monitor")
        if monitor is not None:
            if not isinstance(monitor, dict) or not monitor.keys() <= {"instruction", "views"}:
                return invalid
            views = monitor.get("views", ["head"])
            if not _strings([monitor.get("instruction")]) or not _strings(views) or not set(views) <= set(CAMS):
                return invalid
        if not isinstance(args["code"], str) or not args["code"].strip():
            return invalid
        if "views" in args:
            try:
                select_views(args["views"])
            except ValueError:
                return invalid
        return "python", args
    if fn.get("name") == "skill" and args and args.keys() <= {"names", "files"}:
        return ("skill", args) if all(_strings(v) for v in args.values()) else invalid
    if fn.get("name") == "finish":
        args.setdefault("status", "done")
        if (
            args.keys() == {"status", "summary"}
            and args["status"] in ("done", "no_budget", "stuck", "keep_partial")
            and _strings([args["summary"]])
        ):
            return "finish", args
    return invalid


def wire_messages(history):
    """A decision is a standalone request. Native calls are consumed locally."""
    if [item["role"] for item in history] != ["system", "user"]:
        raise ValueError("模型输入只接受系统提示词和本轮用户消息")
    system, user = history
    return [
        {"role": "system", "content": system["content"][0]["text"]},
        {"role": "user", "content": user["content"]},
    ]


def _astra_request(model, messages, tools, max_tokens):
    """Astra combines function calls with low reasoning on the Responses endpoint."""
    system, user = messages
    content = [
        {"type": "input_text", "text": block["text"]} if block["type"] == "text" else
        {"type": "input_image", "image_url": block["image_url"]["url"]}
        for block in user["content"]
    ]
    payload = {
        "model": model, "input": [system, {"role": "user", "content": content}],
        "reasoning": {"effort": "low"}, "max_output_tokens": max_tokens,
        "stream": bool(tools), "store": False,
    }
    if tools:
        payload["tools"] = [{"type": "function", **tool["function"], "strict": False} for tool in tools]
    return payload


def _decode(response, model):
    if response.status_code != 200:
        hint = {
            401: "请检查 API Key",
            402: "请检查账户余额",
            403: "请检查模型权限",
            429: "已达到调用限制，请检查额度或稍后重试",
        }.get(response.status_code, "请求失败")
        raise RuntimeError(f"{model} HTTP {response.status_code}，{hint}。")
    try:
        data = response.json()
        choices = data["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError
        choice = choices[0]
        reason, raw = choice["finish_reason"], choice["message"]
        if not isinstance(raw, dict) or raw.get("role") != "assistant":
            raise ValueError
        content = raw.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError
    except (TypeError, KeyError, ValueError, RecursionError):
        raise RuntimeError(f"{model} 返回格式无效，停止后续执行。") from None
    if reason not in ("tool_calls", "stop"):
        raise RuntimeError(f"{model} 回复被截断或中止，停止后续执行。")
    reply = {"role": "assistant", "content": content}
    if reason == "tool_calls":
        candidate = {**reply, "tool_calls": raw.get("tool_calls")}
        if parse_calls(candidate):
            reply["tool_calls"] = [
                {"type": "function", "id": call["id"], "function": {
                    "name": call["function"]["name"], "arguments": call["function"]["arguments"],
                }}
                for call in candidate["tool_calls"]
            ]
    return reply


class ChatModel:
    """Only checks local configuration at startup. Each model call has a cancellable deadline."""

    lookahead = True

    def __init__(self, api_key, *, model=None, transport=None, timeout=90.0):
        self.model = model or selected_model()
        self._gpt = is_gpt(self.model)
        key = api_key.strip()
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise ValueError(f"请设置有效的{'OpenAI' if self._gpt else '智谱'} API Key。")
        self._key = key
        self._transport = transport
        self._timeout = timeout

    async def _post(self, payload, cancel, on_prefix, timeout):
        async with (
            httpx.AsyncClient(
                transport=self._transport, trust_env=False, follow_redirects=False, timeout=timeout
            ) as client,
            asyncio.timeout(timeout),
        ):
            if cancel.is_set():
                return None
            reader, url = (read_astra, RESPONSES_ENDPOINT) if self._gpt else (read_response, ENDPOINT)
            request = asyncio.create_task(reader(client, url, {"Authorization": f"Bearer {self._key}"}, payload, on_prefix))
            try:
                while not cancel.is_set():
                    done, _ = await asyncio.wait({request}, timeout=0.05)
                    if done:
                        return request.result()
                return None
            finally:
                if not request.done():
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)

    def _complete(self, history, cancel, tools, max_tokens, on_prefix=None, timeout=None):
        if cancel.is_set():
            return None
        messages = wire_messages(history)
        if self._gpt:
            payload = _astra_request(self.model, messages, tools, max_tokens)
        else:
            payload = {
                "model": self.model, "messages": messages, "stream": bool(tools),
                "max_tokens": max_tokens, "reasoning_effort": "low",
                "thinking": {"type": "enabled", "clear_thinking": True},
            }
            if tools:
                payload.update(tools=tools, tool_choice="auto", tool_stream=True)
        trace = current.get()
        if trace:
            trace.save(trace.request, payload, self._key)
        started = time.monotonic()
        try:
            response = asyncio.run(self._post(payload, cancel, on_prefix, timeout or self._timeout))
        except (TimeoutError, httpx.TimeoutException):
            raise Dropped(f"{self.model} 请求超时") from None
        except httpx.HTTPError as exc:
            if trace:
                trace.info["transport_error"] = type(exc).__name__
            raise Dropped(f"{self.model} 连接失败") from None
        finally:
            if trace:
                trace.info["elapsed_ms"] = round((time.monotonic() - started) * 1000)
        if trace and response is not None:
            trace.save(trace.response, response)
        if response is None or cancel.is_set():
            return None
        return _decode(response, self.model)

    def generate(self, history, cancel, *, tools, max_tokens=4096, on_prefix=None):
        return self._complete(history, cancel, tools, max_tokens, on_prefix)

    def answer(self, history, cancel, *, timeout, max_tokens=2048):
        """Plain text for a side question with pictures. None when cancelled."""
        reply = self._complete(history, cancel, None, max_tokens, timeout=timeout)
        return reply and (reply["content"] or "")

    def compress(self, history, cancel, *, max_tokens=2048):
        # Text-only conversation compression. No robot tools or images.
        if any(len(m["content"]) != 1 or m["content"][0]["type"] != "text" for m in history):
            raise ValueError("压缩只接受文本")
        reply = self._complete(history, cancel, None, max_tokens)
        if not reply:
            return ""
        if reply.get("tool_calls"):
            raise ValueError("压缩回复不能包含工具调用")
        return reply["content"] or ""


GLMModel = ChatModel
