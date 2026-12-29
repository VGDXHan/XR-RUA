"""Private, per-call archives. Never persist HTTP headers."""

import base64
import json
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime

current = ContextVar("model_trace", default=None)


def pretty(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def readable(data):
    if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
        return pretty(data)
    lines = []
    for choice in data["choices"]:
        msg = choice.get("message") or {}
        for field in ("reasoning_content", "content"):
            if msg.get(field):
                lines.extend([f"[{field}]", str(msg[field])])
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            args = fn["arguments"]
            try:
                parsed = json.loads(args)
            except (ValueError, TypeError):
                parsed = None
            if (
                fn["name"] == "python"
                and isinstance(parsed, dict)
                and isinstance(parsed.get("code"), str)
            ):
                args = parsed["code"]
            lines.extend([f"[{fn['name']}]", str(args)])
    return "\n".join(lines) or pretty(data)


class Trace:
    def __init__(self, path, notify):
        self.path = path
        self.notify = notify
        self.key = ""
        self.info = {"started": datetime.now().astimezone().isoformat()}
        self.failed = False

    def write(self, name, data):
        self.path.mkdir(mode=0o700, exist_ok=True)
        if isinstance(data, str):
            if self.key:
                data = data.replace(self.key, "[REDACTED]")
            data = data.encode()
        (self.path / name).write_bytes(data)

    def save(self, fn, *args):
        try:
            fn(*args)
        except Exception as exc:  # noqa: BLE001 - keep logging failures isolated
            # Logging must never change control flow, including during cancellation.
            if not self.failed:
                self.failed = True
                self.notify(f"本轮日志不完整 · {type(exc).__name__}")

    def request(self, payload, key):
        self.key = key
        self.write("request.json", pretty(payload))
        system, user = payload["input"] if "input" in payload else payload["messages"]
        parts = ["[system]\n", system["content"], "\n\n[user]\n"]
        index = 0
        for block in user["content"]:
            if block["type"] in ("text", "input_text"):
                parts.append(block["text"])
            else:
                index += 1
                name = f"images/{index:02d}.jpg"
                (self.path / "images").mkdir(mode=0o700, exist_ok=True)
                url = block["image_url"] if block["type"] == "input_image" else block["image_url"]["url"]
                self.write(name, base64.b64decode(url.split(",", 1)[1]))
                parts.append(f"\n[{name}]")
        if "tools" in payload:
            parts.extend(["\n\n[tools]\n", pretty(payload["tools"])])
        self.write("prompt.txt", "".join(parts))

    def response(self, response):
        self.info["http_status"] = response.status_code
        body = response.content.replace(self.key.encode(), b"[REDACTED]")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            self.write("response.bin", body)
            self.write("output.txt", body.decode(errors="replace"))
            return
        self.write("response.json", body)
        if isinstance(data, dict):
            self.info["usage"] = data.get("usage")
        try:
            output = readable(data)
        except (KeyError, TypeError, AttributeError):
            output = pretty(data)
        self.write("output.txt", output)

    def finish(self):
        self.write("execution.json", pretty(self.info))


@contextmanager
def archive(path, notify, cancel):
    trace = Trace(path, notify)
    token = current.set(trace)
    try:
        yield trace.info
    except Exception as exc:
        trace.info.update(status="error", error=str(exc), error_type=type(exc).__name__)
        raise
    finally:
        current.reset(token)
        if cancel.is_set():
            trace.info["status"] = "cancelled"
        trace.info.setdefault("status", "completed")
        trace.save(trace.finish)
