"""Retain the latest observation. Optional summaries use tool records only."""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from threading import Event

from .model import message

BATCH_TURNS = 4


def _measurements(text):
    # Preserve the value and unit. In particular, opening ratios are not distances.
    return {
        (Decimal(v), unit) for v, unit in re.findall(r"(-?\d+\.\d+)\s*(mm|cm|m\b|毫米|厘米|米)?", text)
    }


@dataclass(frozen=True)
class Entry:
    first: int
    last: int
    record: str
    last_error: str = ""


class History:
    def __init__(self, compress, prompt, log):
        self.latest = None
        self._entries = []
        self._compress = compress
        self.compression_prompt = prompt
        self._log = log
        self._stop = Event()
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-history") if compress else None
        )
        self._pending = None
        self._retry_after = 0

    def append(self, turn, response, *, code=None, calls=(), readings=(), error=None):
        """Keep the submitted cell for one decision only, outside the compression input."""
        self.latest = {**response, "code": code} if code else response
        if self._executor is None:
            return
        result = response["content"][0]["text"]
        # Do not feed target coordinates from source code or tracebacks back as observations.
        last_error = next((c["error"] for c in reversed(calls) if c.get("error")), "")
        if error and error.strip():
            result = result.removesuffix(error[-1000:]).strip()
            last_error = error.strip().splitlines()[-1][:300]
        if last_error:
            last_error = f"T{turn} error: {last_error}"
        extra = [v for v in readings if v and v not in result]
        if extra:
            result += "\n" + "\n".join(extra)[-3600:]
        images = len(response["content"]) - 1
        if images:
            result += f"\n[{images} image(s) shown to policy]"
        actions = ", ".join(c["name"] for c in calls) or "no robot calls"
        record = f"Turn {turn} ({actions})\nObserved result: {result}\n{last_error}".strip()
        self._entries.append(Entry(turn, turn, record, last_error))
        self._advance()

    def summary(self):
        """Only an explicitly enabled, completed summary can supplement the latest observation."""
        self._advance()
        if self._entries and self._entries[0].first != self._entries[0].last:
            return self._entries[0].record
        return ""

    def _advance(self):
        if self._executor is None or not self._entries or self._stop.is_set():
            return
        newest = self._entries[-1].last
        if self._pending is not None:
            future, count, end, data = self._pending
            # Always show the last tool result (especially a wrist image) at least once.
            if not future.done() or newest == end:
                return
            self._pending = None
            try:
                text = future.result().strip()
                if not text or any(tag in text for tag in ("<|", "<tool_call", "<function=", "<think>")):
                    raise ValueError("压缩结果为空或含模型控制标记")
                if len(text) >= len(data) or not _measurements(text).issubset(_measurements(data)):
                    raise ValueError("记录未缩短，或包含原文没有的数值或单位")
            except Exception as exc:  # noqa: BLE001 - a background failure must never discard policy input
                self._failed(newest, end, exc)
                return
            record = f"[Execution history, turns 1–{end}]\n{text}"
            errors = (e.last_error for e in reversed(self._entries[:count]) if e.last_error)
            last_error = next(errors, "")
            if last_error and last_error not in text:
                record += "\n" + last_error
            self._entries[:count] = [Entry(1, end, record, last_error)]
            self._log(f"历史压缩完成 · 已替换第 1～{end} 轮")

        # The only multi-turn entry, if present, is the previous cumulative record.
        first = self._entries[0]
        count = BATCH_TURNS + int(first.first != first.last)
        if len(self._entries) < count or newest < self._retry_after:
            return
        prefix = self._entries[:count]
        end = prefix[-1].last
        data = "\n\n".join(entry.record for entry in prefix)
        # Only detached text crosses the worker boundary. No kernel, images or live state.
        request = [message("system", self.compression_prompt), message("user", data)]
        try:
            future = self._executor.submit(self._compress, request, self._stop)
        except RuntimeError as exc:
            self._failed(newest, end, exc)
            return
        self._pending = future, count, end, data
        self._log(f"后台压缩 · 第 1～{end} 轮")

    def _failed(self, newest, end, exc):
        self._retry_after = newest + BATCH_TURNS
        self._log(f"历史压缩失败 · 第 1～{end} 轮保留原记录，稍后重试 · {exc}")

    def close(self):
        self._stop.set()
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
