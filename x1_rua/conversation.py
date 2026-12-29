"""One workbench conversation, independent of task kernels and the physical scene."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from threading import Event
from uuid import uuid4

from .agent.inbox import native_question
from .model import message
from .prompts import read
from .session_state import ObjectIds, SessionWriter, capture
from .view_selection import STATE_VIEWS

WINDOW = 128 * 1024
INPUT_LIMIT = WINDOW - 4096 - 4096  # Main completion and estimation margin.
COMPRESS_AT = 0.80
KEEP_RECENT = 4


def _now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def estimate_tokens(request, tools):
    """Estimate the assembled request once, including tool schemas and actual image blocks."""
    pieces = [_json(tools)]
    overhead = 0
    for item in request:
        overhead += 8
        for block in item["content"]:
            if block["type"] == "image_url":
                # Budget per view, never per base64 byte.
                overhead += 384
            else:
                pieces.append(block["text"])
    text = "\n".join(pieces)
    # Calibrated against GLM reported prompt_tokens for 109 archived multimodal requests.
    words = sum(len(w) for w in re.findall(r"[a-zA-Z0-9_\s]+", text))
    return overhead + (3 * words + 8 * (len(text) - words) + 9) // 10


def _action(call):
    """An RPC can return successfully before the actual motion has completed."""
    if call.get("status") == "COMPLETED":
        if call.get("dry_run"):
            return {**call, "status": "DRY_RUN"}
        if call.get("submitted"):
            return {**call, "status": "SUBMITTED"}
    return call


def _without_latest_python(data):
    result = dict(data)
    calls = []
    for call in data.get("tool_calls", ()):
        if call["name"] == "python":
            call = {k: v for k, v in call.items() if k not in ("arguments", "feedback")}
        calls.append(call)
    if calls:
        result["tool_calls"] = calls
    if data.get("tool") == "python":
        result.pop("arguments", None)
    for key in ("partial_code", "feedback", "output"):
        result.pop(key, None)
    return result


def _finish_display(data, task_summary):
    """Match the workbench: an accepted finish supplies the sole visible reply."""
    calls = data.get("tool_calls")
    if (
        not calls
        or calls[-1]["name"] != "finish"
        or calls[-1].get("status") != "completed"
    ):
        return data, task_summary

    finish = calls[-1]
    answer = finish["arguments"]["summary"]
    copies = (answer, "任务未完成 · " + answer)
    result = dict(data)
    result.pop("content", None)
    if result.get("tool") == "finish":
        result.pop("tool")
        result.pop("arguments", None)
    if result.get("feedback") in copies:
        result.pop("feedback")
    if finish.get("feedback") in copies:
        result["tool_calls"] = [
            *calls[:-1],
            {k: v for k, v in finish.items() if k != "feedback"},
        ]
    return result, "" if task_summary in copies else task_summary


class Conversation:
    """The decision thread owns the archive. Only immutable text goes to the worker."""

    def __init__(self, root: Path, session_id=None):
        self.id = session_id or uuid4().hex
        if not re.fullmatch("[0-9a-f]{32}", self.id):
            raise ValueError("无效会话编号")
        self.path = Path(root) / "conversations" / self.id
        self._meta = self.path / "session.json"
        self._archive = self.path / "turns.jsonl"
        self._state = {
            "tasks": [],
            "skills": [],
            "through": 0,
            "summary": "",
        }
        self._turns = []
        archive_end = None
        if session_id:
            self._state = json.loads(self._meta.read_text(encoding="utf-8"))
            if self._archive.exists():
                with self._archive.open("rb") as stream:
                    for line in stream:
                        if not line.endswith(b"\n"):
                            archive_end = stream.tell() - len(line)
                            break
                        self._turns.append(json.loads(line))
            for task in self._state["tasks"]:
                if task["status"] == "running":
                    task.update(status="interrupted", last=len(self._turns), summary="上次退出，未确认的动作状态未知")
        self.ids = ObjectIds()
        self.store = SessionWriter(self.path, self._state.get("snapshot"), archive_end)
        self.needs_review = bool(self.store.snapshot)
        self._active = None
        self._worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="rua-conversation"
        )
        self._stop = Event()
        self._pending = None
        self._attempted = self._state["through"]

    @staticmethod
    def list_sessions(root):
        sessions = []
        for path in (Path(root) / "conversations").glob("*/session.json"):
            meta = json.loads(path.read_text(encoding="utf-8"))
            sessions.append(
                {
                    "id": path.parent.name,
                    "title": meta["title"],
                    "updated": meta["updated"],
                    "task_count": len(meta["tasks"]),
                }
            )
        return sorted(sessions, key=lambda row: row["updated"], reverse=True)

    @property
    def title(self):
        return self._state.get("title", "")

    @property
    def next_turn(self):
        return len(self._turns) + 1

    def tasks(self):
        tasks = deepcopy(self._state["tasks"])
        for task in tasks:
            task["directory"] = Path(task["directory"])
        return tasks

    @property
    def skills(self):
        return tuple(self._state["skills"])

    @skills.setter
    def skills(self, names):
        self._state["skills"] = list(names)
        self._save()

    def _save(self, **changes):
        if not self._state["tasks"]:
            return
        self._state["updated"] = _now()
        self.store.submit(deepcopy(self._state), **changes)

    def recent_actions(self):
        """The last action-bearing decision, even when a final report followed it."""
        return next((item["data"]["actions"] for item in reversed(self._turns)
                     if item["data"].get("actions")), [])

    def checkpoint(self, physical):
        """Do not overwrite an unopened/offline session with another session's observation."""
        if not self._state["tasks"] or self.needs_review or physical is None:
            return
        scene = getattr(physical, "scene", None)
        if scene is not None and (snap := capture(scene, self.ids)):
            self._save(snapshot=snap)

    def start_task(self, directory: Path, instruction: str) -> int:
        tasks = self._state["tasks"]
        if not tasks:
            self.path.mkdir(mode=0o700, parents=True)
            self._state["title"] = instruction.partition("\n")[0]
        # A new explicit instruction supersedes an abandoned review. Never replay the old task.
        self.needs_review = False
        self._active = {
            "task": len(tasks) + 1,
            "directory": str(directory),
            "instruction": instruction,
            "messages": [],
            "status": "running",
            "summary": "",
            "first": self.next_turn,
            "time": _now(),
        }
        tasks.append(self._active)
        self._save()
        return self._active["task"]

    def user(self, text, turn, *, question=None):
        entry = {"turn": turn, "seq": self.next_turn, "text": text}
        if question:
            entry["question"] = question
        self._active["messages"].append(entry)
        self._save()

    def end_task(self, summary, status):
        self._active.update(summary=summary, status=status, last=len(self._turns))
        self._active = None
        self._save()

    def record(self, turn: int, data: dict, views: dict, snapshot=None):
        """Archive one adopted decision. Never save the request, hidden thinking or reference photos."""
        seq = self.next_turn
        names = [name for name in views if name in STATE_VIEWS]
        pictures = {name: views[name]["image_url"]["url"] for name in names}
        fields = (
            "content",
            "tool_calls",
            "status",
            "feedback",
            "actions",
            "calls",
            "statements",
            "output",
            "error",
            "readings",
            "partial_code",
            "tool",
            "arguments",
            "view_stamps",
            "post_motion_ns",
            "post_motion",
            "in_flight",
            "generation_cancelled",
            "reason",
            "stopped",
            "restarted",
        )
        detail = {key: data[key] for key in fields if key in data}
        if "actions" in detail:
            detail["actions"] = [_action(call) for call in detail["actions"]]
        if "view_stamps" in detail:
            detail["view_stamps"] = {
                k: v for k, v in detail["view_stamps"].items() if k in names
            }
        item = {
            "seq": seq,
            "task": self._active["task"],
            "turn": turn,
            "time": data.get("started", _now()),
            "views": names,
            "data": detail,
        }
        if snapshot:
            item["observation"] = snapshot.observation
            item["objects"] = deepcopy(snapshot.objects)
        item = deepcopy(item)
        self._turns.append(item)
        self._save(item=item, views=pictures, snapshot=snapshot if not self.needs_review else None)

    def update_actions(self, seq, calls):
        item = self._turns[seq - 1]
        item["data"]["actions"] = [deepcopy(_action(call)) for call in calls]
        self._save(revision=deepcopy(item))

    def _records(self, through=0, end=None):
        """Include cancelled tasks that ended before a model request, without inventing a turn."""
        boundary = self.next_turn if end is None else end
        for task in self._state["tasks"]:
            first, last = task["first"], task.get("last", len(self._turns))
            if last < first:
                if "last" in task and through < first <= boundary:
                    yield {
                        "task": task["task"],
                        "time": task["time"],
                        "turn": None,
                        "seq": None,
                        "views": [],
                        "data": {},
                    }
                continue
            yield from self._turns[max(through, first - 1) : min(last, boundary)]

    def _render(self, item, *, compressing=False, latest_turn=None):
        task = self._state["tasks"][item["task"] - 1]
        turn, seq, data = item["turn"], item["seq"], item["data"]
        label = (
            f"T{seq} · 任务 {item['task']} 第 {turn} 轮"
            if seq
            else f"任务 {item['task']} · 无模型轮次"
        )
        lines = [f"[{label} · {item['time']}]"]
        ended = seq is None or task.get("last") == seq
        if compressing or task is not self._active:
            if seq is None or task["first"] == seq:
                lines.append("用户：" + task["instruction"])
            for msg in task["messages"]:
                if msg["turn"] == turn or ended and msg["seq"] > task["last"]:
                    if "question" in msg:
                        lines.append("提问：" + msg["question"])
                    lines.append("用户：" + msg["text"])
        if item["views"]:
            timing = "（运动中，不能据此确认完成）" if data.get("in_flight") else ""
            lines.append("历史视图：" + "、".join(item["views"]) + timing)
        question = native_question(data)
        if question and any(
            msg["seq"] == seq + 1 and msg.get("question") == question
            for msg in task["messages"]
        ):
            # The on-disk receipt is from before the reply. Render its current state
            # without changing the original tool call or the user's words.
            *other, ask = data["tool_calls"]
            answered = "用户已回答，本次提问已完成"
            data = {**data, "tool_calls": [*other, {**ask, "feedback": answered}]}
            receipt = ask.get("feedback")
            if receipt and data.get("feedback", "").endswith(receipt):
                data["feedback"] = data["feedback"].removesuffix(receipt) + answered
        data = dict(data)
        # Full stdout stays on disk. The model sees its original feedback.
        if data.get("feedback"):
            data.pop("output", None)
        if data.get("tool_calls"):
            data.pop("tool", None)
            data.pop("arguments", None)
            replies = [
                c["feedback"] for c in data["tool_calls"] if c.get("feedback")
            ]
            if data.get("feedback") in replies or data.get("feedback") == "\n".join(
                replies
            ):
                data.pop("feedback", None)
        if task is self._active and turn == latest_turn:
            data = _without_latest_python(data)
        if ended:
            data, summary = _finish_display(data, task["summary"])
        if data:
            lines.append(_json(data))
        if ended:
            lines.append(f"任务结束（{task['status']}）{summary}")
        return "\n".join(lines)

    def _history(self, end, *, compressing=False, latest_turn=None):
        through = self._state["through"]
        lines = []
        if through:
            lines.append(f"[历史摘要 T1–T{through}]\n" + self._state["summary"])
        for item in self._records(through, end):
            lines.append(self._render(item, compressing=compressing, latest_turn=latest_turn))
        return "\n\n".join(lines)

    @property
    def task_number(self):
        return self._active["task"] if self._active else None

    def turn_number(self, turn):
        return self._active["first"] + turn - 1 if self._active else turn

    def measured_change(self, state, turn, now):
        """Only the immediately preceding action in this task can be compared to the live snapshot."""
        if not self._turns or turn == 1:
            return ""
        last = self._turns[-1]
        if last["task"] != self.task_number or last["turn"] != turn - 1:
            return ""
        data = last["data"]
        changed = [text for arm, text in data.get("post_motion", {}).items() if str(state[arm]) != text]
        if not changed:
            return ""
        age = (now - data["post_motion_ns"]) / 1e9
        return f"### 异常后实测（距本轮 {age:.2f} s，状态随后变化）\n" + "\n".join(changed)

    def _station_history(self):
        from .rap import history_turn

        through = self._state["through"]
        blocks = [f"### 历史摘要（前 {through} 轮）\n" + self._state["summary"]] if through else []
        for item in self._records(through):
            task = self._state["tasks"][item["task"] - 1]
            text, events = history_turn(item, task, task is self._active)
            blocks.append(text + "\n结果：\n" + events if events else text)
        return "\n\n".join(blocks)

    def context(self, *, latest_turn=None, station=False):
        history = self._station_history() if station else self._history(None, latest_turn=latest_turn)
        if not history:
            return ""
        header = "[History]" if station else "[会话历史 · 已记录的指令不再执行，物理状态以当前观测为准]"
        return header + "\n" + history

    def budget(self, request, tools, compress, log, *, cancel=None, ahead=False):
        """Return True only when the caller must rebuild the request with a new summary."""
        size = estimate_tokens(request, tools)
        over = size > INPUT_LIMIT
        if not ahead:
            if self._pending and self._pending.done() and self._publish(log):
                return True
            # The next main request is T. Keep T-4 through T-1 verbatim, plus T itself.
            end = len(self._turns) - KEEP_RECENT
            if self._active:
                for item in self._turns[self._active["first"] - 1:end]:
                    if any(call["status"] == "SUBMITTED" for call in item["data"].get("actions", ())):
                        end = item["seq"] - 1
                        break
            if (
                size >= INPUT_LIMIT * COMPRESS_AT
                and compress
                and not self._pending
                and end > self._attempted
                and not self._stop.is_set()
            ):
                prefix = self._history(end, compressing=True)
                messages = [
                    message("system", read("compression/conversation.md")),
                    message("user", prefix),
                ]
                self._attempted = end
                self._pending = self._worker.submit(compress, messages, self._stop)
                log(f"会话后台压缩 · T1–T{end}")
            if over and self._pending:
                while not self._pending.done():
                    if self._stop.wait(0.02) or (cancel and cancel.is_set()):
                        from .l0.device import Paused

                        raise Paused()
                if self._publish(log):
                    return True
        if over:
            raise ValueError(
                f"上下文预计 {size} tokens，超过输入预算 {INPUT_LIMIT}，未裁剪历史。"
            )
        return False

    def _publish(self, log):
        future, self._pending = self._pending, None
        if self._stop.is_set():
            return False
        try:
            summary = future.result().strip()
            if not summary:
                raise ValueError("摘要为空")
        except Exception as exc:  # noqa: BLE001 - failed worker must leave the original prefix in place
            log(f"会话压缩失败，保留原文 · {exc}")
            return False
        self._state.update(through=self._attempted, summary=summary)
        self._save()
        log(f"会话摘要已更新 · T1–T{self._attempted}")
        return True

    def close(self):
        self._stop.set()
        self._worker.shutdown(wait=False, cancel_futures=True)
        self.store.close()
