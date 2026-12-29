"""Read-only decision viewer. Use the actual request, never reconstructed camera poses."""

import json
import re
from datetime import datetime
from functools import lru_cache

from ..agent.events import read_events
from ..config import CAMS
from ..view_selection import CAMERA_LABEL

CAMERA = {
    "head": "头部",
    "left_wrist": "左腕",
    "right_wrist": "右腕",
    "left": "左腕",
    "right": "右腕",
}


@lru_cache(maxsize=192)
def _read(path, mtime_ns, size):
    data = json.loads(path.read_bytes())
    return data if isinstance(data, dict) else {}


def read_json(path):
    try:
        if path.is_symlink():
            return {}
        info = path.stat()
        return _read(path, info.st_mtime_ns, info.st_size)
    except (OSError, ValueError):
        # A pending response or execution record may still be getting written.
        return {}


def _look_labels(calls):
    names = []
    for call in calls:
        if call["name"] != "look" or call.get("error"):
            continue
        args = call.get("args", "")
        if "tile=True" in args:
            names.append("拼图")
        elif args.startswith("'all',"):
            names.extend(CAMS)
        elif match := re.match(r"^'(\w+)',", args):
            names.append(match[1])
        else:
            return []
    return names[-3:]


def _inputs(request, images, previous):
    messages = request.get("input", request.get("messages", []))
    if not messages:
        return {"system": "", "input": "", "images": []}
    system, user = messages
    parts = user["content"]
    text = ""
    pinned = []
    references = []
    pinned_start = 0
    initial = []
    latest = []
    projections = []
    current = []
    view = camera = reference = None
    for i, block in enumerate(parts):
        if block.get("type") in ("text", "input_text"):
            text += block["text"]
            marker = re.fullmatch(r"\[3D\] (XY|YZ|ISO)", block["text"].strip())
            view = marker[1] if marker else None
            lens = CAMERA_LABEL.fullmatch(block["text"].strip())
            camera = lens[1] if lens else None
            reference = re.match(r"^\[Reference\] (.+)", block["text"].strip())
            if block["text"].strip().startswith("[Task Memory]"):
                labels = re.findall(r"^初始图片：(.+)$", block["text"], re.MULTILINE)
                pinned = labels[-1].split(", ") if labels else []
                pinned_start = i + 1
            continue
        uri = block["image_url"] if block.get("type") == "input_image" else block.get("image_url", {}).get("url", "")
        if not uri.startswith(("data:image/jpeg;base64,", "data:image/png;base64,")):
            continue
        key = images.setdefault(uri, len(images))
        if reference:
            name = reference[1].split(" · ", 1)[0]
            references.append({"key": key, "label": "参考 " + name, "initial": False, "reference": True})
            reference = None
        elif camera:
            current.append({"key": key, "label": CAMERA[camera], "initial": False, "camera": camera})
            camera = None
        elif view:
            label = {"XY": "俯视 XY", "YZ": "正视 YZ", "ISO": "等轴测 ISO"}[view]
            projections.append({"key": key, "label": label, "initial": False, "view": view})
            view = None
        elif 0 <= i - pinned_start < len(pinned):
            initial.append(
                {
                    "key": key,
                    "label": CAMERA.get(pinned[i - pinned_start], pinned[i - pinned_start]),
                    "initial": True,
                }
            )
        else:
            latest.append({"key": key, "initial": False})

    names = _look_labels(previous.get("calls", []))
    for i, picture in enumerate(latest):
        label = (
            CAMERA.get(names[i], names[i])
            if len(names) == len(latest)
            else f"附图 {i + 1}"
        )
        picture["label"] = label
    return {
        "system": system["content"],
        "input": text,
        "images": references + initial + latest + current + projections,
        "tools": json.dumps(request.get("tools"), ensure_ascii=False, indent=2)
        if request.get("tools")
        else "",
    }


def _reply(response, execution):
    output = []
    choices = response.get("choices")
    for choice in choices if isinstance(choices, list) else ():
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            continue
        if isinstance(message.get("content"), str) and message["content"].strip():
            output.append({"name": "text", "body": message["content"]})
        calls = message.get("tool_calls")
        for call in calls if isinstance(calls, list) else ():
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                continue
            name, arguments = fn.get("name", "tool"), fn.get("arguments", "")
            try:
                args = json.loads(arguments)
                body = (
                    args["code"]
                    if name == "python"
                    else json.dumps(args, ensure_ascii=False, indent=2)
                )
            except (TypeError, KeyError, ValueError):
                body = str(arguments)
            output.append({"name": str(name), "body": str(body)})
    if not output and execution.get("content"):
        output.append({"name": "text", "body": execution["content"]})
    if not any(block["name"] != "text" for block in output):
        calls = execution.get("tool_calls", [])
        if not calls and execution.get("tool"):
            calls = [{"name": execution["tool"], "arguments": execution.get("arguments", {})}]
        for call in calls:
            args = call["arguments"]
            body = args.get("code") if isinstance(args, dict) and call["name"] == "python" else None
            output.append({"name": call["name"], "body": body or json.dumps(args, ensure_ascii=False)})
        if calls and execution.get("streaming"):
            output[-1]["streaming"] = True
    return output


def _exchange(folder, images, previous, execution):
    # The live X1 transcript only needs output and timing. Do not load camera payloads.
    request = read_json(folder / "request.json") if images is not None else {}
    response = read_json(folder / "response.json")
    source = read_json(folder / "execution.json")
    usage = response.get("usage") or source.get("usage") or {}
    return {
        **(_inputs(request, images, previous) if images is not None else {}),
        "output": _reply(response, execution),
        "tokens": usage.get("total_tokens") if isinstance(usage, dict) else None,
        "ms": source.get("elapsed_ms"),
        "model": request.get("model"),
    }


def _start(record):
    try:
        return datetime.fromisoformat(record["started"]).timestamp()
    except (KeyError, ValueError, TypeError):
        return None


def code_block(code):
    """Only a nonempty first-line comment names a Python block. Keep the original for execution and copying."""
    first, _, body = code.partition("\n")
    first = first.lstrip()
    if first.startswith("#") and (title := first.lstrip("#").strip()):
        return title, body
    return "", code


def tool_title(name, args, code):
    if name == "finish":
        return "报告完成" if args.get("status", "done") == "done" else "提前结束"
    labels = {"skill": "读取技能手册", "ask": "询问用户"}
    if name in labels:
        return labels[name]
    return (code_block(code)[0] or "执行代码") if code else "等待决策"


def collect(directory, *, policy="", live=False):
    """Build only the fields shown in the viewer. Never serve a log directory."""
    directory = directory.resolve()
    report = read_json(directory / "report.json")
    logs = directory / "logs"
    sessions = sorted(p for p in logs.glob("*") if p.is_dir() and p.resolve() == p)
    session = sessions[-1] if sessions else None
    return _collect_session(session, report, policy, live, images={})


def transcript_rows(session, *, live):
    """Read the exact session provided by the workbench, even with simultaneous runs."""
    if session.is_symlink():
        return []
    return _collect_session(session.resolve(), {}, "", live, images=None)["rounds"]


def _ticket_result(action, tickets):
    ticket = tickets.get(action.get("id"))
    if not ticket or not action.get("submitted"):
        return action
    if "finding" in ticket:
        return dict(action, submitted=False, finding=ticket["finding"])
    return dict(action, status=ticket["status"], submitted=False,
                result=ticket.get("result", ""), reason=ticket.get("reason", ""))


def _collect_session(session, report, policy, live, images):
    rows = []
    grasp_plan = report.get("grasp_plan", {})
    requests, decisions, active = {}, {}, {}
    checks, rejected, units, tickets = {}, {}, {}, {}
    received = {}
    if session and not (session / "events.jsonl").is_symlink():
        for seq, item in enumerate(read_events(session / "events.jsonl")):
            kind = item["event"]
            if kind == "request" and item["kind"] == "main":
                requests[item["turn"]] = item["seconds"]
            if kind == "check":
                checks.setdefault(item["turn"], {})[item["unit"]] = {
                    "id": item["unit"], "check_id": item.get("check"), "check": item["status"]
                }
            if kind == "lookahead_discarded":
                rejected[item["source"]] = item["reason"]
            if kind == "grasp_plan":
                grasp_plan = item["plan"]
            if kind == "decision":
                decisions[item["turn"]] = item
            if kind == "unit":
                units.setdefault(item["turn"], {})[item["unit"]] = {
                    "id": item["unit"], "line": item["line"], "call_index": item.get("call_index", 0),
                    "status": "RUNNING",
                }
            if kind == "unit_end":
                unit = units.get(item["turn"], {}).get(item["unit"])
                if unit:
                    unit.update(status="FAILED" if item["error"] else "COMPLETED", error=item["error"])
            if kind in ("motion_ticket", "find_ticket"):
                tickets[item["rpc"]] = item
                received[item["rpc"]] = seq
            if kind == "rpc":
                if item["rpc"] not in tickets:
                    received[item["rpc"]] = seq
                active.setdefault(item["turn"], {})[item["rpc"]] = {
                    "name": item["tool"],
                    "statement_id": item.get("statement"),
                    "line": item.get("line"),
                    "status": item["status"],
                    "id": item["rpc"],
                    **item.get("receipt", {}),
                }
    folders = (
        []
        if not session
        else sorted(
            p
            for p in session.glob("round_*")
            if re.fullmatch(r"round_\d+", p.name) and p.resolve() == p
        )
    )
    previous, origin = {}, None
    for path in folders:
        turn = int(path.name[6:])
        execution = read_json(path / "execution.json")
        decision = decisions.get(turn, {})
        expected = f"round_{turn - 1:03d}/lookahead"
        progress = read_json(path / "progress.json") if not execution else {}
        reused = (execution.get("source") or decision.get("source") or progress.get("source")) == expected
        folder = session / expected if reused else path
        if folder.resolve() != folder:
            continue
        record = execution or progress
        exchange = _exchange(folder, images, previous, record)
        started = _start(execution)
        if origin is None:
            origin = started
        fallback = started - origin if started and origin else 0
        start = requests.get(turn, decision.get("seconds", fallback))
        actions = execution.get("actions") or list(active.get(turn, {}).values())
        statements = execution.get("statements") or list(units.get(turn, {}).values())
        if not execution:
            for unit in statements:
                unit.update(checks.get(turn, {}).get(unit["id"], {}))
        if tickets:
            # A submitted motion can outlive its turn. Never mutate cached execution records.
            actions = [_ticket_result(action, tickets) for action in actions]
            if images is None:
                actions.sort(key=lambda a: received.get(a.get("id"), 0))
        code = next(
            (
                block["body"]
                for block in exchange["output"]
                if block["name"] == "python"
            ),
            "",
        )
        status = execution.get("status") or ("executing" if decision or progress or actions else "waiting")
        if (report or not live) and not execution:
            status = "incomplete"
        row = {
            **exchange,
            "turn": turn,
            "live": live,
            "start": start,
            "decision": decision.get("seconds"),
            "reused": reused,
            "title": "调用无效" if status == "invalid_call" else tool_title(
                record.get("tool"), record.get("arguments") or {}, code
            ),
            "tool_calls": record.get("tool_calls", []),
            "status": status,
            "actions": actions,
            "duration": execution.get("execution_seconds"),
            "next_views": execution.get("next_views"),
            "feedback": execution.get("feedback") or execution.get("output") or "",
            "error": execution.get("error") or (statements[-1].get("error", "") if statements else ""),
            "statements": statements or list(checks.get(turn, {}).values()),
        }
        ahead = path / "lookahead"
        if images is not None and ahead.is_dir() and not ahead.is_symlink():
            ahead_info = read_json(ahead / "execution.json")
            row["ahead"] = _exchange(ahead, images, execution,
                                     ahead_info if ahead_info.get("tool") else read_json(ahead / "progress.json"))
            if reason := rejected.get(f"{path.name}/lookahead"):
                row["ahead"]["discard_reason"] = reason
        rows.append(row)
        previous = execution

    for i, row in enumerate(rows):
        if "ahead" in row:
            used = i + 1 < len(rows) and rows[i + 1]["reused"]
            row["ahead"]["status"] = (
                "已采用"
                if used
                else (
                    "待核对" if live and i + 1 == len(rows) and not report
                    and not row["ahead"].get("discard_reason") else "未采用"
                )
            )
    return {
        "policy": report.get("policy")
        or policy
        or (rows[0]["model"] if rows else None),
        "rounds": rows,
        "grasp_plan": grasp_plan,
        "images": list(images or {}),
        "session": session.name if session else "",
        "result": report.get("success"),
        "seconds": report.get("duration_s"),
        "elapsed": report.get("wall_seconds", report.get("duration_s")),
        "reason": report.get("stop_reason"),
        "live": live and not report,
        "task": report.get("task", "cocktail"),
    }
