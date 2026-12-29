"""Render a station decision from existing evidence, without changing the archive or tool gates."""

import ast
import json
import math
import re

from .config import ARMS, CAMS

_STATUS = {
    "COMPLETED": "成功",
    "DRY_RUN": "试算",
    "SUBMITTED": "已提交",
    "FAILED": "失败",
    "INTERRUPTED": "中断",
    "SKIPPED": "跳过",
    "CANCELLED": "取消",
    "QUEUED": "排队中",
    "RUNNING": "运行中",
}
_CALL_STATUS = {
    "completed": "成功",
    "tool_error": "报错",
    "interrupted": "中断",
    "invalid_call": "无效调用",
    "skipped": "跳过",
}
_ARM_LABELS = {"left": "左臂", "right": "右臂"}


def _fields(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _round(value):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 3) if math.isfinite(value) else str(value)
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def _xyz(value):
    return "null" if value is None else _fields([round(float(v), 3) + 0.0 for v in value])


def declarations(task):
    """Static robot declarations: body, frames/TF sources, devices, and hardware capabilities."""
    device_rows = [
        "### 设备与硬件能力",
        "设备路径 | 角色 | 硬件能力",
        "X1/head | 头部相机 head | RGB、深度测量",
    ]
    for arm in ARMS:
        label = _ARM_LABELS.get(arm, arm)
        device_rows.append(f"X1/{arm} | {label} {arm} / 夹爪 / 腕相机 {arm}_wrist | 6-DoF 运动、夹持、RGB、持物竖直下放时可调速")
    return "\n\n".join([
        "[Robot Declarations]\n" + task.prompts.frames,
        "\n".join(device_rows),
    ])


def _restrictions(frames, missing):
    frames = frames or {}
    missing_set = set(missing)
    rows = []
    for name in CAMS:
        path = "X1/head" if name == "head" else f"X1/{name.split('_')[0]}/{name}"
        cam_limits = []
        if name in missing_set:
            cam_limits.append("RGB（缺少同步图像）")
        if name == "head" and "head" in frames and frames["head"].depth is None:
            cam_limits.append("深度测量（缺少当前深度）")
        if cam_limits:
            rows.append(f"- {path}：{'、'.join(cam_limits)}")
    return rows


def observations(robot, state, frame, held, details, *, task=None, frames=None, missing=(), cam_poses=()):
    """Dynamic live observations: dynamic TF, tracked objects, arm state, restrictions."""
    live = robot.live_scene
    relations = getattr(frame, "relations", None)
    if relations is not None:
        held = relations.held
    ids = getattr(robot, "object_ids", None)
    public = ids.public if ids else lambda key: key
    sections = []
    alerts = []
    tf_lines = []
    if frame is not None:
        if not frame.world.table:
            alerts.append("- 桌面未识别（无法接触下放）")
        positions = frame.world.body_joints
        if "lift_joint" in positions:
            transform = robot.plan.kin.transform("base_link", "lift_link", positions)
            tf_lines.append("- base_link → lift_link：平移 " + _xyz(transform[:3, 3]))
        if "head_yaw_joint" in positions or "head_pitch_joint" in positions:
            yaw = round(math.degrees(positions.get("head_yaw_joint", 0.0)), 1) + 0.0
            pitch = round(math.degrees(positions.get("head_pitch_joint", 0.0)), 1) + 0.0
            tf_lines.append(f"- lift_link → head_pitch_link：yaw={yaw:.1f}° pitch={pitch:.1f}°")
    else:
        alerts.append("- 实时场景未就绪")
    for pose in cam_poses:
        tf_lines.append(f"- {pose}")
    if tf_lines:
        sections.append("\n".join(["### 动态 TF", *tf_lines]))
    if frame is not None:
        obj_lines = ["### 跟踪对象"]
        if frame.items:
            for key, obj in frame.items.items():
                status = obj.get("attached") or ("可见" if obj.get("visible") else obj.get("reason") or "不可见")
                if obj.get("remembered"):
                    status = "仅供避障"
                elif obj.get("source") == "released":
                    status = "松爪后位置待复核"
                elif obj.get("source") == "occluded":
                    status = "被遮挡"
                model = getattr(frame, "models", {}).get(key)
                view = model.public() if model else obj
                obj_lines.append(f"{public(key)} {obj['label']} {status} 中心={_xyz(view.get('center'))} 尺寸={_xyz(view.get('size'))}")
                if model:
                    if obj.get("attached"):
                        source, stamp = "关节反馈", model.pose.stamp
                    else:
                        source, stamp = model.camera, model.identity.last_confirmed_stamp
                        if obj.get("depth_source") == "lingbot":
                            source += "/LingBot-Depth"
                    detail = f"  来源={source} t={stamp:.6f}s 几何v{model.revision}"
                    if missing_parts := view["geometry_missing"]:
                        detail += " 未确认=" + ",".join(missing_parts)
                        if view["size"] is None:
                            for field, label in (("top", "顶部"), ("bottom", "底部")):
                                if view[field] is not None:
                                    detail += f" {label}={_xyz(view[field])}"
                    obj_lines.append(detail)
        else:
            obj_lines.append("无")
        sections.append("\n".join(obj_lines))
    arm_lines = [
        "### 执行器实测",
        "手臂 | 抓取点 | pitch yaw roll | 开度 | 指令开度 | effort | holding 接触估计 | 夹距 mm | 持物绑定",
    ]
    notes = []
    for arm in ARMS:
        s = state[arm]
        key = public(held[arm][0]) if arm in held else "null"
        gap = "null" if s.width_m is None else f"{1000*s.width_m:.1f}"
        effort = "null" if s.effort is None else f"{s.effort:.4g}"
        arm_lines.append(f"{arm} | {_xyz(s.at)} | {_xyz(s.angles)} | {s.gripper:.3f} | {s.goal:.3f} | "
                         f"{effort} | {_fields(s.holding)} | {gap} | {key}")
        if arm in held and s.holding is not True:
            notes.append(f"- {arm} 绑定仍在，实测未确认持物")
        elif arm not in held and s.holding is True:
            notes.append(f"- {arm} 有接触，身份、抓握关系及原位未确认")
    arm_lines.extend(notes)
    sections.append("\n".join(arm_lines))
    physical_state = relations or live
    if physical_state and (homes := getattr(physical_state, "homes", {}).copy()):
        home_lines = ["### 物体原位"]
        for key, home in homes.items():
            home_lines.append(f"- {public(key)}：first_pickup_center={_xyz(home)}，last_pickup_center={_xyz(physical_state.last_homes.get(key))}")
        sections.append("\n".join(home_lines))
    if (frames is not None or missing) and (limits := _restrictions(frames, missing)):
        sections.append("\n".join(["### 当前受限", *limits]))
    if physical := getattr(robot.device, "physical", None):
        alerts.extend(f"- {line}" for line in physical.alerts())
    if details.strip():
        alerts.extend(f"- {line}" for line in details.strip().splitlines())
    if alerts:
        sections.insert(0, "\n".join(["### 状态提示", *alerts]))
    return "[Observations]\n" + "\n\n".join(sections)


def _format_dict(name, status, result):
    if result.get("reason"):
        text = str(result["reason"])
        if result.get("nearest") is not None and "最远" not in text:
            text += f"（最远可达 {_xyz(result['nearest'])}）"
        return text
    if status == "DRY_RUN" or result.get("dry_run") is True:
        if result.get("feasible") is True:
            parts = ["可行"]
            if result.get("clearance") is not None:
                parts.append(f"间距 {1000 * float(result['clearance']):.1f} mm")
            if result.get("closest"):
                parts.append(f"最近 {result['closest']}")
            if result.get("tilt") is not None:
                parts.append(f"倾角 {float(result['tilt']):.1f}°")
            return "，".join(parts)
        if result.get("feasible") is False:
            return "不可行" + (f"（最远可达 {_xyz(result['nearest'])}）" if result.get("nearest") is not None else "")
    if name == "goto":
        parts = []
        if result.get("err_mm") is not None and result.get("err_deg") is not None:
            parts.append(f"误差 {float(result['err_mm']):.1f} mm / {float(result['err_deg']):.1f}°")
        elif result.get("err_mm") is not None:
            parts.append(f"误差 {float(result['err_mm']):.1f} mm")
        if result.get("tilt") is not None:
            parts.append(f"倾角 {float(result['tilt']):.1f}°")
        if parts:
            return "，".join(parts)
    if name == "grasp":
        parts = []
        if result.get("attached") is not None:
            parts.append(f"绑定 {result['attached']}")
        if result.get("holding") is not None:
            parts.append(f"持物 {result['holding']}")
        if result.get("opening") is not None:
            parts.append(f"开度 {float(result['opening']):.3f}")
        if result.get("width_m") is not None:
            parts.append(f"夹距 {1000 * float(result['width_m']):.1f} mm")
        if result.get("attempts") is not None:
            parts.append(f"尝试 {result['attempts']} 次")
        if result.get("err_mm") is not None and result.get("err_deg") is not None:
            parts.append(f"误差 {float(result['err_mm']):.1f} mm / {float(result['err_deg']):.1f}°")
        if parts:
            return "，".join(parts)
    if name == "place" or name == "goto" and result.get("stop_reason"):
        parts = []
        if result.get("lowered_mm") is not None:
            parts.append(f"下放 {float(result['lowered_mm']):.1f} mm")
        if result.get("stop_reason"):
            parts.append(f"停止原因 {result['stop_reason']}，未松爪")
            parts.append(f"J2 负载下降 {result['j2_drop']:.2f}")
            followed = result["followed_mm"]
            parts.append("跟随位移未知" if followed is None else f"最近 10 mm 指令手降 {followed:.1f} mm")
        if result.get("opening") is not None:
            parts.append(f"开度 {float(result['opening']):.3f}")
        parts.append(f"绑定 {result.get('attached')}")
        return "，".join(parts)
    if name == "bind":
        parts = [f"绑定 {result.get('attached')}"]
        if result.get("width_m") is not None:
            parts.append(f"夹距 {1000 * float(result['width_m']):.1f} mm")
        return "，".join(parts)
    if name == "gripper":
        parts = []
        if result.get("opening") is not None:
            parts.append(f"开度 {float(result['opening']):.3f}")
        if result.get("holding") is not None:
            parts.append(f"持物 {result['holding']}")
        parts.append(f"绑定 {result.get('attached')}")
        return "，".join(parts)
    if name == "pour":
        parts = []
        if result.get("seconds") is not None:
            parts.append(f"{float(result['seconds']):.1f} s")
        if result.get("spout_off_deg") is not None:
            parts.append(f"嘴偏 {float(result['spout_off_deg']):.1f}°")
        if result.get("level") is not None:
            parts.append(f"液面 {float(result['level']):.2f}")
        if result.get("message"):
            parts.append(str(result["message"]))
        if parts:
            return "，".join(parts)
    trimmed = {k: _round(v) for k, v in result.items() if v is not None and k not in ("ticket", "status", "dry_run")}
    return _fields(trimmed) if trimmed else ""


def _parse_dict(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        pass
    # Earlier archives truncated repr(dict) at 480 chars, dropping the closing brace.
    for candidate in (text + "}", text.rsplit(", '", 1)[0] + "}"):
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, SyntaxError):
            continue
    return text


def evidence(action):
    if action.get("reason"):
        return str(action["reason"])
    if "finding" in action:
        f = action["finding"]
        if "refreshed" in f:
            details = [str(s) for s in (f.get("id"), f.get("label")) if s]
            details.append(f"refreshed={f['refreshed']}")
            if f.get("geometry_version") is not None:
                details.append(f"几何v{f['geometry_version']}")
            if f.get("refresh_reason"):
                details.append(f["refresh_reason"])
            if f.get("geometry_missing"):
                details.append("未确认=" + ",".join(f["geometry_missing"]))
            return "，".join(details)
        if f.get("found"):
            hit = f"命中 {f['id']} {f['label']}" if f.get("id") else f"命中 {f.get('label', '')}".strip()
            if "spout_deg" in f:
                angle = f["spout_deg"]
                hit += "，出液方向未确认" if angle is None else f"，出液方向 {angle:.1f}°"
            return hit
        reason = f"：{f['reason']}" if f.get("reason") else ""
        return f"未找到 {f.get('label', '')}{reason}".strip()
    result = action.get("result", "")
    if isinstance(result, str) and result.startswith("{"):
        result = _parse_dict(result)
    if isinstance(result, dict):
        return _format_dict(action.get("name", ""), action.get("status", ""), result)
    return str(result) if result else ""


def _clean_operation(text, arm):
    if not text:
        return ""
    cleaned = re.sub(r"^T\d+\s*·\s*", "", text)
    if arm:
        cleaned = re.sub(rf"^{re.escape(arm)}\s+", "", cleaned)
    return cleaned


def execution(data):
    """Compact, readable execution events keyed by source line rather than internal IDs."""
    actions = data.get("actions", ())
    statements = data.get("statements", ())
    line_of = {s["id"]: s["line"] for s in statements if "id" in s and "line" in s}
    lines, seen = [], {}
    error = (data.get("error") or "").strip().split("\n")[-1]
    action_labels = {}
    for a in actions:
        status = a["status"]
        line = line_of.get(a.get("statement_id"))
        loc = f"L{line}" if line is not None else ""
        call_name = f"{a['name']}({a['arm']})" if a.get("arm") else a["name"]
        action_labels[a["id"]] = f"{loc} {call_name}".strip()
        if (
            a["name"] in ("state", "things", "tracked_object")
            and status == "COMPLETED"
            and not a.get("reason")
            and not a.get("result")
            and "finding" not in a
        ):
            continue
        tags = []
        if "ticket" in a:
            tags.append(f"运动票据 #{a['ticket']}")
        if "find_ticket" in a:
            tags.append(f"查找票据 #{a['find_ticket']}")
        if a.get("sent"):
            tags.append("已下发")
        details = []
        if a["name"] == "wait" and status in ("INTERRUPTED", "FAILED"):
            pending = [action_labels.get(v["id"], v["name"]) for v in actions if "ticket" in v and v["status"] == "FAILED"]
            if pending:
                details.append("未完成 " + "、".join(pending))
        if op := _clean_operation(a.get("operation"), a.get("arm")):
            details.append(op)
        result = evidence(a)
        if result and result not in seen:
            kind = a.get("kind")
            details.append(error if error.endswith(": " + result) else f"{kind}: {result}" if kind else result)
            seen[result] = action_labels[a["id"]]
        elif result:
            details.append("同 " + seen[result])
        status_text = _STATUS.get(status, status)
        tag_text = f"（{'，'.join(tags)}）" if tags else ""
        prefix = f"{loc} " if loc else ""
        body = "，".join(details)
        lines.append(f"- {prefix}{call_name} {status_text}{tag_text}" + (f"：{body}" if body else ""))
    for status in ("SKIPPED", "CANCELLED", "QUEUED", "RUNNING"):
        refs = [f"L{s['line']}" if "line" in s else s["id"] for s in statements if s["status"] == status]
        if refs:
            lines.append(f"未执行（{_STATUS.get(status, status)}）：" + "、".join(refs))
    notices = []
    feedback = data.get("feedback") or ""
    if "[动作提示]\n" in feedback:
        after_notice = feedback.split("[动作提示]\n", 1)[1].split("[异常后双臂实测]", 1)[0]
        for line in after_notice.splitlines():
            line = line.strip()
            if line and line != error and not any(line == r or line.endswith(": " + r) for r in seen):
                notices.append(line)
    if error and not any(error == reason or error.endswith(": " + reason) for reason in seen):
        notices.append(error)
    lines.extend(notices)
    return "\n".join(lines)


def _numbered_code(selected, raw_code):
    lines = []
    if selected and all("code" in row for row in selected):
        for row in selected:
            code_lines = row["code"].splitlines() or [""]
            lines.append(f"  {row['line']}: {code_lines[0]}")
            for sub in code_lines[1:]:
                lines.append(f"     {sub}")
        return lines
    if raw_code:
        for idx, code_line in enumerate(raw_code.splitlines(), 1):
            lines.append(f"  {idx}: {code_line}")
    return lines


def history_turn(item, task, active):
    """One compact, human- and model-readable reference to an archived decision turn."""
    seq, turn, data = item["seq"], item["turn"], item["data"]
    header = f"### 第 {seq} 轮" if seq else "### 未执行轮次"
    lines = [header]
    ended = not seq or task.get("last") == seq
    if not active:
        if not seq or task["first"] == seq:
            lines.append("用户：" + task["instruction"])
        for msg in task["messages"]:
            if msg["turn"] == turn or (ended and msg["seq"] > (task.get("last") or 0)):
                lines.append("用户：" + msg["text"])
    calls = data.get("tool_calls", ())
    finished = calls and calls[-1]["name"] == "finish" and calls[-1]["status"] == "completed"
    if data.get("content") and not finished:
        lines.append("说明：" + data["content"])
    if data.get("in_flight"):
        lines.append("运动中观测")
    rows = {row["id"]: row for row in data.get("statements", ())}
    for call in calls:
        name, args = call["name"], call.get("arguments", {})
        call_status = _CALL_STATUS.get(call["status"], call["status"])
        if name == "python":
            if monitor := args.get("monitor"):
                lines.append("监测条件 " + monitor["instruction"])
            lines.append(f"执行 python（{call_status}）：")
            selected = [rows[k] for k in call.get("statements", ()) if k in rows]
            lines.extend(_numbered_code(selected, args.get("code", "")))
        elif name == "ask":
            answered = any(m.get("question") == args.get("question") and m["seq"] == seq + 1
                           for m in task["messages"])
            receipt = "用户已回答，本次提问已完成" if answered else call.get("feedback", "")
            question = args.get("question", "")
            lines.append("ask " + ("" if question in data.get("content", "") else question) + receipt)
        else:
            lines.append(f"{name}（{call_status}）" + _fields(args))
    if not calls and data.get("partial_code"):
        lines.extend(_numbered_code([], data["partial_code"]))
    elif not calls and data.get("tool"):
        lines.append(f"{data['tool']} " + _fields(data.get("arguments", {})))
    if ended and not finished:
        summary = task.get("summary", "").strip()
        lines.append(f"已中止：{summary}" if summary else "已结束")
    events = ""
    if data.get("actions") or any(c["name"] == "python" for c in calls) or data.get("error"):
        events = execution(data)
    elif not finished and (not calls or any(c["status"] not in ("completed", "skipped") for c in calls)):
        events = data.get("feedback", "")
    return "\n".join(lines), events
