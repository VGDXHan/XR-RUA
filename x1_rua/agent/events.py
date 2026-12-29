"""Best-effort operational events. Disk I/O never runs on a control thread."""

import json
from queue import Empty, Full, Queue
from threading import Thread
from time import monotonic_ns


class Timeline:
    def __init__(self, directory):
        self.path = directory / "events.jsonl"
        self.queue = Queue(maxsize=4096)
        self.start = monotonic_ns()
        self.incomplete = False
        self.worker = Thread(target=self._write, name="rua-events", daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def emit(self, event, **fields):
        try:
            self.queue.put_nowait({"event": event, "ns": monotonic_ns(), **fields})
        except Full:
            self.incomplete = True

    def _write(self):
        try:
            with self.path.open("x", encoding="utf-8", buffering=1) as stream:
                seq = 0
                while (data := self.queue.get()) is not None:
                    seq += 1
                    row = {
                        "version": 1,
                        "seq": seq,
                        "session": self.path.parent.name,
                        "seconds": round((data["ns"] - self.start) / 1e9, 6),
                        **data,
                    }
                    try:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    except (TypeError, ValueError, RecursionError, OverflowError):
                        # A malformed diagnostic must not suppress later motion or stop events.
                        self.incomplete = True
        except OSError:
            self.incomplete = True

    def __exit__(self, *exc):
        if self.queue.full():
            self.incomplete = True
            try:
                self.queue.get_nowait()
            except Empty:
                pass
        self.queue.put_nowait(None)
        self.worker.join(timeout=2)
        self.incomplete |= self.worker.is_alive()


def read_events(path):
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                    if isinstance(item, dict) and item.get("version") == 1:
                        yield item
                except ValueError:
                    continue  # A concurrent refresh may see an unfinished line.
    except OSError:
        return


def overlap(events):
    """Wall-clock intersection of request and device intervals, counting both arms once."""
    requests = set()
    motions = set()
    previous = seconds = 0
    for event in events:
        stamp = event["ns"]
        if requests and motions:
            seconds += stamp - previous
        previous = stamp
        if event["event"] == "request" and event["kind"] in ("main", "lookahead"):
            requests.add(event["source"])
        elif event["event"] == "generation_end":
            requests.discard(event["source"])
        elif event["event"] == "motion":
            key = (event["turn"], event["rpc"], tuple(event["arms"]))
            if event["status"] == "SUBMITTED":
                motions.add(key)
            else:
                motions.discard(key)
    return round(seconds / 1e9, 6)


def metrics(directory):
    """Count attempts (including discarded speculation) separately from turns."""
    events = list(read_events(directory / "events.jsonl"))
    requests = [e for e in events if e["event"] == "request"]
    started = {e["source"] for e in requests}
    tokens = known = 0
    for file in directory.glob("**/execution.json"):
        if str(file.parent.relative_to(directory)) not in started:
            continue
        try:
            usage = json.loads(file.read_text()).get("usage") or {}
            if isinstance(usage.get("total_tokens"), int):
                tokens += usage["total_tokens"]
                known += 1
        except (OSError, ValueError):
            continue
    ahead = sum(e["kind"] == "lookahead" for e in requests)
    used = len({e["source"] for e in events if e["event"] == "lookahead_used"
                or (e["event"] == "decision" and e.get("speculative"))})
    discarded = sum(e["event"] == "lookahead_discarded" for e in events)
    return {
        "requests": len(requests),
        "lookahead_requests": ahead,
        "lookahead_used": used,
        "lookahead_discarded": discarded,
        "lookahead_use_rate": used / ahead if ahead else None,
        "lookahead_discard_rate": discarded / ahead if ahead else None,
        "generation_motion_overlap_s": overlap(sorted(events, key=lambda e: e["ns"])) if events else 0,

        "reported_tokens": tokens,
        "requests_with_usage": known,
        "blocked_repeats": sum(e["event"] == "repeat_blocked" for e in events),
        "events": len(events),
    }


LABELS = {
    "start": "任务开始",
    "request": "等待模型",
    "decision": "决策返回",
    "unit": "执行单元",
    "unit_end": "语句结束",
    "motion_ticket": "异步动作",
    "find_ticket": "查找结果",
    "check": "检查",
    "generation_end": "生成结束",
    "lookahead_discarded": "提前请求已丢弃",
    "lookahead_used": "采用提前请求",
    "generation_cancelled": "取消生成",
    "interrupt": "停下重想",
    "read": "读指令（旧版）",
    "skill": "读取手册",
    "rpc": "工具调用",
    "camera_geometry": "相机尺寸",
    "scene_capture": "场景首帧",
    "scene_observation": "场景更新",
    "scene_review": "轨迹复查",
    "cloud_witnesses": "点云遮挡复核",
    "plan_geometry": "规划几何体",
    "track_selection": "跟踪选点",
    "vision_find": "分割候选",
    "planning": "路径规划",
    "motion_guard": "运动检查拦截",
    "motion": "设备执行",
    "queue": "双臂队列",
    "step": "队列动作",
    "stop": "任务退出",
    "repeat_blocked": "拦截重复动作",
    "progress": "任务进度",
    "pour": "倾倒反馈",
    "statements": "语句状态",
}


def _size(size):
    return "×".join(map(str, size)) if size else "?"


def _detail(item):
    kind = item.get("event")
    if kind == "rpc" and isinstance(item.get("scene"), dict):
        scene = item["scene"]
        state = {"active": "有效", "stopped": "已停止", "consumed": "已提交"}
        fields = [item.get(k) for k in ("rpc", "statement", "tool", "status", "reason")]
        if scene.get("generation"):
            fields.append(f"场景 {scene['generation']}")
        for key, status in (("target", "target_state"), ("id", "state")):
            if scene.get(key):
                fields.append(f"{scene[key]} {state.get(scene.get(status), '')}".strip())
        if "version" in scene:
            fields.append(f"v{scene['version']}")
        if "feasible" in scene:
            fields.append("可行" if scene["feasible"] else "不可行")
        if "candidate_count" in scene:
            fields.append(f"候选 {scene['candidate_count']}")
        return "  ".join(str(f) for f in fields if f)
    if kind == "camera_geometry":
        cameras = "  ".join(
            f"{name} 图{cam.get('image_index', '?')} "
            f"{_size(cam.get('source_size_px'))} → {_size(cam.get('model_size_px'))}"
            for name, cam in item.get("cameras", {}).items()
        )
        times = item.get("timing_ms") or {}
        labels = {
            "total": "组装输入", "capture": "采集", "observe": "感知", "segment": "含分割",
            "encode": "编码", "projection": "投影",
        }
        timing = "  ".join(f"{label} {times[k]:.1f} ms" for k, label in labels.items() if k in times)
        source = {"initial": "首轮", "fallback": "临时采集", "decision": "决策采集", "scene": "场景快照"}
        return "  ".join(part for part in (source.get(item.get("source")), cameras, timing) if part)
    if kind == "scene_capture":
        return f"{item.get('rpc', '')}  场景 {item['generation']}  {item['elapsed_ms']:.1f} ms"
    if kind == "plan_geometry":
        return (f"帧 {item['scene']}  {item['plan']} v{item['plan_version']}  "
                f"目标 {len(item['targets'])}  背景 {len(item['fixtures'])}")
    if kind == "cloud_witnesses":
        hits = [s["occlusion"] for s in item["samples"] if s.get("occlusion")]
        detail = "  ".join(f"{h['link']} 后方 {h['behind_mm']:.1f} mm" for h in hits)
        return f"帧 {item['scene']} {item['plan']} v{item['plan_version']}  当前姿态遮挡 {len(hits)}/{len(item['samples'])}  {detail}"
    if kind == "scene_observation":
        timing = item["timing_ms"]
        status = "已过期" if item["late"] else "已处理"
        edges = " ".join(f"{key}={count}" for key, count in item["edge_counts"].items()) or "0"
        occupancy = item.get("occupancy") or {}
        counts = f"  本帧体素 {occupancy['current']}" if occupancy else ""
        if "background_count" in item:
            counts = f"  背景几何体 {item['background_count']}"
        depth = f"后台补深 {timing['completion']:.1f} ms" if "depth_sources" in item else f"补深 {timing['completion']:.1f} ms"
        if item.get("depth_error"):
            depth += f" {item['depth_error']}"
        source = item.get("segment_source")
        segment = f"后台分割（帧 {source}）" if source is not None else "分割"
        tracking = f"后台跟踪 {timing['tracking']:.1f} ms  " if "tracking" in timing else ""
        return (f"帧 {item['scene']} {status}  帧龄 {timing['age']:.1f} ms  感知 {timing['observe']:.1f} ms  {tracking}"
                f"{segment} {timing['segment']:.1f} ms  {depth}  "
                f"边缘点 {edges}{counts}")
    if kind in ("track_selection", "vision_find"):
        origin = "复用场景" if item.get("source") == "scene" else "决策采集"
        fields = [item.get("rpc") or (origin if item.get("origin") == "decision" else "")]
        fields.extend(item.get(k) for k in ("target", "camera", "label") if item.get(k) not in fields)
        if item.get("prompt_mode") == "flow":
            status = {"fit_failed": "拟合失败", "depth_pending": "等待后台补深"}.get(item.get("status"), "已跟踪")
            fields.append(f"光流 · {status}")
            return "  ".join(str(f) for f in fields if f)
        if item.get("query"):
            fields.append(f"SAM3 query={item['query']}")
        if item.get("prompt_mode"):
            fields.append(f"模式 {item['prompt_mode']}")
        if item.get("at_px") is not None:
            use = {"candidate_filter": "筛选候选", "prompt": "分割提示", "ignored": "忽略选点"}
            fields.append(f"{use.get(item.get('at_role'), '选点')} {item['at_px']}")
        fields.append(f"候选 {item.get('candidate_count', '?')}")
        if item.get("hit_count") is not None:
            fields.append(f"命中 {item['hit_count']}")
        if item.get("selected_rank") is not None:
            fields.append(f"选中 #{item['selected_rank']}")
        status = item.get("status")
        fields.append({
            "tracked": "已跟踪", "depth_pending": "等待后台补深", "no_candidates": "无候选", "out_of_bounds": "选点越界",
            "no_hit": "未命中", "multiple_hits": "命中多个", "ambiguous": "候选不唯一",
            "fit_failed": "三维拟合失败",
        }.get(status, status))
        if item.get("segment_ms") is not None:
            fields.append(f"分割 {item['segment_ms']:.1f} ms")
        return "  ".join(str(f) for f in fields if f)
    if kind == "motion_guard":
        status = item.get("status")
        state = {"NOT_SUBMITTED": "未下发", "INTERRUPTED": "执行中断"}.get(status, status)
        detail = f"{item.get('rpc', '')}  {state}  场景 {item.get('scene', '?')}  {item.get('reason', '')}"
        if item.get("grip_targets"):
            detail += f"  夹爪目标 {item['grip_targets']}"
        return detail
    return "  ".join(
        f"{k}={v}"
        for k, v in item.items()
        if k not in {"seq", "session", "seconds", "ns", "version", "event", "turn"}
    )


def format_timeline(path):
    rows = []
    for item in read_events(path):
        if item.get("event") == "scene_review" and not item.get("reason"):
            continue
        timing = item.get("timing_ms") or {}
        if (item.get("event") == "scene_observation" and not item.get("late")
                and not timing.get("segment") and not (item.get("depth_sources") and timing.get("completion"))):
            # Preserve every sample in JSONL, show refreshes and late frames in the UI.
            continue
        label = LABELS.get(item.get("event"), item.get("event"))
        try:
            detail = _detail(item)
        except (AttributeError, KeyError, TypeError, ValueError):
            detail = "事件摘要不可用"
        rows.append(
            f"{item['seconds']:8.3f}s  T{item.get('turn', 0):02}  {label}  {detail}"
        )
    return "\n".join(rows) or "本次任务没有时间线，请查看逐轮执行结果。"
