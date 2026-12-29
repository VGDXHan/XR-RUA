"""Archive scene diagnostics independently of model-visible variables and RPC results."""

import math
import re

SNAPSHOT_FIELDS = (
    "scene", "stamp", "table", "label", "visible", "center", "size", "attached", "score",
    "version", "arm", "target", "feasible", "reason", "axis", "top", "depth_source", "segment_pending",
    "target_scene", "target_stamp", "target_pending",
)
CANDIDATE_FIELDS = (
    "position", "approach", "closing", "pregrasp", "width", "reachable", "collision_free",
    "clearance", "via", "steps", "reason", "opening", "open_at", "required_width",
    "collision_point_m", "collision_location", "lift_clear",
)
TIMELINE_FIELDS = (
    "generation", "id", "state", "target", "target_state", "version", "feasible", "candidate_count",
)


def _handle(robot, generation, key):
    # IDs from the worker are untrusted. Determine liveness on the host only.
    if type(generation) is not int or not 0 < generation < 2**31:
        raise ValueError("invalid generation")
    if key is not None and (type(key) is not str or not re.fullmatch(r"[OP][0-9]{1,15}", key)):
        raise ValueError("invalid handle")
    scene = robot.live_scene
    state = "stopped"
    if scene is not None and generation == scene.generation:
        if key is None or key in scene.trackers:
            state = "active"
        elif job := scene.jobs.get(key):
            state = "consumed" if job.consumed else "active"
    return {"generation": generation, "id": key, "state": state}


def bindings(robot, handles):
    result = {}
    if type(handles) is dict:
        for name, pair in handles.items():
            if type(name) is not str or len(name) > 64 or not name.isidentifier():
                continue
            try:
                if type(pair) is tuple and len(pair) == 2:
                    result[name] = _handle(robot, *pair)
            except Exception:  # noqa: BLE001, S112 - ignore only this binding
                continue  # One malformed binding must not lose the rest of the archive.
    return result


def _fields(source, keys):
    """Select scalar fields and small xyz vectors, never masks, clouds or full paths."""
    result = {}
    for key in keys:
        if key not in source:
            continue
        value = source[key]
        if type(value) is str:
            result[key] = value[:512].encode("utf-8", "replace").decode()
        elif value is None or type(value) in (bool, int):
            result[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            result[key] = float(value)
        elif type(value) in (list, tuple) and len(value) == 3 and all(math.isfinite(v) for v in value):
            result[key] = list(map(float, value))
    return result


def describe(robot, args, kwargs, value):
    generation = args[0] if args else kwargs.get("generation", value)
    op = args[1] if len(args) > 1 else kwargs.get("op")
    key = args[2] if len(args) > 2 else kwargs.get("key")
    if op == "plan":
        target = _handle(robot, generation, key)
        result = {"generation": generation, "target": key, "target_state": target["state"]}
        if type(kwargs.get("arm")) is str and kwargs["arm"] in ("left", "right"):
            result["arm"] = kwargs["arm"]
        if value is not None:
            result.update(_handle(robot, generation, value))
        return result
    if op == "track":
        result = _fields(kwargs, ("label",))
        if value is not None:
            result.update(_handle(robot, generation, value))
        return result
    result = _handle(robot, generation, key)
    if op == "snapshot" and isinstance(value, dict):
        result.update(_fields(value, SNAPSHOT_FIELDS))
        if "candidates" in value:
            result["candidate_count"] = len(value["candidates"])
            result["candidates"] = [_fields(c, CANDIDATE_FIELDS) for c in value["candidates"]]
    return result


def record_scene(record, event, robot, args, kwargs, value=None):
    try:
        detail = describe(robot, args, kwargs, value)
        record["scene"] = detail
        # Keep the timeline short. The full diagnostics are in execution.json by Tn.An.
        event["scene"] = {k: detail[k] for k in TIMELINE_FIELDS if k in detail}
    except Exception as exc:  # noqa: BLE001 - logs must not overwrite a device outcome
        record["scene_log_error"] = type(exc).__name__
