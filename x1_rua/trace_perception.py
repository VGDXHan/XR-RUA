"""Read only the views and detections that belong to one archived decision."""

import json
import math
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image

from .agent.events import read_events
from .view_selection import CAMERA_LABEL


def local_folder(path):
    try:
        return path.is_dir() and path.resolve() == path.absolute()
    except (OSError, RuntimeError):
        return False


def local_file(path, limit=16 << 20):
    """Reject links (including intermediate directories), pipes and oversized archives."""
    try:
        return path.is_file() and path.resolve() == path.absolute() and path.stat().st_size <= limit
    except (OSError, RuntimeError):
        return False


def read_record(path):
    if local_file(path):
        try:
            data = json.loads(path.read_bytes())
            if isinstance(data, dict):
                return data
        except (OSError, ValueError, RecursionError):
            pass
    return {}


def request_folder(folder, record):
    # Never follow an arbitrary source path from an archived execution record.
    previous = int(folder.name[6:]) - 1
    expected = f"round_{previous:03d}/lookahead"
    if previous > 0 and record.get("source") == expected:
        return folder.parent / expected
    return folder


def _rgb(folder, index):
    path = folder / "images" / f"{index:02d}.jpg"
    if local_file(path, 4 << 20):
        try:
            with Image.open(path, formats=("JPEG",)) as image:
                if image.width * image.height <= 4096 * 2160:
                    return np.asarray(image.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError):
            pass
    return None


def _inputs(folder):
    # Count all image blocks to preserve the indices of knowledge and pinned images,
    # but only display the explicitly labelled camera and projection files.
    data = read_record(folder / "request.json")
    images, memory = {}, ""
    messages = data.get("input", data.get("messages"))
    if isinstance(messages, list) and messages and isinstance(messages[-1], dict):
        parts = messages[-1].get("content")
        index = 0
        marker = None
        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict):
                marker = None
                continue
            if part.get("type") in ("image_url", "input_image"):
                index += 1
                if marker:
                    images[marker[1]] = index
                marker = None
                continue
            text = str(part.get("text", "")).strip()
            if text.startswith(("[Task Memory]", "[Observations]")):
                memory = text
            marker = CAMERA_LABEL.fullmatch(text) or re.fullmatch(r"\[3D\] (XY|YZ|ISO)", text)
    return images, memory


def _objects(memory):
    """Use the RGB-D section of this input, never a snapshot taken after the decision."""
    rows = {}
    station = memory.startswith("[Observations]")
    _, marker, section = memory.rpartition("[Observations]" if station else "[RGB-D]")
    if not marker:
        return rows
    for line in section.splitlines()[1:]:
        if line.startswith("[") and not line.startswith("[3D]"):
            break
        pattern = (r"O(\d+) (.{1,80}?) 可见 中心=(\[[^\]]+\]) 尺寸=(\[[^\]]+\])" if station else
                   r"#(\d+) (.{1,80}?) center=(\[[^\]]+\]) size=(\[[^\]]+\])(?: 来源=.*)?")
        match = re.fullmatch(pattern, line)
        if not match:
            continue
        try:
            xyz, size = (json.loads(v) for v in match.group(3, 4))
            if len(xyz) == len(size) == 3 and all(math.isfinite(x) and abs(x) < 100 for x in xyz + size):
                rows[match[2]] = {"num": int(match[1]), "center": xyz, "size": size}
        except (ValueError, TypeError, OverflowError, RecursionError):
            continue
    return rows


def _numbers(values, n):
    return (
        isinstance(values, list)
        and len(values) == n
        and all(type(v) in (float, int) and math.isfinite(v) for v in values)
    )


def _is_frame(event, camera, geometry, sample):
    if event.get("camera") != camera or event.get("stamp") != geometry["stamp"]:
        return False
    if event.get("source_size_px") != geometry.get("source_size_px"):
        return False
    # A decision can have both a revoked and an accepted request. Background
    # tracking, in contrast, can be logged a turn before that frame is sent.
    if event.get("origin") == "decision" and event.get("pose_sample_ns") != sample:
        return False
    rows = event.get("candidates")
    if not isinstance(rows, list) or len(rows) > 64 or not isinstance(event.get("label"), str):
        return False
    if not isinstance(event.get("status", ""), str):
        return False
    for row in rows:
        if not isinstance(row, dict) or type(row.get("rank")) is not int:
            return False
        if not _numbers([row.get("score")], 1) or not _numbers(row.get("bbox_px"), 4):
            return False
        if row.get("centroid_px") is not None and not _numbers(row["centroid_px"], 2):
            return False
        if row.get("mask_packbits_zlib_b64") is not None and not isinstance(
            row["mask_packbits_zlib_b64"], str
        ):
            return False
    return True


def _matches(events, camera, meta, sample, objects):
    # First scene acquisition and decision sampling can refer to the same frame.
    # Prefer the snapshot actually used by the policy, regardless of event order.
    selected = {}
    for event in events:
        if not _is_frame(event, camera, meta, sample):
            continue
        label = event["label"]
        if label not in selected or event.get("origin") == "decision":
            selected[label] = event
    result = []
    for i, (label, event) in enumerate(selected.items(), 1):
        if (
            event.get("origin") == "decision"
            and _numbers(event.get("center"), 3)
            and _numbers(event.get("size"), 3)
        ):
            num = event.get("num") or objects.get(label, {}).get("num", i)
            if type(num) is int:
                objects[label] = {"num": num, "center": event["center"], "size": event["size"]}
        result.append({**event, "num": i, **objects.get(label, {})})
    return result


@dataclass
class Perception:
    images: dict
    geometry: dict
    detections: dict
    objects: dict
    ahead: bool


def read_perception(folder):
    record = read_record(folder / "execution.json")
    source = request_folder(folder, record)
    indices, memory = _inputs(source)
    objects = _objects(memory)
    turn = int(folder.name[6:])
    sample = record.get("pose_sample_ns")
    if sample is None and source != folder:
        sample = read_record(source / "execution.json").get("pose_sample_ns")
    events = folder.parent / "events.jsonl"
    geometry, detections = [], []
    if local_file(events):
        for event in read_events(events):
            if event.get("event") == "camera_geometry" and event.get("turn") == turn:
                if sample is None or event.get("pose_sample_ns") == sample:
                    geometry.append(event)
            elif event.get("event") in ("track_selection", "vision_find"):
                detections.append(event)
    cameras = {}
    if len(geometry) == 1:
        cameras = geometry[0].get("cameras") or {}
        sample = geometry[0].get("pose_sample_ns")
    views, matched, metadata = {}, {}, {}
    for camera in ("head", "left_wrist", "right_wrist", "ISO", "XY", "YZ"):
        meta = cameras.get(camera, {})
        index = indices.get(camera, meta.get("image_index"))
        if type(index) is not int or not 1 <= index <= 99:
            continue
        rgb = _rgb(source, index)
        if rgb is None:
            continue
        views[camera] = rgb
        if index != meta.get("image_index") or list(rgb.shape[1::-1]) != meta.get("model_size_px"):
            continue
        size = meta.get("source_size_px")
        if not _numbers(size, 2) or not all(type(n) is int and 1 <= n <= 16384 for n in size):
            continue
        if not _numbers([meta.get("stamp")], 1):
            continue
        metadata[camera] = meta
        matched[camera] = _matches(detections, camera, meta, sample, objects)
    return Perception(views, metadata, matched, objects, source != folder)
