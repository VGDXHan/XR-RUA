"""Read-only annotations for live and archived RGB frames. No control or model paths."""

import base64
import zlib
from contextlib import suppress
from dataclasses import dataclass, replace
from threading import Condition, Thread, local

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..l0.geometry import Check, body_boxes
from .tracking import SceneFrame, _remove_robot, robot_boxes

_fonts = local()
PALETTE = ((44, 230, 190), (89, 190, 255), (255, 190, 77), (203, 156, 255))


def _font(size):
    if not hasattr(_fonts, "faces"):
        _fonts.faces = {}
    if size not in _fonts.faces:
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", size, index=2
            )
        except OSError:
            font = ImageFont.load_default()
        _fonts.faces[size] = font
    return _fonts.faces[size]


def _unpack(candidate, rect):
    """Decode a bounded, inclusive mask crop. An unavailable crop still has a box."""
    left, top, right, bottom = rect
    w, h = right - left + 1, bottom - top + 1
    if isinstance(mask := candidate.get("mask"), np.ndarray):
        return mask if mask.shape == (h, w) else mask[top : bottom + 1, left : right + 1]
    blob = candidate.get("mask_packbits_zlib_b64")
    if not blob or len(blob) > 4096 or w * h > 16_000_000:
        return None
    try:
        size = (w * h + 7) // 8
        decoder = zlib.decompressobj()
        raw = decoder.decompress(base64.b64decode(blob, validate=True), size + 1)
        if not decoder.eof or len(raw) != size:
            return None
        return np.unpackbits(np.frombuffer(raw, np.uint8), count=w * h).reshape(h, w)
    except (ValueError, TypeError, zlib.error):
        return None


def _rows(detections, show_all):
    for index, obj in enumerate(detections):
        for candidate in obj.get("candidates", ()):
            rank = candidate["rank"]
            selected = rank == obj.get("selected_rank")
            if show_all or rank == (obj.get("selected_rank") or 1):
                yield 2 if selected else int(rank == 1), index, obj, candidate


def _box(canvas, obj, candidate, color, thickness, *, frame=True):
    height, width = canvas.shape[:2]
    w, h = obj.get("source_size_px", (width, height))
    rect = candidate.get("bbox_px")
    if rect is None and isinstance(mask := candidate.get("mask"), np.ndarray):
        x, y, dx, dy = cv2.boundingRect(mask.astype(np.uint8, copy=False))
        rect = [x, y, x + dx - 1, y + dy - 1]
    if rect is None:
        return None
    x0, y0, x1, y1 = map(int, rect)
    if not (0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h):
        return None
    left, top = int(x0 * width / w), int(y0 * height / h)
    right = max(left + 1, round((x1 + 1) * width / w))
    bottom = max(top + 1, round((y1 + 1) * height / h))
    crop = _unpack(candidate, (x0, y0, x1, y1))
    if crop is not None and crop.size:
        bits = cv2.resize(
            crop.astype(np.uint8, copy=False),
            (right - left, bottom - top),
            interpolation=cv2.INTER_NEAREST,
        )
        roi = canvas[top:bottom, left:right]
        tint = cv2.addWeighted(roi, 0.77, np.full_like(roi, color), 0.23, 0)
        cv2.copyTo(tint, bits, roi)
        edges, _ = cv2.findContours(bits, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi, edges, -1, color, thickness, cv2.LINE_AA)
    if frame or crop is None:
        cv2.rectangle(canvas, (left, top), (right - 1, bottom - 1), color, thickness, cv2.LINE_AA)
    return left, top, right, bottom


def render_overlay(rgb, detections, *, show_all=False, plain=False):
    """Annotate a copy. Priority controls drawing order and label placement.

    `plain` shows outlines and names only, for watching the robot instead of judging the detector.
    """
    canvas = np.array(rgb, dtype=np.uint8, order="C", copy=True)
    height, width = canvas.shape[:2]
    scale = max(1, round(width / 650))
    labels = []
    for priority, i, obj, row in sorted(_rows(detections, show_all), key=lambda x: x[0]):
        number = int(obj.get("num", i + 1))
        color = PALETTE[(number - 1) % len(PALETTE)] if priority else (235, 193, 118)
        rect = _box(canvas, obj, row, color, scale + 1 if priority else 1, frame=not plain)
        if rect is None:
            continue
        name = (obj.get("label") or "目标").replace("\n", " ")[:18]
        title = name if plain else f"#{number}  {name}  {row['score']:.2f}"
        if show_all:
            role = "选中" if priority == 2 else "候选"
            title = f"#{number}  {role} {row['rank']}  {row['score']:.2f}"
        labels.append((rect, color, title, priority))
    if not labels:
        return canvas
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    occupied = []
    for rect, color, title, priority in reversed(labels):
        x0, y0, _, y1 = rect
        # The workbench scales a full camera frame down to roughly 500–680 px.
        size = min(54, max(12, round(width / (40 if priority else 44))))
        font = _font(size)
        w = min(width, int(draw.textlength(title, font=font)) + 16)
        h = size + 10
        x = max(0, min(width - w, x0))
        for y in (y0 - h - 3, y1 + 3, y0 + 2, y1 - h - 2, 2, height - h - 2):
            if 0 <= y <= height - h and all(
                x + w <= l or x >= r or y + h <= t or y >= b for l, t, r, b in occupied
            ):
                break
        else:
            if not priority:
                continue
            y = max(0, min(height - h, y0))
        occupied.append((x, y, x + w, y + h))
        draw.rounded_rectangle((x, y, x + w, y + h), 5, fill=(12, 34, 45))
        draw.text((x + 8, y + h // 2), title, font=font, anchor="lm", fill=color)
    return np.array(image)


@dataclass(frozen=True)
class PerceptionFrame:
    scene: SceneFrame
    head: np.ndarray | None  # planning snapshots only supply the 3D layer
    detections: tuple
    source: str
    turn: int
    overlay: np.ndarray | None = None
    cloud: tuple | None = None  # points and colours off the robot
    path: np.ndarray | None = None  # of the grasp point, along the present route
    route_arm: str | None = None
    collision: Check | None = None
    collision_seq: int | None = None
    plan_label: str = ""
    voxels: tuple | None = None  # exact groups submitted to MoveIt, including an explicitly empty list
    reason: str = ""

    @property
    def stamp(self):
        return self.scene.stamp

    @property
    def received(self):
        return self.scene.received


def _dense(points):
    """Off the lone readings that float at depth edges. For the eye only, obstacles are drawn as they are."""
    cells = np.floor(points / 0.02).astype(np.int64) + 1000
    _, place, count = np.unique(cells @ [1, 10_000, 100_000_000], return_inverse=True, return_counts=True)
    return count[place] >= 6


def _off_robot(xyz, boxes):
    """What is held keeps its points, the arms are drawn from their model."""
    free = np.ones(len(xyz), bool)
    _remove_robot(xyz, [b for b in boxes if b.link != 8] + body_boxes(), free)
    return free


def _detection(number, target, item, tracker):
    attached = item.get("attached")
    mode, options, selected, logged = (
        (None, (), None, False) if attached or tracker.preview is None else tracker.preview
    )
    rank = next((i for i, (m, _) in enumerate(options, 1) if m is selected), None)
    if attached:
        status = "attached"
    elif item.get("visible"):
        status = "flow" if mode == "flow" else "tracked"
    elif item.get("depth_source") == "pending":
        status = "depth_pending"
    elif item.get("segment_pending"):
        status = "segment_pending"
    elif item.get("target_pending"):
        status = "target_pending"
    elif rank is not None:
        status = "fit_failed"
    elif tracker.at is not None and tracker.reason:
        x, y = tracker.at
        hits = sum(bool(m[y, x]) for m, _ in options if y < m.shape[0] and x < m.shape[1])
        status = "multiple_hits" if hits > 1 else "no_hit"
    elif mode and not options:
        status = "no_candidates"
    else:
        status = "ambiguous" if options else "lost"
    view = item["model"].public() if "model" in item else item
    return {
        "num": number,
        "target": target,
        "label": item["label"],
        "query": tracker.query,
        "status": status,
        "visible": item["visible"],
        "attached": attached,
        "score": item.get("score", float(options[0][1]) if options else None),
        "center": view.get("center"),
        "size": view.get("size"),
        "geometry_version": view.get("geometry_version"),
        "geometry_missing": view.get("geometry_missing", ()),
        "prompt_mode": mode,
        "first_selection": logged,
        "candidate_count": len(options),
        "selected_rank": rank,
        "candidates": tuple(
            {"rank": i, "score": float(score), "mask": mask}
            for i, (mask, score) in enumerate(options, 1)
        ),
    }


class PerceptionRenderer:
    """One optional display worker. Producers only replace a single pending snapshot."""

    def __init__(self, callback, kin):
        self.callback, self.kin = callback, kin
        self.worker = Thread(target=self._render, name="x1-perception-preview", daemon=True)
        self.cv = Condition()
        self.pending = None
        self.epoch = 0
        self.closed = False
        self.latest = -1

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        with self.cv:
            self.closed = True
            self.cv.notify()
        self.worker.join(timeout=1)

    @staticmethod
    def snapshot(scene, frame, trackers, source, turn):
        # The tracker replaces its mask each frame. Take references now, never read it on the worker.
        with suppress(Exception):
            if frame.stamp == scene.stamp:
                detections = tuple(
                    _detection(i, k, item, trackers[k])
                    for i, (k, item) in enumerate(scene.items.items(), 1)
                )
                return PerceptionFrame(scene, frame.rgb, detections, source, turn)

    def submit(self, *args):
        self.offer(self.snapshot(*args))

    def offer(self, packet, arm=None, rows=None):
        if packet is None:
            return
        with self.cv:
            if self.closed or packet.received < self.latest:
                return
            self.latest = packet.received
            self.pending = (packet, arm, rows)
            self.cv.notify()

    def clear(self):
        with self.cv:
            self.epoch += 1
            self.pending = (None, None, None)
            self.cv.notify()

    def tcp_path(self, arm, rows):
        return np.array([self.kin.fk_and_jacobian(arm, row)[0][:3, 3] for row in rows])

    def _draw(self, packet, arm, rows):
        head = packet.head.copy() if packet.head is not None else None
        annotated = render_overlay(head, packet.detections, plain=True) if head is not None else None
        path = None
        if arm and rows is not None and len(rows):
            indices = np.linspace(0, len(rows) - 1, min(240, len(rows)), dtype=int)
            path = self.tcp_path(arm, rows[indices])
        scene = packet.scene
        boxes = robot_boxes(self.kin, scene.row, scene.world.held, stroke=scene.world.stroke)
        free = _off_robot(scene.xyz, boxes)
        points, colors = scene.xyz[free], scene.colors[free]
        dense = _dense(points)
        return replace(
            packet,
            head=head,
            overlay=annotated,
            cloud=(points[dense], colors[dense]),
            path=path,
            route_arm=arm if path is not None else None,
        )

    def _render(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.pending is not None)
                if self.closed:
                    break
                packet, arm, rows = self.pending
                epoch = self.epoch
                self.pending = None
            with suppress(Exception):
                display = self._draw(packet, arm, rows) if packet is not None else None
                if self.epoch == epoch and not self.closed:
                    self.callback(display)
        with suppress(Exception):
            self.callback(None)
