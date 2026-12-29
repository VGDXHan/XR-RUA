"""A single RGB-D observation shared by all tracks, collision tests and display."""

from dataclasses import dataclass, field, replace
from functools import partial
from time import monotonic, monotonic_ns

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..config import ARMS
from ..l0.geometry import (
    PLATE_HALF,
    Box,
    World,
    arm_boxes,
    body_boxes,
    finger_surfaces,
    fixed_box,
)
from ..words import english
from .depth import predicted
from .occupancy import VOXEL, depth_support
from .perception_log import log_selection
from .self_filter import REGISTRATION_M, robot_pixels

# Same measured-space silhouette tolerance as the station. Never dilate the image mask.
MASK_MARGIN = 0.006
PART = 0.8  # share of an outline inside the place of a known object from which it is a piece of it
RING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))  # 10 px round an outline, see 2026-12-24-outline-ring
GLASS_MARGIN = 0.025  # sensor readings on a target of glass or metal differ from its LingBot-Depth body by up to 20 mm
OBSTACLE_RANGE = 1.0  # m of depth. The table and the reach of both arms end before it (user, 2026-12-23)
RIM_M = 0.015  # the sensor widens the outline of a near link by about 1 cm at 0.4 to 0.6 m (2026-12-23)
OBSTACLE_SELF_M = 0.012  # Within the robot mask only. Recorded arm-edge returns extended 11.66 mm past the boxes.
# Cover the lower half of a cell whose centre is one voxel below the masked margin.
DOWN_M = OBSTACLE_SELF_M + 1.5 * VOXEL - REGISTRATION_M
# At 0.55 m, 718 px focal length and 14% depth coverage, raw samples are about
# 2 mm apart. Allow two spacings laterally on slopes, but no larger vertical gap.
EDGE_XY_M = 0.004
EDGE_RADIUS_M = 0.0015


@dataclass(frozen=True)
class WorldSnapshot:
    seq: int
    received: float
    stamp: float
    row: np.ndarray
    xyz: np.ndarray
    colors: np.ndarray
    items: dict
    world: World
    depth_origin: np.ndarray | None = None
    raw: object | None = None
    models: dict = field(default_factory=dict)
    epoch: str = ""
    relations: object | None = None
    robot_mask: np.ndarray | None = None
    exposure: object | None = None

    @property
    def supports(self):
        return {key: m.geometry.support_z for key, m in self.models.items()
                if m.pose.source in ("head", "depth") and m.geometry.support_z is not None}

    @property
    def source_revisions(self):
        return {key: model.revision for key, model in self.models.items()}


SceneFrame = WorldSnapshot


def robot_boxes(kin, row, held, *, stroke=None):
    return [
        box
        for i, a in enumerate(ARMS)
        for box in arm_boxes(kin, a, row[i * 7 : i * 7 + 6], row[i * 7 + 6], held.get(a), stroke=stroke)
    ]


def filter_boxes(kin, row, held, *, stroke=None):
    """Robot boxes for the self filter. Collision checks use robot_boxes alone.

    The simulated fingers also show a plate that takes no part in collisions.
    """
    boxes = robot_boxes(kin, row, held, stroke=stroke)
    if stroke is None:
        return boxes
    boxes = [b for b in boxes if b.link != 7]
    half = np.array(PLATE_HALF)
    for i, arm in enumerate(ARMS):
        q, gap = row[i * 7 : i * 7 + 6], row[i * 7 + 6] * stroke
        boxes.extend(finger_surfaces(kin, arm, q, gap))
        tcp = kin.fk_and_jacobian(arm, q)[0]
        for jaw, sign in (("left", 1), ("right", -1)):
            center = tcp[:3, 3] + tcp[:3, 1] * sign * (gap / 2 + half[1])
            boxes.append(Box(f"{arm}.{jaw}.plate", center[None], tcp[None, :3, :3], half, 7))
    return boxes


def table_box(points):
    # Dominant horizontal plane in front of the chest. Require spatial support.
    front = points[(points[:, 0] > 0.32) & (abs(points[:, 1]) < 0.85)]
    if len(front) < 80:
        return None
    bins, counts = np.unique(np.rint(front[:, 2] / 0.008), return_counts=True)
    flat = front[abs(front[:, 2] - bins[counts.argmax()] * 0.008) < 0.009]
    if len(flat) < 80 or min(np.ptp(flat[:, :2], axis=0)) < 0.18:
        return None
    lo, hi = flat[:, :2].min(0), flat[:, :2].max(0)
    z = float(np.median(flat[:, 2]))
    return fixed_box("table", [*((lo + hi) / 2), z - 0.04], [*(hi - lo + 0.04), 0.08])


def _extend_down(box, points, inside, glass):
    """Follow connected sensor returns below the box, along lift_link -Z on either arm."""
    # A separate obstacle may straddle the old 6 or 12 mm margin. Start at the arm itself.
    surface = box.contains(points, EDGE_RADIUS_M)
    seeds = np.flatnonzero(surface & ~glass)
    ids = np.flatnonzero(~surface & ~glass)
    if not seeds.size or not ids.size:
        return
    # The vertical ray from each return must enter the original box within DOWN_M.
    # Intersect its three local slabs so rotating the arm never expands its XY footprint.
    local = (points[ids] - box.center[0]) @ box.axes[0]
    up = box.axes[0, 2]
    half = box.half + REGISTRATION_M
    moving = up != 0
    fixed = (abs(local[:, ~moving]) <= half[~moving]).all(axis=1)
    along = local[:, moving] * np.sign(up[moving])
    enter = ((-half[moving] - along) / abs(up[moving])).max(axis=1)
    leave = ((half[moving] - along) / abs(up[moving])).min(axis=1)
    ids = ids[fixed & (leave >= 0) & (enter <= DOWN_M) & (enter <= leave)]
    # Scale XY only for the neighbour search. The ellipsoid touches the return from above.
    scale = EDGE_RADIUS_M / EDGE_XY_M
    points = points * [scale, scale, 1]
    while ids.size and seeds.size:
        above = points[ids] + [0, 0, EDGE_RADIUS_M]
        distance, _ = cKDTree(points[seeds]).query(above, distance_upper_bound=EDGE_RADIUS_M)
        close = np.isfinite(distance)
        seeds = ids[close]
        inside[seeds] = True
        ids = ids[~close]


def _remove_robot(xyz, boxes, free, sensor_masks=None):
    """Reject by axis-aligned bounds before applying the original oriented box check."""
    x, y, z = xyz.T.copy()
    for box in boxes:
        expand = sensor_masks is not None and 0 <= box.link < 8
        margin = OBSTACLE_SELF_M if expand else REGISTRATION_M
        dx, dy, dz = np.abs(box.axes[0]) @ (box.half + margin)
        a, b, c = box.center[0]
        low = c - dz - (DOWN_M if expand else 0)
        ids = np.flatnonzero(free & (x >= a-dx) & (x <= a+dx) & (y >= b-dy) & (y <= b+dy)
                            & (z >= low) & (z <= c+dz))
        if ids.size:
            if expand:
                robot, glass = sensor_masks
                margin = np.where((robot[ids] & ~glass[ids])[:, None], margin, REGISTRATION_M)
            points = xyz[ids]
            inside = box.contains(points, margin)
            if expand:
                _extend_down(box, points, inside, glass[ids])
            free[ids] &= ~inside


def _above_table(frame, height):
    """Project just the lift_link Z coordinate first, retaining all above-table pixels."""
    h, w = frame.depth.shape
    a, b, c = frame.pose[2, :3] @ np.linalg.inv(frame.k)
    z = (a * np.arange(w) + c + b * np.arange(h)[:, None]) * frame.depth + frame.pose[2, 3]
    return z > height


def mask_iou(a, b):
    """A few shared boundary pixels are insufficient to identify a tracked vessel."""
    if a.shape != b.shape:
        return 0.0
    intersection = np.count_nonzero(a & b)
    return intersection / np.count_nonzero(a | b) if intersection else 0.0


def _same_patch(before, after, mask):
    """A stationary, low-texture region may not have enough flow features."""
    if before is None or before.shape != after.shape or not mask.any():
        return False
    x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
    region = np.s_[max(0, y-3):y+h+3, max(0, x-3):x+w+3]
    diff = cv2.absdiff(before[region], after[region])
    return bool(diff.mean() < 3 and np.count_nonzero(diff > 20) < .01 * mask.sum())


BALL_ASPECT = (0.6, 1.25)  # seen height over width. A standing vessel is taller
FIT_BALL = 0.003
FIT_ROUND = 0.006  # median error of an arc as wide as the body. A flat face is well above this


def fit_ball(xyz, width):
    """Least-squares sphere on the visible cap: centre, radius and median error, or None."""
    from scipy.optimize import least_squares

    if not BALL_ASPECT[0] <= np.ptp(np.percentile(xyz[:, 2], [2, 98])) / max(width, 1e-6) <= BALL_ASPECT[1]:
        return None
    points = xyz[:: max(1, len(xyz) // 600)]
    # |p|^2 = 2 p.c + (r^2 - |c|^2) is linear and needs no starting guess.
    solution = np.linalg.lstsq(np.c_[2 * points, np.ones(len(points))], (points**2).sum(1), rcond=None)[0]
    radius = np.sqrt(max(solution[3] + solution[:3] @ solution[:3], 0.0))
    fit = least_squares(lambda v: np.linalg.norm(points - v[:3], axis=1) - v[3], [*solution[:3], radius],
                        loss="soft_l1", f_scale=0.002, max_nfev=20)
    center, radius = fit.x[:3], float(fit.x[3])
    if abs(2 * radius - width) > 0.15 * width:
        return None
    return center, radius, float(np.median(np.abs(np.linalg.norm(points - center, axis=1) - radius)))


def arc_error(xyz, center, diameter):
    """Median distance of the side surface from an upright round body of the visible width."""
    low, high = np.percentile(xyz[:, 2], [3, 97])
    side = xyz[(xyz[:, 2] > low + 0.1 * (high - low)) & (xyz[:, 2] < low + 0.6 * (high - low)), :2]
    if len(side) < 20:
        return np.inf
    from scipy.optimize import least_squares

    fit = least_squares(lambda c: np.linalg.norm(side - c, axis=1) - diameter / 2, center,
                        loss="soft_l1", f_scale=0.003, max_nfev=15)
    return float(np.median(np.abs(np.linalg.norm(side - fit.x, axis=1) - diameter / 2)))


def wall_axis(xyz, center, camera):
    """Estimate the upright axis from the near surface and the width across the view."""
    direction = center[:2] - camera[:2]
    direction /= max(np.linalg.norm(direction), 1e-8)
    normal = np.array([-direction[1], direction[0]])
    a, b = np.percentile(xyz[:, :2] @ normal, [3, 97])
    diameter = b - a
    axis = direction * (np.percentile(xyz[:, :2] @ direction, 3) + diameter * 0.5) + normal * (a + b) / 2
    return axis, diameter, normal


class Tracker:
    def __init__(self, label, *, at=None, query=None):
        self.label = label
        self.query = query or english(label)  # what SAM3 is asked for, also in the other processes
        if at is not None:
            pixel = np.asarray(at)
            if (pixel.shape != (2,) or pixel.dtype.kind not in "iuf"
                    or not np.isfinite(pixel).all() or min(pixel) < 0):
                raise ValueError("at 需要头部画面中的像素 (u, v)")
            at = tuple(map(round, pixel))
        self.at = at
        self.reason = ""
        self.mask = None
        self.gray = None
        self.detected = -np.inf
        self.anchor = None
        self.seeded = False
        self.pending = False
        self.segment_error = None
        self.score = 0.0
        self.mask_source_seq = 0
        self.measurement = None
        self.features = ()
        self.independent_mask = None
        self.release_box = None
        self.on_selection = None
        self.preview_enabled = False
        self.preview = None

    def after_release(self, event):
        """Reacquire in the measured release region. Old pixels may now belong to a neighbour."""
        tracker = Tracker(self.label, query=self.query)
        tracker.features, tracker.preview_enabled = self.features, self.preview_enabled
        if event.pose is None:
            tracker.reason = "松爪后位置未知，请重新定位"
        else:
            box = fixed_box(event.key, event.pose[:3, 3], event.geometry.size)
            tracker.release_box = replace(box, axes=event.pose[None, :3, :3])
        return tracker

    def start(self, mask, score, gray, measurement=None):
        """Follow an outline that was identified on an earlier picture."""
        self.mask, self.score, self.gray, self.anchor = mask, score, gray, gray[mask].copy()
        self.measurement = measurement
        if measurement is not None:
            self.mask_source_seq = measurement["mask_source_seq"]

    def _propagate(self, gray):
        if self.gray is None or self.gray.shape != gray.shape:
            return None
        return self._flow(self.gray, gray, self.mask)

    @staticmethod
    def _flow(before, gray, mask):
        if before.shape != gray.shape:
            return None
        pts = cv2.goodFeaturesToTrack(before, 64, 0.015, 5, mask=mask.astype(np.uint8))
        if pts is None or len(pts) < 5:
            return None
        new, status, error = cv2.calcOpticalFlowPyrLK(before, gray, pts, None)
        if new is None:
            return None
        valid = (status.ravel() == 1) & (error.ravel() < 20)
        back, found, _ = cv2.calcOpticalFlowPyrLK(gray, before, new, None)
        if back is None:
            return None
        valid &= (found.ravel() == 1) & (np.linalg.norm((back - pts).reshape(-1, 2), axis=1) < 1.5)
        if valid.sum() < max(4, len(pts) * 0.6):
            return None
        d = (new - pts).reshape(-1, 2)[valid]
        shift = np.median(d, axis=0)
        if np.linalg.norm(shift) > 50 or np.median(np.linalg.norm(d - shift, axis=1)) > 3:
            return None
        transform = np.column_stack((np.eye(2), shift))
        moved = cv2.warpAffine(mask.astype(np.uint8), transform, gray.shape[::-1], flags=cv2.INTER_NEAREST) > 0
        if not moved.any() or moved.sum() != mask.sum():
            return None
        return moved

    def _consistent(self, gray, mask):
        # Compare against the last confirmed segmentation to catch accumulated drift.
        if self.anchor is None:
            return True
        pixels = gray[mask]
        return (pixels.shape == self.anchor.shape and
                np.abs(pixels.astype(np.int16) - self.anchor).mean() <= 15)

    def update(self, frame, gray, segment, stamp, *, depth_for=None, worker=None, seq=0, outlines_only=False):
        self.preview = None
        self.pending = False
        self.segment_error = None
        if self.mask is None and self.reason:
            # A different object becoming the only detection cannot resolve a prior ambiguity.
            return None
        static = worker is not None and self.mask is not None and _same_patch(self.gray, gray, self.mask)
        mask = self.mask if static else self._propagate(gray)
        if worker is not None and mask is not None and not self._consistent(gray, mask):
            mask = None
        if self.seeded:
            self.seeded = False
            if mask is None:
                self.mask = self.gray = self.anchor = None
            else:
                self.on_selection = None
        log_first = None
        if mask is None:
            first = self.on_selection
            source = frame
            if worker is None:
                start = monotonic_ns()
                matches = segment(frame.rgb, self.query, None, None, None)
                elapsed = (monotonic_ns() - start) / 1e6
            else:
                detection = worker.ready.pop(self, None)
                if detection is None:
                    worker.request(self, self.query)
                    self.pending = True
                    self.gray = None
                    return None
                if detection.error:
                    self.segment_error = detection.error
                    self.gray = None
                    return None
                _, source, before = worker.source
                matches, elapsed = detection.matches, detection.elapsed_ms
            candidates = options = matches
            if first is not None:
                log_first = partial(
                    log_selection, first, source, self.label, self.at, candidates,
                    query=self.query, segment_ms=elapsed,
                )
            if self.release_box is not None:
                region = shown(source, self.release_box, REGISTRATION_M)
                # The released envelope may only describe the original visible patch.
                # The projection proposes identity, the depth fusion verifies the surface.
                area = region.sum()
                options = [(m, s) for m, s in options if (m & region).sum() > .5 * min(area, m.sum())]
            elif self.mask is not None:
                # Keep the last confirmed mask across missed frames, but never flow from stale RGB.
                # SAM3 may give the object in pieces. Join those that lie where it was last seen.
                options = [(m, s) for m, s in joined(options, widened(self.mask)) if mask_iou(m, self.mask) > 0.5]
            elif self.at is not None:
                x, y = self.at
                options = [(m, s) for m, s in options if y < m.shape[0] and x < m.shape[1] and m[y, x]]
                if len(options) != 1:
                    self.reason = "指定像素未唯一命中，请停止跟踪并重新选点"
            elif len(options) > 1:
                self.reason = f"有 {len(options)} 个候选，请停止跟踪并用 at 指定目标"
            if self.preview_enabled:
                selected = options[0][0] if len(options) == 1 else None
                self.preview = ("text", tuple(candidates), selected, first is not None)
            if len(options) != 1:
                if log_first is not None:
                    log_first(None, None)
                    self.on_selection = None
                self.gray = None
                return None
            mask, self.score = options[0]
            if worker is not None and not _same_patch(before, gray, mask):
                current = self._flow(before, gray, mask)
                if (current is None or np.abs(gray[current].astype(np.int16) - before[mask]).mean() > 15
                        or (self.mask is not None and mask_iou(current, self.mask) <= .5)):
                    self.preview = None
                    self.gray = None
                    self.pending = True
                    worker.request(self, self.query)
                    return None
                if self.preview_enabled:
                    self.preview = ("flow", ((current, self.score),), current, False)
                mask = current
            self.independent_mask = options[0][0] if outlines_only else None
            self.anchor = gray[mask].copy()
            self.detected = stamp
            self.mask_source_seq = worker.source[0] if worker else seq
        elif self.preview_enabled:
            # Optical flow provides only the current mask, never reuse older alternatives.
            self.preview = ("flow", ((mask, self.score),), mask, False)
        self.mask, self.gray = mask, gray
        fit_frame = depth_for(mask) if depth_for is not None else frame
        if outlines_only:
            item = {"label": self.label, "visible": True, "score": self.score, "mask_source_seq": self.mask_source_seq}
        else:
            item = self.fit(fit_frame, mask, stamp) if fit_frame is not None else None
        if log_first is not None:
            log_first(options[0][0], item, pending=fit_frame is None)
            self.on_selection = None
        return item

    def fit(self, frame, mask, stamp):
        """Single-exposure measurement for offline callers. Live fitting runs in object_fusion."""
        from .object_geometry import measure
        patch = measure(frame, mask, self.score)
        return dict(patch, label=self.label) if patch is not None else None


def measure_targets(frame, trackers, held, segment, completion, seq, *, segment_worker=None, outlines_only=False):
    """Fit unbound targets. The live target worker is the sole owner of mutable trackers."""
    received = frame.received if frame.received is not None else monotonic()
    items = {}
    if completion:
        frame = predicted(frame, completion)
    if segment_worker is not None:
        segment_worker.begin(trackers, held)
    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    for key, tracker in trackers.items():
        attached = next((a for a, h in held.items() if h[0] == key), None)
        if attached:
            continue
        item = tracker.update(frame, gray, segment, received, worker=segment_worker, seq=seq,
                              outlines_only=outlines_only)
        items[key] = item or {"label": tracker.label, "visible": False}
        if segment_worker is not None and tracker.pending:
            items[key].update(segment_pending=True, reason="等待后台分割")
        if segment_worker is not None and tracker.segment_error:
            items[key]["reason"] = "后台分割失败 " + tracker.segment_error
        if frame.depth_source == "lingbot":
            items[key]["depth_source"] = "lingbot"
        if not item and tracker.reason:
            items[key]["reason"] = tracker.reason
    if segment_worker is not None:
        segment_worker.finish(frame, gray, seq, segment)
    return items


def project_scene(kin, frame, row, held, stroke=None, robot_mask=None, dense=True):
    """Project one exposure, keeping pixel indices for matching target masks."""
    if frame.depth is None or frame.pose is None or frame.k is None:
        raise ValueError("需要标定的头部 RGB-D")

    mask = np.zeros(frame.depth.shape, bool)
    mask[::3, ::3] = True
    mask &= (frame.depth > 0.05) & (frame.depth < 3)
    xyz = frame.points(mask)
    colors = frame.rgb[mask]
    keep = (abs(xyz) < [1.3, 1.05, 1.2]).all(1)
    xyz, colors = xyz[keep], colors[keep]
    boxes = filter_boxes(kin, row, held, stroke=stroke)
    if robot_mask is None and frame.depth_source == "lingbot":
        robot_mask = robot_pixels(frame,boxes)
    free = np.ones(len(xyz), bool)
    if robot_mask is not None:
        free &= ~robot_mask[mask][keep]
    _remove_robot(xyz, boxes + body_boxes(), free)
    table = table_box(xyz[free])
    display = xyz
    if table:
        free &= xyz[:, 2] > table.center[0, 2] + table.half[2] + 0.008
    if dense:
        # The display and plane fit can be decimated. Occupancy votes must use
        # all supported predicted samples above the plane.
        mask = depth_support(frame.depth,prediction=frame.depth_source=="lingbot")
        if table:
            mask &= _above_table(frame, table.center[0, 2] + table.half[2] + .008)
        if robot_mask is not None:
            mask &= ~robot_mask
        xyz = frame.points(mask)
        keep = (abs(xyz) < [1.3, 1.05, 1.2]).all(1)
        xyz = xyz[keep]
        free = np.ones(len(xyz), bool)
        _remove_robot(xyz, boxes + body_boxes(), free)
    return xyz, colors, display, boxes, free, table, mask, keep, robot_mask


def widened(outlines):
    """Outlines with the ring round them. Specks of a few pixels are no things and get none."""
    solid = cv2.morphologyEx(outlines.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return (cv2.dilate(solid, RING) > 0) | outlines


def joined(matches, place):
    """The outlines lying on a place as one, or none."""
    parts = [(m, s) for m, s in matches if (m & place).sum() > PART * m.sum()]
    return [(np.any([m for m, _ in parts], 0), max(s for _, s in parts))] if parts else []


def shown(frame, box, margin):
    """Pixels a body covers when it is `margin` larger all round. Nothing when it reaches behind the camera."""
    corners = replace(box, half=box.half + margin).corners() - frame.pose[:3, 3]
    pixels = corners @ frame.pose[:3, :3] @ np.asarray(frame.k).reshape(3, 3).T
    out = np.zeros(frame.depth.shape, np.uint8)
    if (pixels[:, 2] > 0.05).all():
        hull = cv2.convexHull((pixels[:, :2] / pixels[:, 2:]).round().astype(np.int32))
        cv2.fillConvexPoly(out, hull, 1)
    return out > 0


def obstacle_points(frame, boxes, table, objects, trackers, glass, robot, best_view=None, *,
                    models=None, absorbed=None):
    """Points of everything that is neither robot nor target, each with the share of pixels its source fills.

    They come from the sensor. Its gaps on glass and metal are filled from LingBot-Depth, but only inside
    the outlines of such things: elsewhere the completion paints near depth over the far background.
    What the arm hides a part of stays where `best_view` remembers it. Readings in a ring round any outline mix
    the thing with what is behind it and count for neither. All of what a hand holds goes with the hand.
    """
    from .occupancy import assign_surface
    seen = frame.sensor_depth
    blocks = seen[: seen.shape[0] // 8 * 8, : seen.shape[1] // 8 * 8].reshape(seen.shape[0] // 8, 8, -1, 8)
    filled = (blocks > 0.05).mean((1, 3))
    share = float(np.median(filled[filled > 0]))
    sensor = replace(frame, depth=np.where(seen < 3, seen, 0).astype(np.float32))
    height = table.center[0, 2] + table.half[2] + 0.008 if table else -np.inf
    near = (frame.depth <= OBSTACLE_RANGE) & _above_table(frame, height)
    carried = np.zeros_like(glass)
    payloads = [body for body in boxes if body.link == 8]
    if models and payloads:
        # Project the gripper separately. The grid removes the actual oriented
        # payload parts, not the empty corners of their bounding box.
        boxes = [b for b in boxes if b.link != 8]
        robot = robot_pixels(frame, boxes)
    elif not models:
        for body in payloads:
            carried |= glass & shown(frame, body, GLASS_MARGIN)
    glass = glass & ~carried
    carried = widened(carried)
    ring = widened(glass) & ~glass
    dense, recalled = glass & ~carried & ~robot, np.empty((0, 3))
    supported = depth_support(frame.depth, prediction=True) & near
    if best_view is not None:
        # A target is never remembered. In the hand its outline is no longer tracked, so go by where the body is.
        targets = np.zeros_like(glass)
        for body in [*objects, *payloads]:
            targets |= shown(frame, body, GLASS_MARGIN)
        for tracker in trackers.values():
            if tracker.mask is not None:
                targets |= tracker.mask.astype(bool)
        dense, recalled = best_view.split(frame, glass & ~carried, robot, targets, supported)
    direct = (sensor.depth > 0.05) & (sensor.depth <= OBSTACLE_RANGE)
    direct &= _above_table(sensor, height) & ~ring & ~carried
    seams = None
    if frame.depth_source == "lingbot":
        seams = direct & ~glass
        for tracker in trackers.values():
            if tracker.mask is not None:
                seams &= ~tracker.mask.astype(bool, copy=False)
    direct &= ~robot_pixels(sensor, boxes, RIM_M, reference=frame.depth, candidates=seams)
    dense = dense & supported
    found, shares = [], []
    for xyz, index, part, sensor_masks in (
        (sensor.points(direct), np.flatnonzero(direct), share, (robot[direct], glass[direct])),
        (frame.points(dense), np.flatnonzero(dense), 1.0, None),
        (recalled, None, 1.0, None),
    ):
        keep = (abs(xyz) < [1.3, 1.05, 1.2]).all(1)
        _remove_robot(xyz, boxes + body_boxes(), keep, sensor_masks)
        if models and index is not None:
            assign_surface(frame, models, trackers, glass, xyz, index, keep, absorbed)
        for obj in objects:
            if models and obj.name in models:
                continue
            keep &= ~obj.contains(xyz, 0.004)
            tracker = trackers.get(obj.name)
            if index is not None and tracker is not None and tracker.mask is not None:
                keep &= ~(tracker.mask.ravel()[index].astype(bool) & obj.contains(xyz, GLASS_MARGIN))
        found.append(xyz[keep])
        shares.append(np.full(int(keep.sum()), part))
    return np.vstack(found), np.concatenate(shares)


def target_box(key, item):
    """The rim goes into the scene even before pickup. The grasp keeps the wall width."""
    if model := item.get("model"):
        box = fixed_box(key, model.center, model.geometry.size)
        return replace(box, axes=model.rotation[None], cylinder=model.geometry.shape == "cylinder")
    size = item.get("payload_size", item["size"])
    body = fixed_box(key, item["center"], size)
    return replace(body, cylinder=item["shape"] in ("cylinder", "sphere"))


def observe(kin, frame, row, trackers, held, segment, completion, seq, *,
            robot_mask=None, mask_margin=None, observations=None, stroke=None,
            occupancy=None, segment_worker=None, target_provider=None, projection=None, fused=None, glass=None, best_view=None,
            releases=None):
    received = frame.received if frame.received is not None else monotonic()
    if completion:
        frame = predicted(frame,completion)
    if projection is None:
        projection = project_scene(kin, frame, row, held, stroke, robot_mask,
                                   occupancy is not None)
    xyz, colors, display, boxes, free, table, mask, keep, robot_mask = projection
    objects = []
    items = {}
    if mask_margin is None:
        mask_margin = MASK_MARGIN if observations is None else 0.
    silhouettes = {}
    if target_provider is not None:
        items, trackers = target_provider()
    elif observations is None:
        items = measure_targets(frame, trackers, held, segment, None, seq, segment_worker=segment_worker)
    else:
        items = {key: observations.get(key) or {"label": tr.label, "visible": False}
                 for key, tr in trackers.items()}
    support = {}
    if fused is None and occupancy is not None:
        fused = occupancy.targets(frame, trackers, held, items, projection, seq=seq, releases=releases)
    if fused is not None:
        published, support = fused
        items = items | published
    models = {k: obj["model"] for k, obj in items.items() if "model" in obj}
    for key, tracker in trackers.items():
        attached = next((a for a, h in held.items() if h[0] == key), None)
        if attached:
            if key in models:
                continue
            box = next(b for b in boxes if b.name == key)
            items[key] = {
                "label": tracker.label,
                "attached": attached,
                "visible": False,
                "center": tuple(box.center[0].tolist()),
                "axis": tuple(box.axes[0, :, 2].tolist()),
                "top": tuple((box.center[0] + box.axes[0, :, 2] * box.half[2]).tolist()),
                "size": tuple((box.half * 2).tolist()),
                "shape": getattr(getattr(held[attached], "geometry", None), "shape", "box"),
            }
            continue
        item = items[key]
        if not item.get("visible") and tracker.reason and "reason" not in item:
            item["reason"] = tracker.reason
        confirmed = support.get(key)
        if item.get("visible") or item.get("remembered"):
            obj = target_box(key, item)
            objects.append(obj)
            if glass is not None and key in models:
                continue  # live ownership is resolved on actual depth returns, before voxelization
            # Keep unsegmented returns, including other obstacles at the same height.
            inside = obj.contains(xyz)
            if obj.cylinder:
                # Empty corners of the old box may contain a different obstacle.
                radial = np.linalg.norm(xyz[:, :2] - obj.center[0, :2], axis=1) - max(obj.half[:2])
                inside &= radial <= 0
            free &= ~inside
            if confirmed is not None:
                selected = confirmed[mask][keep]
                silhouettes[key] = selected, obj.contains(xyz,.025)
            if item.get("source") in ("depth", "occluded", "released"):
                # The fitted wall owns only its measured surface. Never mask a neighbour by pixel ID.
                radial=np.linalg.norm(xyz[:,:2]-obj.center[0,:2],axis=1)
                free &= ~(obj.contains(xyz,.004)&(radial<=item.get("wall_radius",item["size"][0]/2)+.004))
                continue
            if mask_margin:
                # A successful live update binds tracker.mask to this RGB-D frame.
                # Never put masks into the public item or use them after a failed fit.
                pixels = tracker.mask if observations is None else item.get("mask")
                if pixels is None or pixels.shape != mask.shape:
                    continue
                selected = pixels[mask][keep].astype(bool, copy=False)
                if stroke is not None:
                    free &= ~(selected & obj.contains(xyz, mask_margin))
                else:
                    if obj.cylinder:
                        vertical = np.abs(xyz[:, 2] - obj.center[0, 2]) - obj.half[2]
                        near = np.hypot(np.maximum(radial, 0), np.maximum(vertical, 0)) <= mask_margin
                    else:
                        near = obj.contains(xyz, mask_margin)
                    silhouettes[key] = selected, near
    edges = {}
    absorbed = {}
    if silhouettes:
        # Assign before voxel reduction so an adjacent unmasked return in the
        # very same voxel survives. Overlapping masks cannot claim a point.
        unique = np.sum([selected for selected, _ in silhouettes.values()], axis=0) == 1
        for key, (selected, near) in silhouettes.items():
            owned = free & unique & selected & near
            if owned.any():
                # In live geometry mode the fitted body is the sole target
                # collider. Never also insert its silhouette as obstacles.
                if occupancy is None:
                    edges[key] = xyz[owned]
                else:
                    absorbed[key] = int(owned.sum())
                free &= ~owned
    if occupancy is not None:
        for key in tuple(occupancy.previous):
            if key not in trackers or key in models:
                occupancy.previous.pop(key)
            elif not items[key].get("visible") and not items[key].get("attached"):
                # Losing an unrelated label need not stop motion, but its last geometry
                # remains a collision object until a new observation resolves it.
                old=occupancy.previous[key]
                items[key] = dict(items[key], remembered=True, center=tuple(old.center[0].tolist()),
                                  size=tuple((old.half * 2).tolist()))
                objects.append(old)
    background = xyz[free]
    fixtures = ()
    if occupancy is not None:
        share = 1.0
        if glass is None:  # a scene without the perception nodes has no outlines
            background = xyz[free & (frame.depth[mask][keep] <= OBSTACLE_RANGE)]
        else:
            background, share = obstacle_points(frame, boxes, table, objects, trackers, glass, robot_mask, best_view,
                                                models=models, absorbed=absorbed)
        fixtures = occupancy.update_frame(background, frame, objects, [x[0] for x in held.values()],
                                          bodies=boxes, share=share, classified=glass is not None and bool(models),
                                          models=models.values())
        occupancy.counts["absorbed"] = absorbed
        background = np.empty((0, 3))
    elif len(background):
        _, idx = np.unique(np.floor(background / 0.005).astype(int), axis=0, return_index=True)
        background = background[idx]
    from ..l0.camera import BODY_JOINTS

    positions = getattr(frame, "positions", None)
    body = {k: positions[k] for k in BODY_JOINTS} if positions is not None else {}
    return SceneFrame(
        seq,
        received,
        frame.stamp,
        row,
        display,
        colors,
        items,
        World(table, tuple(objects), cKDTree(background), held, refine_mesh=True,
              stroke=stroke, edge_returns=edges, fixtures=fixtures, body_joints=body, models=models,
              held_shapes={arm: items[b[0]]["shape"] for arm, b in held.items() if b[0] in items}),
        getattr(frame, "depth_origin", None),
        frame if occupancy is not None else None, models=models,
    )


def straight_wall(xyz, circle, bottom, height, step=.01):
    """Height of the straight part when most of the body above it is clearly narrower, as in a bottle."""
    x,y,r = circle
    radial = np.linalg.norm(xyz[:,:2]-(x,y),axis=1)
    level = ((xyz[:,2]-bottom)//step).astype(int)
    top = 0
    for n in range(int(height//step)):
        ring = radial[level==n]
        if len(ring)<5:
            continue  # nothing seen here says nothing about the wall
        if np.median(ring)<r-.0035:
            break
        top = n+1
    above = radial[xyz[:,2]>bottom+top*step]
    # Without clear evidence of a narrower part, a poor fit must not shrink the wall.
    if top*step<.2*height or len(above)<20 or np.median(above)>r-.0035:
        return height
    return top*step


def fit_upright(item, table_z):
    """Use the observed side wall, independently of any simulator or object dimensions."""
    from scipy.optimize import least_squares

    xyz = item["cloud"]
    bottom, top = np.percentile(xyz[:,2],[3,99])
    if abs(bottom-table_z) <= REGISTRATION_M or np.count_nonzero(abs(xyz[:,2]-table_z) <= REGISTRATION_M) >= 12:
        bottom=table_z
    height=top-bottom
    side=xyz[(xyz[:,2]>bottom+.09*height)&(xyz[:,2]<bottom+.72*height),:2]
    if len(side)<30:
        return item
    center = np.asarray(item["center"][:2])
    radius = item["size"][0]/2
    # Rims and edge outliers can be much farther than the visible wall.
    # Use a bounded-influence circle fit and require a supported arc.
    fit=least_squares(lambda c: np.linalg.norm(side-c[:2],axis=1)-c[2],
                      [*center,radius],loss="cauchy", f_scale=.0025,max_nfev=20)
    x,y,r = fit.x
    if np.linalg.norm(center-fit.x[:2])>.015 or abs(r-radius)>.01 or np.median(abs(fit.fun))>.003:
        return item
    # The shoulder may be narrower than the usable wall. Measure it from the fitted surface.
    shell = xyz[np.abs(np.linalg.norm(xyz[:,:2]-fit.x[:2],axis=1)-r)<.0035,2]
    rim = min(top,float(np.percentile(shell,99))) if len(shell) else top
    wall_height = rim-bottom if rim-bottom>.65*height else straight_wall(xyz,fit.x,bottom,height)
    radial = np.linalg.norm(xyz[:,:2]-fit.x[:2],axis=1)
    observed = (xyz[:,2]>bottom+.005) & (xyz[:,2]<top+.003) & (radial<r+.004)
    # Estimate the outer profile separately. The side-wall fit measures the
    # grasp, but a flared lip must travel with the payload after attachment.
    outer = max(float(r),float(np.percentile(radial[observed],99))) if observed.any() else float(r)
    return dict(item,wall_height=wall_height,cloud=xyz[observed],
                center=(float(x),float(y),float(bottom+height/2)),
                size=(2*float(r),2*float(r),float(height)),wall_radius=float(r),
                payload_size=(2*outer,2*outer,float(height)))


def refit_wall(previous, points):
    """Re-observe an upright glass when a foreground finger crosses its segmentation."""
    from scipy.optimize import least_squares

    center = np.asarray(previous["center"])
    radius = previous["wall_radius"]
    height = previous["size"][2]
    xy = points[(np.abs(points[:,2] - center[2]) < .35*height),:2]
    xy = xy[np.abs(np.linalg.norm(xy-center[:2],axis=1)-radius)<.012]
    if len(xy)<30:
        return None
    fit = least_squares(lambda v:np.linalg.norm(xy-v,axis=1)-radius,center[:2],
                        loss="soft_l1",f_scale=.0015,max_nfev=10)
    inliers=xy[abs(fit.fun)<.003]
    if len(inliers)<30 or len(inliers)<len(xy)*.6:
        return None
    normals=(inliers-fit.x)/radius
    if np.linalg.eigvalsh(normals.T@normals/len(inliers))[0] < .04:
        return None
    return dict(previous,center=(*fit.x.tolist(),center[2]),source="depth",cloud=points[:0])


def patch_colors(frame, item):
    if frame.depth_source != "lingbot" or "cloud" not in item:
        return None
    uv = (item["cloud"] - frame.pose[:3,3]) @ frame.pose[:3,:3] @ frame.k.T
    x,y = np.rint(uv[:,:2]/np.maximum(uv[:,2:],.05)).astype(int).T
    h,w = frame.depth.shape
    if not ((x>=0)&(x<w)&(y>=0)&(y<h)).all():
        return None
    return frame.rgb[y,x].copy()


def visible_patch(frame, previous, reference=None):
    """Verify still-visible surface patches, including the rim when a palm obscures the wall."""
    cloud = previous["cloud"]
    cam = (cloud-frame.pose[:3,3])@frame.pose[:3,:3]
    uv = cam @ frame.k.T
    x,y = np.rint(uv[:,:2]/np.maximum(cam[:,2:],.05)).astype(int).T
    h,w=frame.depth.shape
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)
    depth=frame.depth[y[inside],x[inside]]
    same=abs(depth-cam[inside,2])<.003
    matched=cloud[inside][same]
    if len(matched)<30:
        return False
    span=np.ptp(matched,axis=0)
    radius = previous["wall_radius"]
    if np.linalg.norm(span[:2])<=radius:
        return False
    far = np.sum(depth>cam[inside,2]+.012)
    if far < len(matched)*.25:
        return True
    if reference is None or np.sum(depth<cam[inside,2]-.012) < len(depth)*.25:
        return False
    # A partial occlusion can change predicted depth through a transparent
    # surface. Require distributed, joint RGB and depth evidence on the rim.
    rgb = frame.rgb[y[inside], x[inside]]
    agree = abs(rgb.astype(np.int16)-reference[inside]).mean(axis=1)<15
    stable = cloud[inside][same & agree]
    return (len(stable)>=max(60,len(cloud)*.1) and len(stable)>far
            and np.linalg.eigvalsh(np.cov(stable[:,:2].T))[0] > (.2*radius)**2)


def wall_pixels(frame, mask):
    """Keep RGB and predicted range only where a target was segmented."""
    if mask is None or frame.depth_source != "lingbot":
        return None
    y,x = np.nonzero(mask)
    return frame.pose, frame.k, y,x,frame.rgb[y,x],frame.depth[y,x]


def stationary_pixels(frame, reference):
    """Re-identify mask pixels after the cylinder has independently matched."""
    if reference is None:
        return None
    pose,k,y,x,rgb,z = reference
    if not np.allclose(frame.pose,pose) or not np.allclose(frame.k,k):
        return None
    # Specular edges can move a pixel during contact. Keep foreground
    # mismatches. A farther prediction behind a confirmed surface cannot
    # establish a second solid on the same segmented ray.
    delta = frame.depth[y,x]-z
    same = (np.abs(frame.rgb[y,x].astype(np.int16)-rgb).mean(axis=1)<10)
    same = (same & (abs(delta)<.025)) | ((delta>=0) & (delta<.05))
    result = np.zeros(frame.depth.shape,bool)
    result[y[same],x[same]] = True
    return result
