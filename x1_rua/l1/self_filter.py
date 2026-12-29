"""Tell the robot's own surface from obstacles in a predicted depth image.

Link meshes are rasterized into an exact perspective-correct Z-buffer, then compared with the
current depth prediction to estimate per-link error bounds online—no fixed margin per camera,
scene or link.
"""

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .. import native

GRID = 640  # target width for triangle rasterization (full resolution on 640x360)
REGISTRATION_M = 0.006  # same calibration tolerance as the 3D self filter, also the least margin
MAX_MARGIN_M = 0.030  # anything further in front of a link is always an obstacle
SPREADS = 3.0  # accepted error above its centre, in standard deviations
MIN_PIXELS = 50  # minimum interior cells for per-link error estimation
FLAT_M = 0.03  # larger depth steps between neighbours are an edge and say nothing about the error
NEAR_M = 0.03

_SQUARE = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], float)
_UNIT_CUBOID = np.ascontiguousarray(
    np.concatenate([np.insert(_SQUARE, axis, side, 1) for axis in range(3) for side in (-1, 1)]).reshape(-1, 3, 3)
)


def _project_links(frame, boxes, scale, links=None):
    """Exact nearest/farthest surface depth per cell for the front-most link, plus link id."""
    h, w = frame.depth.shape
    rows, cols = -(-h // scale), -(-w // scale)
    near = np.full((rows, cols), np.inf, np.float32)
    far = np.full((rows, cols), -np.inf, np.float32)
    owner = np.full((rows, cols), -1, np.int32)
    scratch_near = np.full((rows, cols), np.inf, np.float32)
    scratch_far = np.full((rows, cols), -np.inf, np.float32)
    origin, axes = frame.pose[:3, 3], frame.pose[:3, :3]
    fx, fy = float(frame.k[0, 0]) / scale, float(frame.k[1, 1]) / scale
    cx = (float(frame.k[0, 2]) - (scale - 1) * 0.5) / scale
    cy = (float(frame.k[1, 2]) - (scale - 1) * 0.5) / scale
    if links is None:
        links = {}
    for box in boxes:
        if box.link < 0:
            continue
        tris = box.surface.reshape(-1, 3, 3) if box.surface is not None else _UNIT_CUBOID * box.half
        rot = axes.T @ box.axes[0]
        trans = axes.T @ (box.center[0] - origin)
        # A held body keeps its own name. Fingers and other parts count with their link.
        name = box.name if box.link == 8 else (box.name.split(".")[0], box.link)
        link_id = links.setdefault(name, len(links))
        native.core.rasterize_box(
            tris, rot, trans, link_id, fx, fy, cx, cy, NEAR_M, near, far, owner, scratch_near, scratch_far
        )
    return near, far, owner


def expected_depth(frame, boxes, scale):
    """Nearest robot surface and the link it belongs to. Infinite where there is none."""
    near, _, owner = _project_links(frame, boxes, scale)
    return near, owner


def error_margin(error):
    """How far in front of its true place a link may appear, from the lower side of its error.

    An obstacle can only make a link look nearer, which raises the upper side. The lower
    quartile is untouched until most of the link is covered.
    """
    low, quartile = np.percentile(error, [5, 25])
    spread = max((quartile - low) / 0.971, 0.001)
    return float(np.clip(quartile + (0.674 + SPREADS) * spread, REGISTRATION_M, MAX_MARGIN_M))


def far_error_margin(error):
    """How far behind its true surface a link may appear, from the upper side of its error.

    A foreground obstacle shifts measured - expected negative, leaving the upper tail untouched.
    """
    quartile, high = np.percentile(error, [75, 95])
    spread = max((high - quartile) / 0.971, 0.001)
    return float(np.clip(quartile + (SPREADS - 0.674) * spread, REGISTRATION_M, MAX_MARGIN_M))


def _continuous(frame, depth, pixels, ends, rim):
    """Follow each short segment to a visible link. Require support in both depth maps."""
    delta = ends - pixels
    t = np.linspace(0, 1, int(abs(delta).max()) + 1)
    samples = np.rint(pixels[:, None, :] + delta[:, None, :] * t[:, None]).astype(int)
    xx, yy = samples.transpose(2, 0, 1)
    measured = depth[yy, xx]
    line = measured[:, :1] + (measured[:, -1:] - measured[:, :1]) * t
    raw = frame.depth[yy, xx]
    seen = raw > 0.05
    distinct = np.any(np.diff(samples, axis=1) != 0, axis=2)
    return ((abs(measured - line) <= REGISTRATION_M).all(1)
            & (~seen | (abs(raw - measured) <= rim)).all(1)
            & ((seen[:, 1:] & distinct).sum(1) >= 2))  # two further returns along each segment


def _seams(frame, depth, candidates, matched, owner, links, scale, rim):
    """Only bridge opposing, depth-supported edges on adjacent links of the same arm."""
    y, x = np.nonzero(candidates)
    if not len(y):
        return
    pixels = np.column_stack((x, y))
    rays = np.linalg.inv(frame.k).T

    def xyz(u, v):
        return (np.column_stack((u, v, np.ones(len(u)))) @ rays) * depth[v, u, None]

    points = xyz(x, y)
    supports = {}
    for name, label in links.items():
        if isinstance(name, str):  # payload
            continue
        v, u = np.nonzero(matched & (owner == label))
        if len(u) < MIN_PIXELS:
            continue
        u = np.minimum(u * scale + scale//2, depth.shape[1] - 1)
        v = np.minimum(v * scale + scale//2, depth.shape[0] - 1)
        surface = xyz(u, v)
        # The nearer edge must be within the existing self-filter cap.
        distance, nearest = cKDTree(surface).query(points, distance_upper_bound=2 * MAX_MARGIN_M)
        supports[name] = distance, nearest, surface, np.column_stack((u, v))

    for (arm, link), first in supports.items():
        second = supports.get((arm, link + 1))
        if second is None:
            continue
        da, db = first[0], second[0]
        ids = np.flatnonzero((np.minimum(da, db) <= MAX_MARGIN_M) & np.isfinite(da + db))
        a, b = (surface[nearest[ids]] - points[ids] for _, nearest, surface, _ in (first, second))
        # A surface nearer than the segment joining the links is independent.
        delta = a - b
        fraction = (a * delta).sum(1) / (delta * delta).sum(1)
        offset = a[:, 2] - fraction * delta[:, 2]
        ids = ids[((a * b).sum(1) < 0) & (abs(offset) <= REGISTRATION_M)]
        for _, nearest, _, anchors in (first, second):
            if not len(ids):
                break
            ids = ids[_continuous(frame, depth, pixels[ids], anchors[nearest[ids]], rim)]
        yield y[ids], x[ids]


def robot_pixels(frame, boxes, rim=REGISTRATION_M, *, reference=None, candidates=None):
    """Pixels showing the robot or hidden behind it. Foreground and background obstacles stay visible.

    rim: how far beside the outline readings at the depth of the link still belong to it.
    """
    h, w = frame.depth.shape
    scale = max(1, round(w / GRID))
    links = {}
    near, far, owner = _project_links(frame, boxes, scale, links)
    rows, cols = near.shape
    drawn = np.isfinite(near)
    if not drawn.any():
        return np.zeros((h, w), bool)
    k3 = np.ones((3, 3), np.uint8)
    # Even for raw obstacle returns the registration error is estimated from LingBot only.
    depth = frame.depth if reference is None else reference
    if scale > 1:
        y = np.minimum(np.arange(rows) * scale + scale // 2, h - 1)
        x = np.minimum(np.arange(cols) * scale + scale // 2, w - 1)
        measured = depth[np.ix_(y, x)]
    else:
        measured = depth
    surface = np.where(drawn, near, 9.0).astype(np.float32)
    # Compare only inside the outline (~4 px inset) and away from depth steps.
    inset = max(3, 2 * max(1, round(4 / scale)) + 1)
    usable = (
        (cv2.erode(drawn.astype(np.uint8), np.ones((inset, inset), np.uint8)) > 0)
        & (cv2.dilate(surface, k3) - cv2.erode(surface, k3) < FLAT_M)
        & (measured > 0.05)
    )
    min_cells = max(MIN_PIXELS, round(400 / (scale * scale)))
    error = near - measured
    whole_near = error_margin(error[usable]) if usable.sum() >= min_cells else REGISTRATION_M
    whole_far = far_error_margin(-error[usable]) if usable.sum() >= min_cells else REGISTRATION_M
    near_margin = np.full((rows, cols), whole_near, np.float32)
    far_margin = np.full((rows, cols), whole_far, np.float32)
    for link in np.unique(owner[usable]):
        own = usable & (owner == link)
        if own.sum() >= min_cells:
            near_margin[owner == link] = error_margin(error[own])
            far_margin[owner == link] = far_error_margin(-error[own])

    def upsample(grid):
        return cv2.resize(grid, (cols * scale, rows * scale), interpolation=cv2.INTER_NEAREST)[:h, :w]

    # Inside the exact silhouette, the opaque robot blocks everything behind it.
    core_drawn = upsample(drawn.astype(np.uint8)) > 0 if scale > 1 else drawn
    core_near = np.where(drawn, near - near_margin, 9.0).astype(np.float32)
    if scale > 1:
        core_near = upsample(core_near)
    mask = core_drawn & (frame.depth >= core_near)

    # Project each cell's 6 mm registration tolerance at its own depth:
    # - inside the robot silhouette (core_drawn): covers sloped faces and robot-to-robot seams
    #   (depth >= lo), while still keeping foreground obstacles nearer than lo;
    # - outside the silhouette (~core_drawn): masks only returns inside that link's own depth
    #   band [lo, hi], keeping background obstacles beside and behind the arm visible.
    focal = float(max(frame.k[0, 0], frame.k[1, 1]))
    radii = np.zeros((rows, cols), np.int32)
    radii[drawn] = np.maximum(
        1, np.ceil(rim * focal / np.maximum(0.20, near[drawn]) / scale).astype(np.int32)
    )
    # A square is separable, which matters for the many wide kernels of a large rim.
    shape = cv2.MORPH_ELLIPSE if rim == REGISTRATION_M else cv2.MORPH_RECT
    for r in np.unique(radii[drawn]):
        band = drawn & (radii == r)
        kernel = cv2.getStructuringElement(shape, (2 * int(r) + 1,) * 2)
        lo = cv2.erode(np.where(band, near - near_margin, 9.0).astype(np.float32), kernel)
        hi = cv2.dilate(np.where(band, far + far_margin, -1.0).astype(np.float32), kernel)
        if scale > 1:
            lo, hi = upsample(lo), upsample(hi)
        in_band = (lo < 8.0) & (frame.depth >= lo)
        mask |= in_band & (core_drawn | (frame.depth <= hi))
    if candidates is not None:
        # Only raw returns behind the observed surface, outside the model silhouette.
        candidates = candidates & ~mask & ~core_drawn & (frame.depth >= depth) & (frame.depth - depth <= rim)
        matched = drawn & (error >= -far_margin) & (error <= near_margin) & (abs(error) <= rim)
        for indices in _seams(frame, depth, candidates, matched, owner, links, scale, rim):
            mask[indices] = True
    return mask
