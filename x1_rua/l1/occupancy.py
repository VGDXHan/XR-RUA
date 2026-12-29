"""Reduce live depth to occupied voxels."""

import numpy as np
from scipy.spatial import cKDTree

from ..l0.geometry import fixed_box

VOXEL = 0.010
MIN_COVER = 0.15  # Seen share of a voxel face that makes it occupied, 12 points of the X1 head camera at 0.8 m.
EMBEDDED = 0.001  # a voxel this far inside the arm or a target is not an obstacle (user, 2026-12-24)


def _codes(cells):
    # The lift_link workspace is bounded to ±1.3 m.
    return (cells[:, 0] * 1024 + cells[:, 1]) * 1024 + cells[:, 2]


def _cells(points, frame, share=1.0):
    """Voxels holding enough points of one exposure. The number scales with range and camera resolution.

    share: part of the pixels that have a reading at all where this kind of depth sees well.
    """
    cells = np.floor(points / VOXEL).astype(np.int64)
    keys, first, inverse = np.unique(_codes(cells), return_index=True, return_inverse=True)
    z = (points - frame.pose[:3, 3]) @ frame.pose[:3, 2]
    pixel = z / (np.sqrt(frame.k[0, 0] * frame.k[1, 1]) * VOXEL)  # its width as a share of a voxel
    keep = np.bincount(inverse, pixel**2 / share, len(keys)) >= MIN_COVER
    return cells[first[keep]]


def embedded(mid, bodies):
    """Voxels that reach at least EMBEDDED into one of the convex bodies."""
    inside = np.zeros(len(mid), bool)
    h = VOXEL / 2
    for box in bodies:
        r = box.axes[0]
        at = np.flatnonzero(~inside & (abs((mid - box.center[0]) @ r) <= box.half + h * np.sqrt(3)).all(axis=1))
        if not len(at):
            continue
        d = mid[at] - box.center[0]
        local = d @ r
        # Smallest gap along the faces of the body, then along those of the voxel.
        if box.cylinder:
            radius, height = box.half[0], box.half[2]
            radial = np.linalg.norm(local[:, :2], axis=1)
            out = local[:, :2] / np.maximum(radial, 1e-9)[:, None] @ r[:, :2].T
            gap = np.maximum(radial - radius - h * abs(out).sum(1), abs(local[:, 2]) - height - h * abs(r[:, 2]).sum())
            reach = radius * np.sqrt(np.maximum(0, 1 - r[:, 2] ** 2)) + height * abs(r[:, 2])
            low, high = -reach, reach
        elif box.planes is not None:
            n = box.planes[:, :3]
            gap = (local @ n.T + box.planes[:, 3] - h * abs(n @ r.T).sum(1)).max(axis=1)
            corners = np.asarray(box.support) @ r.T
            low, high = corners.min(axis=0), corners.max(axis=0)
        else:
            gap = (abs(local) - box.half - h * abs(r).sum(axis=0)).max(axis=1)
            reach = abs(r) @ box.half
            low, high = -reach, reach
        gap = np.maximum(gap, np.maximum(low - d, d - high).max(axis=1) - h)
        inside[at[gap <= -EMBEDDED]] = True
    return inside


def _target_volume(mid, model):
    """The same oriented parts as the planner, inflated only for voxel removal."""
    from .self_filter import REGISTRATION_M

    # The measured fit error is capped at REGISTRATION_M. Include half a
    # cell diagonal because grid coordinates describe centres, not surfaces.
    margin = REGISTRATION_M + model.geometry.error_m + VOXEL * np.sqrt(3) / 2
    local = (mid - model.center) @ model.rotation
    return np.logical_or.reduce([part.contains(local, -margin) for part in model.geometry.parts])


def depth_support(depth, *, prediction=False):
    """Reject flying edge pixels before projecting predicted depth, never modify the camera buffer."""
    import cv2

    valid = (depth > 0.05) & (depth < 3.0)
    window = cv2.getStructuringElement(cv2.MORPH_RECT if prediction else cv2.MORPH_CROSS, (3, 3))
    near = cv2.erode(np.where(valid, depth, np.inf), window)
    far = cv2.dilate(np.where(valid, depth, -np.inf), window)
    if prediction:
        # Predicted edge transitions can cover several pixels on both
        # sides of a discontinuity. Reject inconsistent 3x3 patches.
        return valid & (far <= near + np.maximum(.025,.04*depth))
    return valid & (np.maximum(far - depth, depth - near) <= np.maximum(0.025, 0.04 * depth))


class DynamicOccupancy:
    """Voxels occupied in the latest exposure. What the camera does not see at that moment is not an obstacle."""

    def __init__(self):
        self.counts = {}
        self.last_stamp = None
        self.previous = {}  # last geometry of the tracked objects
        # It imports tracking, which imports this module.
        from .object_fusion import ObjectFusion

        self.targets = ObjectFusion()
        self.result = ()

    def update_frame(self, points, frame, objects, attached, *, bodies=(), share=1.0, classified=False, models=()):
        stamp = frame.stamp
        if stamp == self.last_stamp:
            return self.result
        if self.last_stamp is not None and stamp < self.last_stamp:
            self.__init__()
        self.last_stamp = stamp
        if not classified:
            self.previous.update({b.name: b for b in objects})
        for key in attached:
            self.previous.pop(key, None)
        mid = (_cells(points, frame, share) + 0.5) * VOXEL
        filled = np.zeros(len(mid), bool) if classified else embedded(mid, (*bodies, *objects))
        for model in models:
            if model.pose.source in ("head", "depth", "attached"):
                filled |= _target_volume(mid, model)
        mid = mid[~filled]
        self.counts = {"embedded": int(filled.sum()), "raw": len(points), "current": len(mid)}
        size = np.full(3, VOXEL)
        self.result = tuple(fixed_box(f"障碍{i}", center, size) for i, center in enumerate(mid, 1))
        return self.result


def _target_returns(model, local, rays, depth_ratio, tree, tolerance):
    """Expand only at a measured surface of a segmented target, in its own frame."""
    from .self_filter import REGISTRATION_M

    centered = local - model.center_offset
    # One registration error plus the measured fit error (itself capped at registration).
    padding = REGISTRATION_M + model.geometry.error_m
    inside = np.logical_or.reduce([part.contains(centered, -padding) for part in model.geometry.parts])
    surface = local[inside] + (rays[inside] @ model.rotation) * (depth_ratio[inside] - 1)[:, None]
    confirmed = np.zeros(len(local), bool)
    confirmed[inside] = tree.query(surface)[0] <= tolerance[inside]
    return confirmed


def _target_cells(frame, model, outline, points, delta):
    """Resolve the whole segmented surface, including holes in the sparse pickup cloud."""
    from .object_fusion import EXPOSED, SURFACE
    from .self_filter import REGISTRATION_M

    # Verify that the tracked surface still agrees with the live depth. An
    # intervening layer must not acquire the identity of the object behind it.
    cloud = model.measured_surface @ model.rotation.T + model.pose.transform[:3, 3]
    camera = (cloud - frame.pose[:3, 3]) @ frame.pose[:3, :3]
    uv = camera @ frame.k.T
    u, v = np.rint(uv[:, :2] / np.maximum(camera[:, 2:], .05)).astype(int).T
    h, w = frame.depth.shape
    visible = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (camera[:, 2] > .05)
    y, x = v[visible], u[visible]
    depth = frame.depth[y, x]
    valid = outline[y, x] & (depth > .05)
    residual = (depth - camera[visible, 2])[valid]
    # Use the same minimum surface support as object_fusion.Evidence.in_place.
    if len(residual) < 30:
        return np.zeros(len(points), bool)
    error = np.median(abs(residual))
    if error > SURFACE:
        return np.zeros(len(points), bool)

    mid = (np.floor(points / VOXEL) + .5) * VOXEL
    inside = _target_volume(mid, model)
    if inside.sum() < 30 or np.median(delta[inside]) < -REGISTRATION_M:
        return np.zeros(len(points), bool)
    # The held pose follows measured joints even when the hand obscures part of the surface.
    # For unbound targets require agreement of the visible outline as well.
    foreground = residual < -REGISTRATION_M
    if error > REGISTRATION_M or (model.pose.source != "attached" and foreground.mean() >= EXPOSED):
        inside &= delta > REGISTRATION_M
    # A small foreground patch may not affect the whole outline's median.
    actual = (points - model.center) @ model.rotation
    body = np.logical_or.reduce([part.contains(actual, -REGISTRATION_M) for part in model.geometry.parts])
    inside &= body | (delta >= -REGISTRATION_M)
    exposed = inside & ~body
    if foreground.any() and exposed.any():
        samples = camera[visible][valid][foreground]
        samples = samples * (depth[valid][foreground] / samples[:, 2])[:, None]
        query = (points[exposed] - frame.pose[:3, 3]) @ frame.pose[:3, :3]
        # Three samples support a patch instead of one isolated depth reading.
        inside[exposed] = cKDTree(samples).query(query, k=3)[0][:, -1] > REGISTRATION_M
    return inside


def _held_cells(model, points, rays, ratio, delta, material, pixel):
    """Test current returns against the bound parts at this exposure's measured flange pose."""
    from .self_filter import REGISTRATION_M
    from .tracking import GLASS_MARGIN

    def excess(xyz):
        local = (xyz - model.center) @ model.rotation
        return np.minimum.reduce([part.excess(local) for part in model.geometry.parts])

    # Reproject the LingBot measurements on the same rays. Estimate agreement
    # with the current parts, even when the previous outline has not caught up.
    live = excess(points + rays * (ratio - 1)[:, None])
    near = live <= GLASS_MARGIN
    if near.sum() < 30 or np.median(delta[near]) < -REGISTRATION_M:
        return np.zeros(len(points), bool)
    error = max(0., np.median(live[near]))
    half_cell = VOXEL * np.sqrt(3) / 2
    if error > half_cell:
        return np.zeros(len(points), bool)

    # Keep one registration tolerance plus the observed excess, capped at two.
    pad = REGISTRATION_M + min(error, REGISTRATION_M)
    gap = excess(points)
    core = (gap <= -EMBEDDED) | (material & (gap <= REGISTRATION_M))
    fringe = (gap <= pad) & (live <= pad) & (delta >= -REGISTRATION_M)
    # A segmented sensor return behind the visible face can still vote in
    # its boundary voxel. Keep the cell extent out of the foreground test.
    rear = (delta > pixel) & (live <= pad + half_cell) & (gap <= pad + half_cell)
    rear &= material | ((gap <= REGISTRATION_M) & (delta <= GLASS_MARGIN))
    return core | rear | (fringe & (material | (delta <= GLASS_MARGIN)))


def assign_surface(frame, models, trackers, glass, points, pixels, free, absorbed):
    """Claim unique returns on a model surface or in its confirmed segmented cells."""
    from .self_filter import REGISTRATION_M
    from .tracking import GLASS_MARGIN

    candidates = {}
    count = np.zeros(len(points), np.int32)
    optical = (points - frame.pose[:3, 3]) @ frame.pose[:3, 2]
    dense = frame.depth.ravel()[pixels]
    delta = optical - dense
    material = glass.ravel()[pixels]
    pixel = optical / np.sqrt(frame.k[0, 0] * frame.k[1, 1])
    for key, model in models.items():
        if model.pose.source in ("memory", "occluded") or not len(model.measured_surface):
            continue
        tracker = trackers[key]
        if model.pose.source in ("attached", "released"):
            outline = glass
        elif tracker.mask is not None and tracker.gray is not None and not tracker.pending:
            outline = tracker.mask
        else:
            continue
        # A moving hand can split or outpace the last material outline.
        edge = np.zeros(len(points), bool)
        bound = model.pose.source == "attached" and model.geometry.center_known
        if bound and frame.depth_source == "lingbot":
            edge = free & ~material & (dense > .05)
            edge &= (abs((points - model.center) @ model.rotation)
                     <= np.asarray(model.geometry.size) / 2 + 2 * REGISTRATION_M).all(1)
        ids = np.flatnonzero(free & (outline.ravel()[pixels] | edge))
        if not len(ids):
            continue
        # Pixel range quantization and measured fit residual, bounded by the calibrated limits.
        tolerance = np.minimum(GLASS_MARGIN, REGISTRATION_M + model.geometry.error_m + pixel[ids])
        local = (points[ids] - model.pose.transform[:3, 3]) @ model.rotation
        tree = cKDTree(model.measured_surface)
        distance = tree.query(local, distance_upper_bound=GLASS_MARGIN)[0]
        match = ~edge[ids] & (abs(delta[ids]) <= tolerance) & (distance <= tolerance)
        if model.pose.source in ("head", "depth", "attached") and frame.depth_source == "lingbot":
            owned = dense[ids] > .05
            for other, track in trackers.items():
                # Other bound trackers have frozen pickup masks. Their current
                # parts participate in the same unique-owner vote below.
                if other in models and models[other].pose.source == "attached":
                    continue
                if other != key and track.mask is not None:
                    owned &= ~track.mask.ravel()[pixels[ids]].astype(bool, copy=False)
            segmented = owned & material[ids]
            if segmented.any():
                match[segmented] |= _target_cells(frame, model, outline, points[ids[segmented]], delta[ids[segmented]])
            if bound:
                j = ids[owned]
                match[owned] |= _held_cells(
                    model, points[j], points[j] - frame.pose[:3, 3], dense[j] / optical[j],
                    delta[j], material[j], pixel[j]
                )
            # Require agreement with the recorded surface within half a cell
            # plus registration error for both the raw and the projected return.
            border = owned & edge[ids] & (distance <= REGISTRATION_M + VOXEL / 2)
            tolerance[border] = REGISTRATION_M + VOXEL / 2
            # Retain the original per-ray test for sparse or partially covered views.
            extra = (segmented | border) & ~match & (delta[ids] > pixel[ids]) & (delta[ids] <= GLASS_MARGIN)
            if model.geometry.center_known and extra.any():
                j = ids[extra]
                match[extra] = _target_returns(
                    model, local[extra], points[j] - frame.pose[:3, 3], dense[j] / optical[j], tree, tolerance[extra]
                )
        candidates[key] = ids[match]
        count[candidates[key]] += 1
    for key, ids in candidates.items():
        owned = ids[count[ids] == 1]
        free[owned] = False
        if absorbed is not None:
            absorbed[key] = absorbed.get(key, 0) + len(owned)
