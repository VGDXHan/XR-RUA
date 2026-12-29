"""Locate upright circular openings in a calibrated head view."""

import cv2
import numpy as np

EDGE_SUPPORT = 0.15  # normalised fourth-power alignment, about 0.62 before the power


def center_band(radius):
    """Uncertainty in the centre, limited by the 12 mm fitted wall band on wide vessels."""
    return min(radius / 4, 0.012)


def rim_center(frame, item, *, strainer=False) -> np.ndarray | None:
    fit = fit_rim(frame, item, strainer=strainer)
    return None if fit is None else fit[0]


def _normals(uv):
    tangent = np.roll(uv, 1, axis=1) - np.roll(uv, -1, axis=1)
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    return normal / np.linalg.norm(normal, axis=-1, keepdims=True)


def _edge_scores(gray, uv, inside, band):
    """Alignment of local image gradients with a projected curve's normal (closed curve or discard its ends)."""
    normal = _normals(uv)
    gradients = cv2.spatialGradient(gray)
    if inside is not None:
        # A Sobel sample must not see across the crop boundary.
        invalid = cv2.erode(inside, np.ones((3, 3), np.uint8)) == 0
        for g in gradients:
            g[invalid] = 0

    def at(sample):
        dx, dy = (cv2.remap(g, sample, None, cv2.INTER_LINEAR).astype(np.float32) / 8 for g in gradients)
        # Weight down the noise floor. Metal edges can reverse contrast along one curve.
        alignment = (dx * normal[..., 0] + dy * normal[..., 1]) / (np.hypot(dx, dy) + 4)
        return alignment ** 4

    center = at(uv)
    best = center.copy()
    for offset in range(1, band + 1):
        np.maximum(best, at(uv + offset * normal), out=best)
        np.maximum(best, at(uv - offset * normal), out=best)
    return center, best


def edge_match(gray, uv, inside=None):
    return _edge_scores(gray, uv, inside, 0)[0]


def held_edges(gray, uv, clear):
    """Use the full blur and Sobel footprint (2 + 1 pixels) on either side of the lip."""
    visible = cv2.remap(clear, uv, None, cv2.INTER_NEAREST)
    exposed = visible.sum(axis=1)
    center, best = _edge_scores(gray, uv, clear, 3)
    best *= visible
    arcs = (best > EDGE_SUPPORT).reshape(len(uv), 8, -1).mean(axis=2)
    contrast = best.sum(axis=1) / exposed.clip(min=1)
    ok = (exposed >= uv.shape[1] / 2) & ((arcs >= .5).sum(axis=1) >= 4) & (contrast >= .30)
    # A nearby edge can confirm the rim. Prefer the closer fit when ranking candidates.
    exact = (center * visible).sum(axis=1) / exposed.clip(min=1)
    return ok, contrast, exact


def supports_rim(frame, top, radius, bearing):
    """Check one silhouette-derived circle against the unmasked image, including the near lip."""
    angle = bearing + np.linspace(0, 2 * np.pi, 48, endpoint=False)
    points = top + radius * np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)]
    projected = (points - frame.pose[:3, 3]) @ frame.pose[:3, :3] @ frame.k.T
    uv = (projected[:, :2] / projected[:, 2:])[None].astype(np.float32)
    # The contour runs through boundary pixel centres. Include one neighbouring pixel on either side.
    normal = _normals(uv)
    gray = cv2.GaussianBlur(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1)
    match = edge_match(gray, np.concatenate((uv - normal, uv, uv + normal))).max(axis=0)
    return (match > EDGE_SUPPORT).reshape(4, -1).mean(axis=1).min() >= 1 / 3


def held_rim(frame, top, radius, wall, height, visible):
    """Find a held rim in 3D. The measured diameter fixes scale, the near wall constrains range."""
    camera = frame.pose[:3, 3]
    away = top - camera
    away[2] = 0
    if top[2] >= camera[2] or np.linalg.norm(away) < radius:
        return None
    away /= np.linalg.norm(away)
    side = np.cross([0, 0, 1], away)
    # The grip must still overlap the vessel. Use the standing fit's vertical search band.
    along, across, up = np.mgrid[-1:1:25j, -.5:.5:13j, -1:1:13j].reshape(3, -1)
    centers = top + radius * (along[:, None] * away + across[:, None] * side)
    centers[:, 2] += up * min(height / 4, 0.025)
    project = frame.pose[:3, :3] @ frame.k.T
    origin = (centers - camera) @ project

    def pixels(offsets):
        rays = origin[:, None] + offsets @ project
        return (rays[..., :2] / rays[..., 2:]).astype(np.float32), rays[..., 2]

    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)[:, None]
    circle = np.cos(angle) * away + np.sin(angle) * side
    uv, _ = pixels(radius * circle)
    gray = cv2.GaussianBlur(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1)
    clear = visible.astype(np.uint8)
    ok, contrast, exact = held_edges(gray, uv, clear)

    # Transparent rims often return the background. Sample the facing third of the
    # wall above and below the fingers, leaving the lip and foot out of the fit.
    arc = circle[16:33]
    levels = np.linspace(.15, .85, 7)
    front = np.repeat(wall * arc, len(levels), axis=0)
    front[:, 2] = -height * np.tile(levels, len(arc))
    xy, depth = pixels(front)
    observed = cv2.remap(frame.depth, xy, None, cv2.INTER_NEAREST)
    seen = cv2.remap(clear, xy, None, cv2.INTER_NEAREST).astype(bool)
    hits = (seen & (abs(observed - depth) <= .012)).sum(axis=1)  # object fusion surface band
    # Discount gripper occlusion, but require at least half the rim and half of one
    # wall row in total. An isolated edge under a finger cannot locate the opening.
    support = hits / seen.sum(axis=1).clip(min=1)
    # Once half of the exposed wall agrees, favour the rim over more depth votes
    # from the background through the wall. Use grip height to break range/height ambiguity.
    score = (contrast + .5 * exact) * support.clip(max=.5) / (1 + .5 * up**2)
    score[~ok | (hits < len(arc) / 2) | (support < 1 / 3)] = 0
    best = score.argmax()
    return centers[best] if score[best] else None


def fit_rim(frame, item, *, strainer=False, mask=None):
    """Hold the measured range fixed while refining lateral position and height in one view."""
    radius, height = item["size"][0] / 2, item["size"][2]
    top = np.array(item["center"]) + [0, 0, height / 2]
    camera = frame.pose[:3, 3]
    side = np.cross(top - camera, [0, 0, 1])
    if top[2] >= camera[2] or np.linalg.norm(side) < radius:
        return None  # need to see into the opening and distinguish height from diameter
    side /= np.linalg.norm(side)

    # Wide mouths, up to a flared lip. Stay within the wall fit's 12 mm surface band
    # laterally and the 25 mm glass margin vertically. Roughly 2 mm spacing for an 80 mm body.
    dx, dz, scale = np.mgrid[-1:1:11j, -1:1:25j, 0.9:1.5:13j].reshape(3, -1)
    centers = top + dx[:, None] * center_band(radius) * side
    centers[:, 2] += dz * min(0.6 * radius, height / 4, 0.025)
    angle = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)]
    project = frame.pose[:3, :3] @ frame.k.T
    rays = ((centers - camera) @ project)[:, None, :] + (scale * radius)[:, None, None] * (circle @ project)
    uv = (rays[..., :2] / rays[..., 2:]).astype(np.float32)

    gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    if mask is not None:
        gray[~mask] = 0  # keep the target silhouette and its interior, never a neighbour's edges
    gray = cv2.GaussianBlur(gray, (5, 5), 1)
    match = edge_match(gray, uv)
    # Prefer the measured wall. A strainer covers part of the rim: use the arc length
    # supported by edges, up to the projected search radius, then test the divider separately.
    score = match.mean(axis=1) / (1 + (dx**2 + dz**2) / 4)
    if strainer:
        # The fitted envelope includes projections above the recessed plate. Prefer the
        # lower of two similarly supported outlines (the same 25% search-limit weight).
        best = (score * np.minimum(scale, 1.25) * (1 - dz / 4)).argmax()
        return centers[best], scale[best] * radius
    support = (match > EDGE_SUPPORT).reshape(len(centers), 4, -1).mean(axis=2)
    score[support.min(axis=1) < 1 / 3] = 0
    best = score.argmax()
    return (centers[best], scale[best] * radius) if score[best] >= 0.30 else None
