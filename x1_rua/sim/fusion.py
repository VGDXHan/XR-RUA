"""Synchronized RGB-D estimates for the two upright station vessels, in lift_link."""

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..l0.camera import Frame
from ..l0.geometry import fixed_box
from ..l1.scene import MAX_AGE, SHIFT
from .scene import CUP_H, CUP_R, SHAKER_R, SPOUT_Z, TABLE_Z

MEMORY_SECONDS = 0.8
MIN_POINTS = 30


@dataclass(frozen=True)
class View:
    name: str
    frame: Frame
    ids: np.ndarray


def calibrated_views(packet, head):
    """Never borrow extrinsics or a segmentation image from a different capture."""
    views = {}
    for name, (f, ids) in packet.items():
        if (
            f.received is None
            or f.stamp != head.stamp
            or f.received != head.received
            or f.depth is None
            or f.pose is None
            or f.k is None
            or ids.shape != f.depth.shape
        ):
            continue
        k = f.k.copy()
        k[:2, 2] -= 0.5  # MuJoCo raster pixel centres
        views[name] = View(name, replace(f, k=k), ids)
    if "head" not in views or views["head"].frame.rgb is not head.rgb:
        raise ValueError("头部 RGB-D 快照不同步")
    return views


@dataclass(frozen=True)
class Estimate:
    source: str
    xy: np.ndarray
    error: float
    weight: float
    points: np.ndarray


def fit_vessel(view, body, shaker, now):
    """Fit the known radius to side-wall returns. Reject unobservable short arcs."""
    f = view.frame
    age = now - f.received
    if not 0 <= age < MAX_AGE:
        return None
    mask = view.ids == body
    if mask.sum() < MIN_POINTS:
        return None
    xyz = f.points(mask)
    z = xyz[:, 2] - TABLE_Z
    xyz = xyz[(z > 0.008) & (z < (0.16 if shaker else CUP_H - 0.005))]
    if len(xyz) < MIN_POINTS:
        return None
    if len(xyz) > 1600:
        xyz = xyz[np.linspace(0, len(xyz) - 1, 1600, dtype=int)]
    xy = xyz[:, :2]
    radius = SHAKER_R if shaker else CUP_R
    # Algebraic circle seed, independent of viewing direction and previous pose.
    mean = xy.mean(0)
    delta = xy - mean
    seed = mean + np.linalg.lstsq(2 * delta, (delta**2).sum(1), rcond=None)[0]

    def residual(c):
        return np.linalg.norm(xy - c, axis=1) - radius

    fit = least_squares(residual, seed, loss="soft_l1", f_scale=0.001, max_nfev=30)
    errors = abs(fit.fun)
    error = float(np.median(errors))
    good = errors <= 0.004
    if not fit.success or error > 0.003 or good.sum() < MIN_POINTS or good.mean() < 0.65:
        return None
    normals = (xy[good] - fit.x) / radius
    coverage = np.linalg.eigvalsh(normals.T @ normals / len(normals))[0]
    if coverage < 0.035 or np.ptp(xyz[good, 2]) < 0.008:
        return None
    # Cap the contribution of dense wrist images. A large noisy patch should
    # not overwhelm a smaller, well-constrained arc seen by another camera.
    support = min(1.0, np.sqrt(good.sum() / 300)) * min(1.0, coverage / 0.25) * good.mean()
    weight = support * np.exp(-age / MAX_AGE) / (1 + (error / 0.0015) ** 2)
    return Estimate(view.name, fit.x, error, float(weight), xyz[good])


def consensus(estimates):
    """Require pairwise agreement, never average two conflicting locations."""
    for n in range(len(estimates), 0, -1):
        if n == 1 and len(estimates) > 1:
            return ()
        groups = [
            group
            for group in combinations(estimates, n)
            if all(np.linalg.norm(a.xy - b.xy) <= SHIFT for a, b in combinations(group, 2))
        ]
        if groups:
            return max(groups, key=lambda group: sum(e.weight for e in group))
    return ()


def occluded(views, previous, body):
    # A clear ray to empty space at the last centre contradicts the memory.
    # Require positive evidence of a foreground surface, not just a lost mask.
    center = np.array(previous["center"])
    radius = previous["size"][0] / 2
    blocked = False
    for view in views.values():
        f = view.frame
        for fraction in (-0.24, 0.0, 0.24):
            point = center + [0.0, 0.0, fraction * previous["size"][2]]
            pixel = f.project(point)
            if pixel is None:
                continue
            u, v = map(int, pixel)
            depth = f.depth[v, u]
            if not 0.05 < depth < 3 or view.ids[v, u] == body:
                continue
            expected = (point - f.pose[:3, 3]) @ f.pose[:3, 2]
            if depth > expected + radius:
                return False
            if depth < expected - radius:
                blocked = True
    return blocked


def locate(views, body, label, previous, *, placed, now):
    """One identity, one timestamp and one motion estimate per snapshot."""
    shaker = label == "雪克壶"
    head = views["head"].frame
    if not 0 <= now - head.received < MAX_AGE:
        return None
    estimates = [e for v in views.values() if (e := fit_vessel(v, body, shaker, now)) is not None]
    group = consensus(estimates)
    if not group:
        if (
            estimates
            or not placed
            or not previous
            or not previous.get("settled")
            or now >= previous["observed_at"] + MEMORY_SECONDS
            or not occluded(views, previous, body)
        ):
            return None
        return {
            "label": label,
            "visible": False,
            "remembered": True,
            "source": "memory",
            "sources": (),
            "center": previous["center"],
            "size": previous["size"],
            "shape": "cylinder",
            "observed_at": previous["observed_at"],
            "stamp": previous["stamp"],
            "settled": True,
            "score": 0.0,
            "velocity": None,
        }

    weights = [e.weight for e in group]
    xy = np.average([e.xy for e in group], weights=weights, axis=0)
    diameter = 0.074 if shaker else 0.070
    height = (0.092 + SPOUT_Z if shaker else CUP_H) + 0.002
    center = np.r_[xy, TABLE_Z + height / 2]
    sources = tuple(e.source for e in sorted(group, key=lambda e: e.weight, reverse=True))
    velocity = np.zeros(3)
    settled = False
    if previous and previous.get("observed_at") is not None:
        dt = head.received - previous["observed_at"]
        shift = center - previous["center"]
        if dt > 0:
            velocity = shift / dt
            settled = bool(
                placed
                and previous.get("placed")
                and previous["visible"]
                and dt <= MAX_AGE
                and np.linalg.norm(shift) < SHIFT / 2
            )
    # Only a real head detection can be selected with head image coordinates.
    mask = views["head"].ids == body if "head" in sources else np.zeros_like(head.depth, dtype=bool)
    return {
        "label": label,
        "visible": True,
        "center": tuple(center.tolist()),
        "shape": "cylinder",
        "size": (diameter, diameter, height),
        "mask": mask,
        "velocity": tuple(velocity.tolist()),
        "cloud": np.concatenate([e.points for e in group]),
        "score": max(weights),
        "source": sources[0],
        "sources": sources,
        "fit_mm": {e.source: round(1000 * e.error, 3) for e in group},
        "observed_at": head.received,
        "stamp": head.stamp,
        "placed": placed,
        "settled": settled,
    }


def merge_scene(frame, views, observations, managed, tokens):
    """Keep head table/global geometry and add measured local wrist obstacles."""
    items = frame.items.copy()
    boxes = [replace(box, cylinder=True) for box in frame.world.objects]
    for key, item in observations.items():
        if item and item.get("remembered"):
            items[key] = item
            # Grow the exclusion volume and keep all fresh, unclassified returns.
            size = np.asarray(item["size"]) + 2 * SHIFT
            boxes.append(fixed_box(key, item["center"], size))
    clouds = [frame.world.obstacles.data]
    points, colors = [frame.xyz], [frame.colors]
    for name, view in views.items():
        if name == "head":
            continue
        f = view.frame
        sample = np.zeros_like(f.depth, dtype=bool)
        sample[::4, ::4] = True
        sample &= (f.depth > 0.05) & (f.depth < 0.8)
        xyz = f.points(sample)
        ids = view.ids[sample]
        inside = (
            (xyz[:, 0] > 0.32)
            & (xyz[:, 0] < 1.15)
            & (abs(xyz[:, 1]) < 0.8)
            & (xyz[:, 2] > TABLE_Z + 0.008)
            & (xyz[:, 2] < 1.1)
        )
        keep = inside & ~np.isin(ids, managed)
        points.append(xyz[keep])
        colors.append(f.rgb[sample][keep])
        for key, body in tokens.items():
            item = observations.get(key)
            if item and item["visible"]:
                obj = fixed_box(key, item["center"], item["size"])
                keep &= ~((ids == body) & obj.contains(xyz, 0.006))
        clouds.append(xyz[keep])
    cloud = np.concatenate(clouds)
    if len(cloud):
        _, index = np.unique(np.floor(cloud / 0.005).astype(int), axis=0, return_index=True)
        cloud = cloud[index]
    world = replace(frame.world, objects=tuple(boxes), obstacles=cKDTree(cloud))
    return replace(
        frame, items=items, xyz=np.concatenate(points), colors=np.concatenate(colors), world=world
    )
