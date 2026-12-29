"""One exposure's metric evidence and a body-local representation in metres."""

from dataclasses import dataclass, replace
from itertools import pairwise

import cv2
import numpy as np

from .occupancy import VOXEL
from .self_filter import REGISTRATION_M

IDENTITY = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))


@dataclass(frozen=True)
class Section:
    """A height interval, its observed wall and its outer bound."""

    z_min: float
    z_max: float
    radius: float
    outer_radius: float
    center_xy: tuple = (0., 0.)
    observed: bool = False

    def cylinder(self):
        diameter = 2 * self.outer_radius
        center = (*self.center_xy, (self.z_min + self.z_max) / 2)
        return Primitive("cylinder", center, (diameter, diameter, self.z_max - self.z_min))


@dataclass(frozen=True)
class Primitive:
    shape: str
    center: tuple
    size: tuple
    rotation: tuple = IDENTITY

    def excess(self, points):
        """Largest signed overrun of a face, cylindrical wall or spherical surface."""
        local = (points - self.center) @ self.rotation
        half = np.asarray(self.size) / 2
        if self.shape == "cylinder":
            return np.maximum(np.linalg.norm(local[:, :2], axis=1) - half[0], abs(local[:, 2]) - half[2])
        if self.shape == "sphere":
            return np.linalg.norm(local, axis=1) - half[0]
        return (abs(local) - half).max(1)

    def contains(self, points, inset):
        return self.excess(points) <= -inset

    def lowest(self, up):
        """Support in the downward direction, including the part's own orientation."""
        axis = up @ self.rotation
        if self.shape == "sphere":
            extent = self.size[0] / 2
        elif self.shape == "cylinder":
            extent = (max(self.size[:2]) * np.linalg.norm(axis[:2]) + self.size[2] * abs(axis[2])) / 2
        else:
            extent = abs(axis) @ self.size / 2
        return float(up @ self.center - extent)


@dataclass(frozen=True)
class ObjectGeometry:
    """All local coordinates have the same origin, the centre of the current envelope."""

    shape: str
    size: tuple
    parts: tuple[Primitive, ...]
    sections: tuple[Section, ...] = ()
    grasp_bands: tuple = ()
    missing: tuple = ()
    support_z: float | None = None
    error_m: float = 0.
    revision: int = 1

    @property
    def center_known(self):
        return not {"bottom", "width", "top"}.intersection(self.missing)

    def lowest_z(self, center, rotation):
        if not self.center_known:
            return None
        up = np.asarray(rotation)[2]
        return float(center[2]) + min(part.lowest(up) for part in self.parts)


def geometry_from_item(item):
    """Convert prior observations without inventing a surface outside their envelope."""
    shape = item["shape"]
    size = tuple(item.get("payload_size", item["size"]))
    if shape != "cylinder":
        kind = "box" if shape == "surface" else shape
        return ObjectGeometry(shape, size, (Primitive(kind, (0., 0., 0.), size),))
    radius = item.get("wall_radius", item["size"][0] / 2)
    profile = item.get("wall_profile") or (max(size[:2]) / 2,)
    half = size[2] / 2
    levels = np.linspace(-half, half, len(profile) + 1).tolist()
    sections = tuple(Section(a, b, min(radius, outer), outer)
                     for a, b, outer in zip(levels, levels[1:], profile))
    bands = ((-half, item.get("wall_height", size[2]) - half, 2 * radius),)
    return ObjectGeometry(shape, size, tuple(s.cylinder() for s in sections), sections, bands)


def held_geometry(world, arm):
    """Older captures only stored the binding tuple, without the measured geometry."""
    binding = world.held[arm]
    if getattr(binding, "geometry", None) is not None:
        return binding.geometry
    key, _, size = binding
    if key in world.models:
        return world.models[key].geometry
    return geometry_from_item({"shape": world.held_shapes.get(arm, "cylinder"), "size": size})


def measure(frame, mask, score):
    """A single visible patch. Neither labels nor votes from older frames affect the fit."""
    from .tracking import FIT_BALL, FIT_ROUND, arc_error, fit_ball, wall_axis

    xyz = frame.points(mask)
    if len(xyz) < 30:
        return None
    xyz = xyz[np.linalg.norm(xyz - np.median(xyz, 0), axis=1) < .30]
    if len(xyz) < 30:
        return None
    lo, hi = np.percentile(xyz, [3, 97], axis=0)
    center, size = (lo + hi) / 2, hi - lo
    axis, diameter, normal = wall_axis(xyz, center, frame.pose[:3, 3])
    width = float(np.ptp(np.percentile(xyz[:, :2] @ normal, [.5, 99.5])))
    ball = fit_ball(xyz, width)
    error = arc_error(xyz, axis, diameter) if .024 <= diameter <= .18 else np.inf
    if ball is not None and ball[2] < min(FIT_BALL, error):
        shape = "sphere"
        center, size = ball[0], np.full(3, 2 * ball[1])
    else:
        # A small planar patch can also fit a circular arc. Compare both residuals.
        xy = xyz[:, :2] - np.median(xyz[:, :2], axis=0)
        plane = np.linalg.eigh(xy.T @ xy)[1][:, 0]
        flat = np.median(abs(xy @ plane))
        shape = "cylinder" if error < min(FIT_ROUND, flat) else "box"
        if shape == "cylinder":
            center[:2], size[:2] = axis, diameter
    if sorted(size)[1] < .004:
        return None
    return {"visible": True, "center": tuple(center.tolist()), "size": tuple(size.tolist()), "shape": shape,
            "velocity": (0., 0., 0.), "score": float(score), "cloud": xyz}


def _outline(frame, mask):
    """Central half of the silhouette on each side, in projected vertical and lateral axes."""
    contours, _ = cv2.findContours(mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    xy = np.vstack(contours)[:, 0]
    gravity = frame.k @ -frame.pose[2, :3]
    down = gravity[:2] - xy.mean(0) * gravity[2]
    if np.linalg.norm(down) == 0:
        return  # the two ends project to one point
    down /= np.linalg.norm(down)
    right = np.array([down[1], -down[0]])
    for name, axis, tangent in (("top", -down, right), ("bottom", down, right),
                                ("width", -right, down), ("width", right, down)):
        along = xy @ axis
        across = np.rint(xy @ tangent).astype(int)
        span = np.ptp(across)
        central = abs(across - (across.max() + across.min()) / 2) <= span / 4
        # Use the outermost crossing on each scanline, including oblique endings.
        ordered = np.argsort(-along[central])
        _, at = np.unique(across[central][ordered], return_index=True)
        yield name, xy[central][ordered[at]], axis


def boundary_missing(frame, mask, robot_mask):
    """A mask cut by the image, a foreground body or a continuously visible surface is open."""
    if frame.depth_source != "lingbot" or frame.depth is None:
        return ("top", "bottom", "width")
    mask = np.asarray(mask, bool)
    h, w = mask.shape
    rays = frame.pose[:3, :3] @ np.linalg.inv(frame.k)
    missing = []
    sides = list(_outline(frame, mask))
    if not sides:
        return ("top", "bottom")
    for name, xy, axis in sides:
        if name in missing:
            continue
        d = frame.depth[xy[:, 1], xy[:, 0]]
        good = d > .05
        if not good.any():
            missing.append(name)
            continue
        # Compare patches beyond the calibrated registration uncertainty on each side.
        stride = REGISTRATION_M * frame.k[0, 0] / np.median(d[good])
        delta = np.rint(stride * axis).astype(int)
        # An outer patch centred two registration errors from the contour has one
        # error of clearance on both sides. Test its slope along the projected axis.
        inner, outer = xy - delta, xy + 3 * delta
        edge = ((xy == 0) | (xy == [w - 1, h - 1])).any(1)
        inside = ((outer >= 0) & (outer < [w, h]) & (inner >= 0) & (inner < [w, h])).all(1)
        if edge.any() or not inside.any():
            missing.append(name)
            continue
        ix, iy = inner[inside].T
        ox, oy = (xy[inside] + delta).T
        if robot_mask is not None:
            offsets = np.rint(np.linspace(-delta, delta, 2 * max(abs(delta)) + 1)).astype(int)
            strip = xy[inside, None, :] + offsets
            hidden = robot_mask[strip[:, :, 1], strip[:, :, 0]].any(1)
            if hidden.mean() > .15:  # same minimum visible patch as the fusion evidence test
                missing.append(name)
                continue
        if name == "width":
            ox, oy = (xy[inside] + 2 * delta).T
        near, far = frame.depth[iy, ix], frame.depth[oy, ox]
        good = (near > .05) & (far > .05) & mask[iy, ix] & ~mask[oy, ox]
        if not good.any():
            missing.append(name)
            continue
        if name == "width":
            continues = far <= near + REGISTRATION_M
        else:
            # A real foot can have continuous depth onto a horizontal support. Look for
            # a continuing vertical wall in 3-D, not just similar depths above and below.
            ex, ey = outer[inside].T
            beyond = frame.depth[ey, ex]
            sign = 1 if name == "top" else -1
            z = rays[2]
            advance = (ex * z[0] + ey * z[1] + z[2]) * beyond - (ox * z[0] + oy * z[1] + z[2]) * far
            continues = (abs(far - near) <= 3 * REGISTRATION_M) & (beyond > .05) & (sign * advance > REGISTRATION_M)
        foreground = far < near - 3 * REGISTRATION_M
        if (continues | foreground)[good].mean() > .5:
            missing.append(name)
    return tuple(missing)


def supported_points(item):
    """A circular candidate without a fitted wall may contain background through its mask."""
    points = item["cloud"]
    if item["shape"] != "cylinder" or "wall_radius" in item:
        return points
    radius = item["size"][0] / 2
    distances = np.linalg.norm(points[:, :2] - item["center"][:2], axis=1)
    # Beyond three median errors there is little support for this surface.
    # Never assign more than the calibrated registration tolerance to the body.
    margin = min(3 * np.median(abs(distances - radius)), REGISTRATION_M)
    return points[distances <= radius + margin]


def _sections(geometry, local, item):
    """Measure the local wall independently of the collision extent of a flared rim."""
    radial = np.linalg.norm(local[:, :2], axis=1)
    base = geometry.sections
    half = geometry.size[2] / 2
    shoulder = geometry.grasp_bands[0][1]
    if len(base) == 1:
        # Sample at the world model's spatial resolution. Keep the boundary of
        # the fitted straight wall even when it falls within a voxel.
        levels = np.linspace(-half, half, max(1, int(geometry.size[2] / VOXEL)) + 1)
        if half - shoulder > REGISTRATION_M and len(levels) > 2:
            levels[1 + np.argmin(abs(levels[1:-1] - shoulder))] = shoulder
        base = tuple(replace(base[0], z_min=a, z_max=b) for a, b in pairwise(levels))
    result = []
    errors = []
    for band in base:
        here = (local[:, 2] >= band.z_min) & (local[:, 2] <= band.z_max)
        samples = radial[here]
        outer = max(band.outer_radius, float(samples.max(initial=0.)))
        if len(samples) < 30:
            # A sparse return still contributes to the envelope. It cannot define a grip.
            result.append(replace(band, outer_radius=outer))
            continue
        if "wall_slope" in item:
            radius = item["wall_radius"] + item["wall_slope"] * (band.z_min + band.z_max) / 2
        else:
            radius = float(np.median(samples))
        residuals = abs(samples - radius)
        errors.append(residuals)
        if band.z_min >= shoulder and not item.get("wall_profile"):
            # Only a supported shoulder can narrow the swept envelope. Keep every
            # observed protrusion plus the median range error of the layer.
            outer = min(outer, float(samples.max() + np.median(residuals)))
        measured = replace(band, radius=min(radius, outer), outer_radius=outer, observed=True)
        # Merge indistinguishable layers, retaining the largest outside radius.
        if (result and result[-1].observed and not item.get("wall_profile")
                and abs(result[-1].radius - measured.radius) <= REGISTRATION_M):
            prior = result.pop()
            measured = replace(measured, z_min=prior.z_min, radius=max(prior.radius, measured.radius),
                               outer_radius=max(prior.outer_radius, outer))
        result.append(measured)
    error = float(np.median(np.concatenate(errors))) if errors else REGISTRATION_M
    diameter = 2 * max(s.outer_radius for s in result)
    size = (diameter, diameter, geometry.size[2])
    bands = _grasp_bands(result)
    return replace(geometry, size=size, sections=tuple(result), parts=tuple(s.cylinder() for s in result),
                   grasp_bands=bands), error


def _grasp_bands(sections):
    """Return the widest continuous intervals whose wall fits a pair of parallel pads."""
    bands = []
    for i, first in enumerate(sections):
        if not first.observed:
            continue
        low = high = first.radius
        end = first.z_max
        for band in sections[i + 1:]:
            lower, upper = min(low, band.radius), max(high, band.radius)
            if not band.observed or upper - lower > REGISTRATION_M:
                break
            low, high, end = lower, upper, band.z_max
        if not bands or end > bands[-1][1]:
            bands.append((first.z_min, end, low + high))
    return tuple(bands)


def _boxes(geometry, local):
    """A minimum-area upright rectangle, or adjacent boxes enclosing a nonplanar surface."""
    rect = cv2.minAreaRect(local[:, :2].astype(np.float32))
    angle = np.deg2rad(rect[2])
    c, s = float(np.cos(angle)), float(np.sin(angle))
    rotation = ((c, -s, 0.), (s, c, 0.), (0., 0., 1.))
    points = local @ rotation
    lo, hi = points.min(0), points.max(0)
    residual = np.minimum(points - lo, hi - points).min(1)
    error = float(np.median(residual))
    thin = min(hi - lo) < REGISTRATION_M
    planar = np.percentile(residual, 90) <= REGISTRATION_M
    shape = "box" if geometry.shape == "box" and planar and not thin else "surface"
    # Divide irregular surfaces along their longest axis. Preserve all observed points
    # including protrusions, with no invented middle surface across unobserved slices.
    groups = [points]
    if shape == "surface" and not planar:
        direction = (hi - lo).argmax()
        index = ((points[:, direction] - lo[direction]) / VOXEL).astype(int)
        groups = [points[index == n] for n in np.unique(index)]
    parts = []
    extent = np.asarray(geometry.size) / 2
    for patch in groups:
        a, b = patch.min(0), patch.max(0)
        center = rotation @ ((a + b) / 2)
        size = np.maximum(b - a, REGISTRATION_M)
        parts.append(Primitive("box", tuple(center), tuple(size), rotation))
        extent = np.maximum(extent, abs(center) + np.abs(rotation) @ size / 2)
    return replace(geometry, shape=shape, size=tuple(2 * extent), parts=tuple(parts)), error, thin


def support_below(frame, table, xy, half, foot_z, *, exclude=None):
    """A higher support needs a measured horizontal patch spanning the footprint.

    Use the table fit's sampling stride, bin width and minimum sample count.
    Only the annulus outside the body can provide independent support evidence.
    """
    table_z = float(table.center[0, 2] + table.half[2])
    if frame is None or frame.depth_source != "lingbot" or foot_z <= table_z + REGISTRATION_M:
        return table_z
    valid = np.zeros_like(frame.depth, dtype=bool)
    valid[::3, ::3] = frame.depth[::3, ::3] > .05
    if exclude is not None:
        valid &= ~exclude
    points = frame.points(valid)
    distance = np.abs(points[:, :2] - xy)
    ring = ((distance > half).any(1) & (distance < 2 * half).all(1)
            & (points[:, 2] > table_z + REGISTRATION_M) & (points[:, 2] <= foot_z + REGISTRATION_M))
    patch = points[ring]
    bins, counts = np.unique(np.rint(patch[:, 2] / .008), return_counts=True)
    for level in bins[counts >= 80][::-1]:
        plane = patch[abs(patch[:, 2] - level * .008) <= REGISTRATION_M]
        # Require the support to extend past both edges on each side. A
        # neighbouring object, or a small visible corner, cannot support the body.
        offsets = plane[:, :2] - xy
        if (len(plane) >= 80 and (np.percentile(offsets, 5, axis=0) < -half).all()
                and (np.percentile(offsets, 95, axis=0) > half).all()):
            return float(np.median(plane[:, 2]))
    return table_z


def estimate(item, frame, mask, robot_mask, table):
    """Resolve geometry from a fitted patch and the uncropped LingBot exposure."""
    geometry = geometry_from_item(item)
    missing = boundary_missing(frame, mask, robot_mask)
    local = supported_points(item) - item["center"]
    if geometry.shape == "cylinder":
        geometry, error = _sections(geometry, local, item)
        if "width" in missing or not geometry.grasp_bands:
            missing += ("grasp",)
            geometry = replace(geometry, grasp_bands=())
    elif geometry.shape == "sphere":
        error = float(np.median(abs(np.linalg.norm(local, axis=1) - geometry.size[0] / 2)))
    else:
        geometry, error, thin = _boxes(geometry, local)
        if thin and "width" not in missing:
            missing += ("width",)
        if geometry.shape == "surface":
            missing += ("grasp",)
    support = None
    if table is not None and "bottom" not in missing:
        foot = item["center"][2] - geometry.size[2] / 2
        excluded = mask if robot_mask is None else mask | robot_mask
        z = support_below(frame, table, item["center"][:2], np.array(geometry.size[:2]) / 2, foot, exclude=excluded)
        footprint = abs(np.subtract(item["center"][:2], table.center[0, :2])) <= table.half[:2]
        if footprint.all() and abs(foot - z) <= REGISTRATION_M:
            support = z
    return replace(geometry, missing=missing, support_z=support, error_m=min(error, REGISTRATION_M))
