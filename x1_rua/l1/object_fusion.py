"""One state per target. Decides where each object is from every available observation.

Obstacles belong to the occupancy map. Unobserved objects are never moved, only held or dropped.
"""

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..station.rim import fit_rim, supports_rim
from .object_geometry import estimate, geometry_from_item, measure, supported_points
from .object_model import ObjectObservation, model_of
from .tracking import (
    FIT_ROUND,
    fit_upright,
    patch_colors,
    refit_wall,
    stationary_pixels,
    visible_patch,
    wall_axis,
    wall_pixels,
)

HOLD_S = 3.0  # an object behind the hand may stay unconfirmed this long
HIDDEN = 0.6  # share of the object's known surface covered by the robot
PARTIAL = 0.3  # above this, a new fit sees too little to change the size
EXPOSED = 0.15  # a thinner sliver beside the hand has mixed edge depth and proves nothing
SURFACE = 0.012  # agreement of predicted depth with the known surface
CONFIRM = 10  # consistent frames before a contradicting size replaces the known one
FAR_MOVE = 0.03
TRACE_S = 0.6  # window for the speed estimate
STILL = 0.012  # m/s, slower than this is measurement noise
BALL_RADIUS = 0.008  # agreement of a new sphere fit with the known ball
HAND_REACH = 0.05  # finger length beyond the pad centre


@dataclass(frozen=True)
class Evidence:
    """What the known surface looks like now. A nearer return is an occluder, not a contradiction."""

    hidden: float  # share covered by the robot or by anything nearer
    count: int  # samples that reach the object's place
    beyond: float  # share of those that pass through where the object was

    @property
    def refuted(self):
        return self.count >= 10 and self.hidden <= 1 - EXPOSED and self.beyond > 0.4

    @property
    def in_place(self):
        return self.count >= 30 and self.hidden <= 1 - EXPOSED and not self.refuted


def evidence(frame, robot_mask, cloud):
    """Compare the known surface with the current depth."""
    cam = (cloud - frame.pose[:3, 3]) @ frame.pose[:3, :3]
    uv = cam @ frame.k.T
    x, y = np.rint(uv[:, :2] / np.maximum(cam[:, 2:], 0.05)).astype(int).T
    h, w = frame.depth.shape
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (cam[:, 2] > 0.05)
    if not ok.any():
        return Evidence(0.0, 0, 0.0)
    x, y, z = x[ok], y[ok], cam[ok, 2]
    depth = frame.depth[y, x]
    covered = robot_mask[y, x] if robot_mask is not None else np.zeros(len(x), bool)
    seen = ~covered & (depth > 0.05)
    delta = depth[seen] - z[seen]
    beyond = int((delta > SURFACE).sum())
    n = beyond + int((abs(delta) <= SURFACE).sum())
    return Evidence(float(1 - n / len(x)), n, beyond / n if n else 0.0)


@dataclass
class Known:
    item: dict  # last accepted geometry
    local_surface: np.ndarray  # measured coordinates relative to the stable first origin
    colors: np.ndarray | None = None
    pixels: tuple | None = None
    confirmed: float = 0.0
    released: str | None = None  # arm that set it down and has not left yet
    height_pending: bool = False  # the release pose still includes the hand's vertical motion
    rival: list = field(default_factory=list)
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    gone: int = 0  # consecutive frames that saw through its place
    evaluated_seq: int = 0  # a rejected segmentation must not become fresh again on the next flow frame

    @property
    def cloud(self):
        return self.local_surface @ self.rotation.T + self.origin

    @property
    def origin(self):
        return self.item["center"] - self.rotation @ self.item.get("center_offset", (0., 0., 0.))

    def move(self, center):
        center = np.asarray(center, float)
        self.item = dict(self.item, center=tuple(center.tolist()))

    def align_height(self, frame, robot_mask, measured, table_z):
        """Use the newly fitted base, retaining the known wall, payload and horizontal track."""
        if not measured.get("visible"):
            return
        xy = self.item["center"][:2]
        if np.linalg.norm(np.subtract(measured["center"][:2], xy)) > FAR_MOVE:
            return
        if not self.item["geometry"].center_known and measured["geometry"].center_known:
            if evidence(frame, robot_mask, self.cloud).in_place and self.integrate(measured, frame.stamp):
                self.height_pending = False
                self.rotation = np.eye(3)
            return
        if not similar(measured, self.item):
            return
        height = self.item["size"][2]
        span = measured["size"][2]
        bottom = measured["center"][2] - span / 2
        # The observed span can miss the foot or include a support below it.
        # Anchor the known height at the observed top when the span disagrees.
        if abs(span - height) > SURFACE:
            top = measured["center"][2] + span / 2
            bottom = max(table_z, top - height)
        proposed = (*xy, bottom + height / 2)
        # Check visibility at the candidate height. The low release pose can itself look occluded.
        seen = evidence(frame, robot_mask, self.cloud + np.subtract(proposed, self.item["center"]))
        if seen.hidden >= PARTIAL or not seen.in_place:
            return
        self.move(proposed)
        self.item["geometry"] = replace(self.item["geometry"], support_z=measured["geometry"].support_z)
        self.height_pending = False
        self.rotation = np.eye(3)

    def reported(self, source):
        if self.height_pending and source == "depth":
            source = "released"
        return dict(self.item, visible=True, source=source, cloud=self.local_surface[:0])

    def integrate(self, measured, stamp, *, replace_geometry=False):
        """Align a second independent surface at the existing origin. Flow never adds evidence."""
        old, new = self.item["geometry"], measured["geometry"]
        if not replace_geometry:
            # A partial outline cannot erase a known endpoint or a previously seen wall.
            if set(new.missing) - set(old.missing):
                return False
            if np.any(np.subtract(old.size, new.size) > SURFACE):
                return False
            # A disconnected patch beyond the current interval may be another object.
            if old.shape == new.shape == "cylinder":
                lower = self.item["center"][2] - old.size[2] / 2
                upper = lower + old.size[2]
                z = measured["cloud"][:, 2]
                ends = np.r_[lower, upper, z[(z < lower) | (z > upper)]]
                heights = np.sort(ends)
                if np.any((np.diff(heights) > SURFACE) & (heights[:-1] != lower)):
                    return False
        offset = (measured["center"] - self.origin) @ self.rotation
        local = (measured["cloud"] - self.origin) @ self.rotation
        # Keep a single sample per mm cell, the precision of published object coordinates.
        pts = np.vstack((self.local_surface, local)) if not replace_geometry else local
        cells = np.rint(pts * 1000).astype(np.int32)
        keys = np.ravel_multi_index((cells - cells.min(0)).T, np.ptp(cells, axis=0) + 1)
        _, ids = np.unique(keys, return_index=True)
        self.local_surface = pts[ids]
        self.colors = self.pixels = None
        self.confirmed = stamp
        geometry = replace(new, revision=old.revision + 1)
        self.item = dict(measured, geometry=geometry, center_offset=tuple(offset.tolist()),
                         cloud=local[:0], payload_size=geometry.size)
        return True



def similar(a, b):
    return abs(a["size"][2] - b["size"][2]) <= 0.25 * b["size"][2] and abs(a["size"][0] - b["size"][0]) <= 0.016


def wall_profile(z, across, height, radius, slope, outer, wall_z, radial):
    """Outer radii from bottom to lip. Only the middle half has a fitted wall."""
    profile = [outer] * 4
    for i in (1, 2):
        lo, hi = (i - 2) * height / 4, (i - 1) * height / 4
        inside = (z >= lo) & (z <= hi)
        if not (np.any(inside & (across < 0)) and np.any(inside & (across > 0))):
            continue
        band = (wall_z >= lo) & (wall_z <= hi)
        points = radial[band]
        if not len(points):
            continue
        observed = abs(across[inside])
        # Include systematic disagreement between LingBot depth and the tangents.
        # The measured outer envelope caps the allowance, including at the lip and foot.
        depth_error = np.median(abs(points - radius - slope * wall_z[band]))
        error = max(abs(observed - radius - slope * z[inside]).max(), depth_error)
        bound = radius + max(slope * lo, slope * hi) + error
        profile[i] = min(outer, max(bound, points.max()))
    return tuple(profile)


def silhouette_rim(frame, rays, cloud, table_z):
    """Locate a flared opening when depth through the mouth includes the background."""
    camera = frame.pose[:3, 3]
    angles = np.unwrap(np.arctan2(rays[:, 1], rays[:, 0]))
    bearing = (angles.min() + angles.max()) / 2
    axis = np.array([np.cos(bearing), np.sin(bearing)])
    # Elevation extrema follow the near foot and far lip even off the optical axis.
    low, high = rays[:, 2].min(), rays[:, 2].max()
    side = abs(rays[:, 2] - (low + high) / 2) < (high - low) / 4
    if not side.any():
        return None
    # A tangent measures radius / axis range. Only the near wall sets metric scale.
    near = np.percentile((cloud[:, :2] - camera[:2]) @ axis, 3)
    distance = near / (1 - np.median(abs(np.sin(angles[side] - bearing))))
    outer = distance * np.sin(np.ptp(angles) / 2)
    top = np.r_[camera[:2] + distance * axis, camera[2] + (distance + outer) * high]
    if top[2] <= table_z or not supports_rim(frame, top, outer, bearing):
        return None
    return top, outer


def open_wall(frame, mask, item, table_z):
    """Check an upright opening against both sides of the silhouette at the measured range."""
    cloud = item["cloud"]
    camera = frame.pose[:3, 3]
    center = np.asarray(item["center"])
    axis, diameter, _ = wall_axis(cloud, center, camera)
    contour = max(cv2.findContours(mask.view(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                  key=cv2.contourArea)[:, 0]
    rays = np.c_[contour, np.ones(len(contour))] @ (frame.pose[:3, :3] @ np.linalg.inv(frame.k)).T
    rays /= np.linalg.norm(rays[:, :2], axis=1)[:, None]
    # The upper silhouette is on the far lip. Its range comes from the near wall, not
    # from depth returns through the opening, which can lie well behind the vessel.
    far = rays[contour[:, 1].argmin()]
    distance = far[:2] @ (axis - camera[:2])
    lip = camera[2] + (distance + diameter / 2) * far[2]
    bottom = max(table_z, center[2] - item["size"][2] / 2)
    if lip <= bottom:
        return None
    seed = {"center": (*axis, (bottom + lip) / 2), "size": (diameter, diameter, lip - bottom)}
    rim = fit_rim(frame, seed)
    from_outline = rim is None
    if from_outline:
        if item["shape"] != "box":
            return None
        rim = silhouette_rim(frame, rays, cloud, table_z)
        if rim is None:
            return None
        bottom = table_z
    top, outer = rim
    if not from_outline and abs(camera[2] + (distance + outer) * far[2] - top[2]) > FIT_ROUND:
        return None

    # Rays tangent to the two walls give their radii even where depth sees through the opening.
    height = top[2] - bottom
    offset = top[:2] - camera[:2]
    z = camera[2] + (rays[:, :2] @ offset) * rays[:, 2]
    across = rays[:, 0] * offset[1] - rays[:, 1] * offset[0]
    # Fit a straight or tapered wall over its middle half, clear of the lip and foot.
    middle = bottom + height / 2
    wall = abs(z - middle) < height / 4
    if not (np.any(wall & (across < 0)) and np.any(wall & (across > 0))):
        return None
    slope, radius = np.polyfit(z[wall] - middle, abs(across[wall]), 1)
    residual = abs(abs(across[wall]) - radius - slope * (z[wall] - middle))
    if np.percentile(residual, 90) > FIT_ROUND or radius > outer + FIT_ROUND:
        return None
    if from_outline:
        foot = radius - slope * height / 2
        base_z = camera[2] + (np.linalg.norm(offset) - foot) * rays[:, 2].min()
        if foot <= 0 or abs(base_z - table_z) > FIT_ROUND:
            return None
    if item["shape"] == "cylinder" and min(slope * height, outer - radius) < FIT_ROUND:
        return None  # keep the original circular wall fit for straight vessels
    radial = np.linalg.norm(cloud[:, :2] - top[:2], axis=1)
    # Tangent and lip measurements bound this fitted wall. Returns beyond the
    # envelope remain in the independent obstacle stream, not in its radius.
    envelope = 2 * max(outer, radius + abs(slope) * height / 2)
    shell = (abs(radial - radius - slope * (cloud[:, 2] - middle)) <= SURFACE) & (radial <= envelope / 2)
    if np.count_nonzero(shell) < 30:
        return None
    width = 2 * radius
    profile = wall_profile(z - middle, across, height, radius, slope, envelope / 2,
                           cloud[shell, 2] - middle, radial[shell])
    return dict(item, shape="cylinder", center=(*top[:2], middle), size=(width, width, height),
                wall_radius=radius, wall_height=height, cloud=cloud[shell], rim_radius=outer,
                payload_size=(envelope, envelope, height), wall_profile=profile, wall_slope=float(slope))


class ObjectFusion:
    def __init__(self):
        self.known = {}
        self.attached = {}
        self.release_versions = {}
        self.traces = {}  # recent observed centres of each target

    def __call__(self, frame, trackers, held, items, projection, *, seq=0, releases=None):
        """Merge into one object per identity, exporting only a compact surface per snapshot."""
        xyz, _, _, boxes, free, table, _, _, robot_mask = projection
        result, support = {}, {}
        bound = {v[0]: arm for arm, v in held.items()}
        for store in (self.known, self.traces, self.attached, self.release_versions):
            for key in store.keys() - trackers.keys():
                del store[key]
        for key, tracker in trackers.items():
            known = self.known.get(key)
            seed = getattr(tracker, "measurement", None)
            if key in bound:
                arm = bound[key]
                box = next(b for b in boxes if b.name == key)
                self.attached[key] = arm, box.center[0].copy()
                self.traces.pop(key, None)
                binding = held[arm]
                geometry = getattr(binding, "geometry", None)
                if geometry is None and known is None:
                    continue
                if known is None:
                    initial = {"label": tracker.label, "geometry": geometry, "shape": geometry.shape,
                                   "center": tuple(box.center[0]), "size": geometry.size, "payload_size": geometry.size}
                    known = self.known[key] = Known(initial, np.empty((0, 3)))
                if (seed is not None and "local_center" in seed and
                        seed["mask_source_seq"] > known.item.get("measurement_seq", 0)):
                    self.refine_held(known, seed, frame.stamp)
                current = known.item["geometry"]
                shift = np.subtract(known.item.get("center_offset", (0.,)*3),
                                    getattr(binding, "center_offset", (0.,)*3))
                center = box.center[0].copy()
                if geometry and current.revision > geometry.revision:
                    center += box.axes[0] @ shift
                known.move(center)
                item = known.reported("attached")
                item.update(visible=False, attached=arm, axis=tuple(box.axes[0, :, 2]))
                self.publish(result, key, tracker, item, known, frame, seq, box.axes[0])
                continue

            release = (releases or {}).get(key)
            last = self.attached.pop(key, None)
            if release is not None and release.version > self.release_versions.get(key, 0):
                self.release_versions[key] = release.version
                last = (release.arm, release.pose[:3, 3]) if release.pose is not None else None
                if last is None:
                    self.known.pop(key, None)
                    known = seed = None
            if last is not None and known is not None:
                arm, center = last
                known.move(center)
                if release is not None:
                    known.rotation = release.pose[:3, :3]
                known.pixels, known.released = None, arm
                known.height_pending = True

            item = dict(items[key])
            if item.get("visible") and "cloud" not in item:
                # A static propagated patch only needs a range consistency check below.
                repeat = (known is not None and "wall_radius" in known.item and not known.height_pending
                          and tracker.mask_source_seq == known.evaluated_seq)
                if repeat:
                    item.update(visible=False, propagated=True)
                else:
                    patch = measure(frame, tracker.mask, tracker.score)
                    item.update(patch or {"visible": False})
            source_seq = getattr(tracker, "mask_source_seq", seq)
            item.update(mask_source_seq=source_seq, mask_source="sam3" if source_seq == seq else "flow")
            if seed is not None and "local_center" not in seed and (
                    known is None or seed["mask_source_seq"] > known.item.get("measurement_seq", 0)):
                if known is None:
                    known = self.known[key] = self.learn(frame, tracker, seed)
                else:
                    # A moved body is localized against the latest frame below. Never merge
                    # measurements in two distinct world poses into a single local surface.
                    aligned = np.linalg.norm(np.subtract(seed["center"][:2], known.item["center"][:2])) <= FAR_MOVE
                    if known.height_pending and table is not None and not self.hand_near(known, boxes):
                        known.align_height(frame, robot_mask, seed, table.center[0, 2] + table.half[2])
                        accepted = not known.height_pending
                    else:
                        accepted = bool(aligned and not known.height_pending and
                                        known.integrate(seed, seed["target_stamp"]))
                    known.item["measurement_accepted"] = accepted
                known.evaluated_seq = seed["mask_source_seq"]
                known.item["measurement_seq"] = seed["mask_source_seq"]
            if item.get("target_pending") and known is not None:
                item, pixels = dict(item, visible=False), None
            elif known is None:
                pixels = None
                if item.get("visible"):
                    item = self.measured(frame, tracker, item, table, robot_mask)
                    known = self.known[key] = self.learn(frame, tracker, item)
            elif known.item["shape"] == "sphere":
                item, pixels = self.update_ball(frame, tracker, item, known, boxes, robot_mask), None
            else:
                item, pixels = self.update(frame, tracker, item, known, xyz[free], boxes, table, robot_mask)
            if known is None:
                result[key] = item
                continue
            if not item.get("visible"):
                item = known.item | item | {"source": "memory", "remembered": True}
                for name in ("target_pending", "target_error", "segment_pending", "reason"):
                    if name in items[key]:
                        item[name] = items[key][name]
            else:
                item = dict(item, velocity=self.speed(key, frame, dict(item, center=known.origin)))
            if pixels is not None:
                support[key] = pixels
            self.publish(result, key, tracker, item, known, frame, seq, known.rotation)
        return result, support

    @staticmethod
    def publish(result, key, tracker, item, known, frame, seq, rotation):
        item = dict(item, confirmed_stamp=known.confirmed, target_scene=seq)
        item.pop("cloud", None)
        if item.get("source") != "attached":
            original = getattr(tracker, "mask_source_seq", seq)
            item.update(mask_source_seq=original, mask_source="sam3" if original == seq else "flow")
        geometry = item["geometry"]
        item["payload_size"] = geometry.size
        item["shape"] = geometry.shape
        # Downsample for point association only, never for visual model input.
        surface = known.local_surface
        sample = surface[::max(1, len(surface) // 1024)].astype(np.float32)
        model = model_of(key, tracker, item, seq, frame.stamp, rotation, sample)
        result[key] = dict(item, model=model, top=model.point("top"), bottom=model.point("bottom"))

    @staticmethod
    def refine_held(known, seed, stamp):
        local = seed["local_center"]
        measurement = dict(seed, center=tuple(known.item["center"] + np.asarray(local)),
                           cloud=seed["cloud"] + known.item["center"])
        accepted = known.integrate(measurement, stamp)
        known.item["measurement_accepted"] = accepted
        known.item["measurement_seq"] = seed["mask_source_seq"]

    @classmethod
    def measured(cls, frame, tracker, item, table, robot_mask):
        fitted = cls.fitted(frame, tracker, item, table)
        if frame.depth_source == "lingbot" and tracker.mask is not None:
            geometry = estimate(fitted, frame, tracker.mask, robot_mask, table)
        else:
            geometry = geometry_from_item(fitted)
        return dict(fitted, geometry=geometry, payload_size=geometry.size, cloud=supported_points(fitted))

    @classmethod
    def sample(cls, scene, label, mask, score):
        """Capture independent geometry on the exact exposure submitted to SAM, before any flow."""
        return cls.sample_exposure(scene.exposure or scene.raw, scene.seq, label, mask, score, scene.world.table,
                                   scene.robot_mask)

    @classmethod
    def sample_exposure(cls, frame, seq, label, mask, score, table, robot_mask):
        if frame.depth_source != "lingbot":
            return None
        visible = mask & ~robot_mask if robot_mask is not None else mask
        patch = measure(frame, visible, score)
        if patch is None:
            return None
        obs = ObjectObservation(seq, frame.stamp, "sam3", seq, mask, patch["cloud"], robot_mask)
        patch.update(label=label, mask_source_seq=obs.frame_seq, target_stamp=obs.stamp,
                     mask_source=obs.mask_source, depth_source="lingbot")
        return cls.measured(frame, obs, patch, table, obs.occluded_region)

    def speed(self, key, frame, item):
        """Fit a line through the recent observed centres. Two frames alone amplify their noise."""
        trace = self.traces.setdefault(key, [])
        if item.get("source") in ("occluded", "released"):
            trace.clear()  # the place is assumed, not observed
            return (0.0, 0.0, 0.0)
        trace.append((frame.stamp, np.asarray(item["center"], float)))
        trace[:] = [(t, c) for t, c in trace if 0 <= frame.stamp - t <= TRACE_S]
        times = np.array([t for t, _ in trace])
        if len(trace) < 3 or np.ptp(times) < 0.15:
            return (0.0, 0.0, 0.0)
        velocity = np.polyfit(times - times[-1], np.array([c for _, c in trace]), 1)[0]
        return tuple(velocity.tolist()) if np.linalg.norm(velocity) > STILL else (0.0, 0.0, 0.0)

    def update_ball(self, frame, tracker, item, known, boxes, robot_mask):
        """A ball has no wall or rim to re-identify. Accept fits of the known size, else wait for the hand to leave."""
        if known.released:
            if self.hand_near(known, boxes):
                return self.stamped(known.reported("released"), frame)
            known.released = None
            known.height_pending = False
        covered = robot_mask is not None and tracker.mask is not None and tracker.mask.any() and (
            robot_mask[tracker.mask].mean() > 0.3
        )
        if item.get("visible") and item.get("shape") == "sphere" and not covered and (
            abs(item["size"][0] - known.item["size"][0]) <= 2 * BALL_RADIUS
        ):
            known.move(item["center"])
            known.confirmed = frame.stamp
            return known.reported("depth")
        seen = evidence(frame, robot_mask, known.cloud)
        if seen.in_place:
            known.confirmed = frame.stamp
            return self.stamped(known.reported("depth"), frame)
        if seen.hidden >= HIDDEN and not seen.refuted and frame.stamp - known.confirmed <= HOLD_S:
            return self.stamped(known.reported("occluded"), frame)
        lost = {k: item[k] for k in ("label", "segment_pending", "depth_source") if k in item}
        return dict(lost, visible=False, reason=item.get("reason") or "目标未能确认")

    @staticmethod
    def fitted(frame, tracker, item, table):
        if item.get("visible") and table and item.get("shape") in ("box", "cylinder") and "cloud" in item:
            table_z = table.center[0, 2] + table.half[2]
            if frame.depth_source == "lingbot" and tracker.mask is not None:
                measured = open_wall(frame, tracker.mask, item, table_z)
                if measured is not None:
                    return measured
            if item["shape"] == "cylinder":
                return fit_upright(item, table_z)
        return item

    @staticmethod
    def learn(frame, tracker, item):
        same_frame = item.get("target_stamp", frame.stamp) == frame.stamp
        return Known(dict(item, cloud=item["cloud"][:0]), item["cloud"] - item["center"],
                     patch_colors(frame, item) if same_frame else None,
                     wall_pixels(frame, tracker.mask) if same_frame else None, item.get("target_stamp", frame.stamp),
                     evaluated_seq=item.get("mask_source_seq", 0))

    def update(self, frame, tracker, item, known, points, boxes, table, robot_mask):
        if known.released:
            if self.hand_near(known, boxes):
                return self.stamped(known.reported("released"), frame), None
            known.released = None
        if (known.height_pending and table is not None and frame.depth_source == "lingbot" and item.get("visible")
                and (known.item["geometry"].center_known or item["mask_source"] == "sam3")):
            known.align_height(frame, robot_mask, self.measured(frame, tracker, item, table, robot_mask),
                               table.center[0, 2] + table.half[2])
        seen = evidence(frame, robot_mask, known.cloud)
        if (item.get("visible") and item["mask_source"] == "sam3" and
                item["mask_source_seq"] > known.evaluated_seq and not known.height_pending):
            known.evaluated_seq = item["mask_source_seq"]
            fresh = self.measured(frame, tracker, item, table, robot_mask)
            if seen.in_place and np.linalg.norm(np.subtract(fresh["center"][:2], known.item["center"][:2])) <= FAR_MOVE:
                known.integrate(fresh, frame.stamp)
        prior = dict(known.item, cloud=known.cloud)
        known.gone = known.gone + 1 if seen.refuted else 0
        if "wall_radius" in prior and visible_patch(frame, prior, known.colors):
            known.confirmed, known.rival, known.gone = frame.stamp, [], 0
            return self.stamped(known.reported("depth"), frame), stationary_pixels(frame, known.pixels)
        if "wall_radius" in prior and not seen.refuted and (moved := refit_wall(prior, points)) is not None:
            # A short visible arc pulls the circle fit sideways. Trust it by how much is uncovered.
            gain = 1.0 if seen.hidden < PARTIAL else (1 - seen.hidden) ** 2
            center = np.asarray(known.item["center"])
            known.move(center + gain * (np.asarray(moved["center"]) - center))
            known.confirmed, known.rival, known.gone = frame.stamp, [], 0
            return self.stamped(known.reported("depth"), frame), None
        if seen.in_place:
            known.confirmed, known.rival, known.gone = frame.stamp, [], 0
            return self.stamped(known.reported("depth"), frame), None
        if seen.refuted and item.get("propagated"):
            patch = measure(frame, tracker.mask, tracker.score)
            if patch is not None:
                item.update(patch)
        if seen.hidden < PARTIAL and (accepted := self.relocated(frame, tracker, item, known, seen, table, robot_mask)):
            return accepted, None
        if (seen.hidden >= HIDDEN or known.gone == 1) and known.gone < 2 and frame.stamp - known.confirmed <= HOLD_S:
            return self.stamped(known.reported("occluded"), frame), None
        reason = item.get("reason") or ("目标已离开原位" if seen.refuted else "目标未能确认")
        lost = {k: item[k] for k in ("label", "segment_pending", "depth_source") if k in item}
        return dict(lost, visible=False, reason=reason), None

    def relocated(self, frame, tracker, item, known, seen, table, robot_mask):
        """Accept a new place only for a body of the known size, or one seen repeatedly."""
        if not item.get("visible"):
            known.rival = []
            return None
        if (robot_mask is not None and tracker.mask is not None and tracker.mask.any()
                and robot_mask[tracker.mask].mean() > PARTIAL):
            known.rival = []
            return None  # the segmentation has slipped onto the hand
        item = self.measured(frame, tracker, item, table, robot_mask)
        shift = np.linalg.norm(np.subtract(item["center"][:2], known.item["center"][:2]))
        if not similar(item, known.item) or (shift > FAR_MOVE and not seen.refuted):
            if known.rival and np.linalg.norm(np.subtract(known.rival[-1], item["center"])) > 0.01:
                known.rival = []
            if item["mask_source"] == "flow":
                return None
            known.rival.append(item["center"])
            if len(known.rival) < CONFIRM:
                return None
        if item["mask_source"] == "flow" or similar(item, known.item):
            known.move(item["center"])
            known.confirmed = frame.stamp
        else:
            known.integrate(item, frame.stamp, replace_geometry=True)
        known.gone = 0
        return known.reported("depth")

    @staticmethod
    def hand_near(known, boxes):
        pads = [b.center[0] for b in boxes if b.name in (f"{known.released}.left.pad", f"{known.released}.right.pad")]
        if not pads:
            return False
        tcp, center, size = np.mean(pads, axis=0), known.item["center"], known.item["size"]
        return (np.linalg.norm(tcp[:2] - center[:2]) <= size[0] / 2 + HAND_REACH
                and tcp[2] <= center[2] + size[2] / 2 + HAND_REACH)

    @staticmethod
    def stamped(item, frame):
        return dict(item, target_stamp=frame.stamp)
