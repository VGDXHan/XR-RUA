"""Fast-RUA perception over the X1's RGB-D head and wrist RGB streams."""

from time import monotonic_ns

import numpy as np
from rua_harness.robot import results as R
from rua_harness.vision import overlay

from ..config import CAMS
from ..words import english, sam_prompt
from .depth import predicted, valid
from .perception_log import log_find


def camera_name(cam):
    cam = {"left": "left_wrist", "right": "right_wrist"}.get(cam, cam)
    if cam not in CAMS:
        raise ValueError(f"Choose a camera in {CAMS}")
    return cam


def xyz_tuple(value):
    return tuple(float(x) for x in value)


class Vision:
    def __init__(self, cameras, segment, show):
        self.cameras, self.segment, self.show = cameras, segment, show
        self.pictures = []
        self.supplements = []
        self.measured = {}
        self.scenes = {}
        self.seq = 0
        self.mask_id = 0
        self.on_find = None
        self.completion = None
        self.initial_tracks = {}
        self.query = lambda name: sam_prompt(name, english(name))

    def _depth(self, frame, mask=None):
        if frame.depth_source == "lingbot" or frame.depth is None:
            return frame
        if self.completion is None and frame.depth_source == "fixture":
            return frame
        if not hasattr(frame, "completed_depth"):
            frame.completed_depth = predicted(frame, self.completion)
        return frame.completed_depth

    def image(self, cam="head"):
        return self.cameras.frame(camera_name(cam), False).rgb

    def depth(self, cam="head"):
        f = self.cameras.frame(camera_name(cam))
        if f.depth is None:
            raise ValueError(f"{cam} has no depth stream")
        return self._depth(f).depth

    def camera(self, cam="head"):
        cam = camera_name(cam)
        f = self.cameras.frame(cam)
        k = f.k
        if k is None or f.pose is None:
            raise ValueError(f"{cam} has no calibrated camera pose")
        h, w = f.rgb.shape[:2]
        return R.CameraInfo(
            cam,
            w,
            h,
            float(k[0, 0]),
            xyz_tuple(k[:2, 2]),
            xyz_tuple(f.pose[:3, 3]),
            (f.pose[:3, :3] @ np.diag([1, -1, -1])).tolist(),
            float(k[1, 1]),
            k.tolist(),
        )

    def to_pixel(self, xyz, cam="head"):
        return self.cameras.frame(camera_name(cam)).project(getattr(xyz, "xyz", xyz))

    def to_world(self, cam, xy, *, z=None, pair=None):
        cam = camera_name(cam)
        f = self.cameras.frame(cam)
        ray = f.ray(xy)
        origin = f.pose[:3, 3]
        gap = None
        if pair is not None:
            other = self.cameras.frame(camera_name(pair[0]))
            b = other.ray(pair[1])
            dist = other.pose[:3, 3] - origin
            m = np.column_stack((ray, -b))
            ab, _, rank, _ = np.linalg.lstsq(m, dist, rcond=None)
            if rank < 2 or min(ab) <= 0:
                raise ValueError("No forward intersection")
            gap = float(np.linalg.norm(m @ ab - dist) * 1000)
            d, source = ab[0], "triangulation"
        elif z is not None:
            if abs(ray[2]) < 1e-8:
                raise ValueError("Ray parallel to requested plane")
            d, source = (z - origin[2]) / ray[2], "plane"
        else:
            x, y = np.rint(xy).astype(int)
            if f.depth is None or not (0 <= x < f.depth.shape[1] and 0 <= y < f.depth.shape[0]):
                raise ValueError("Use a valid head pixel or supply z/pair")
            roi = np.s_[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3]
            patch = self._depth(f).depth[roi]
            if not valid(patch).any():
                return R.Spot(None, cam, tuple(xy), "depth", warning="No depth here")
            d, source = np.median(patch[valid(patch)]), "depth"
        if d <= 0:
            raise ValueError("Point behind camera")
        return R.Spot(
            xyz_tuple(origin + ray * d),
            cam,
            tuple(xy),
            source,
            gap_mm=gap,
            angle_deg=None
            if gap is None
            else float(
                np.degrees(np.arccos(np.clip(ray @ b / (np.linalg.norm(ray) * np.linalg.norm(b)), -1, 1)))
            ),
        )

    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        cam = camera_name(cam)
        f = self.cameras.frame(cam)
        if at is not None:
            points = [at]
        if not text and points is None and box is None:
            raise ValueError("Provide a description, point or box")
        query = self.query(text) if text else text
        start = monotonic_ns()
        found = self.segment(f.rgb, query, points, labels, box)
        segment_ms = (monotonic_ns() - start) / 1e6
        self.seq += 1
        self.scenes[self.seq] = f
        if len(self.scenes) > 12:
            del self.scenes[min(self.scenes)]
        masks = R.MaskList()
        for pixels, score in found:
            y, x = np.where(pixels)
            if not len(x):
                continue
            self.mask_id += 1
            masks.append(
                R.Mask(
                    self.mask_id,
                    cam,
                    text or "object",
                    score,
                    pixels,
                    tuple(map(int, (x.min(), y.min(), x.max(), y.max()))),
                    (float(x.mean()), float(y.mean())),
                    len(x),
                    seq=self.seq,
                    prompt={"text": text, "points": points, "labels": labels, "box": box},
                )
            )
        if self.on_find is not None:
            log_find(
                self.on_find, cam, f, self.seq, text, at, masks,
                query=query, points=points, labels=labels, box=box, segment_ms=segment_ms,
            )
        if masks:
            self.show(
                cam, overlay.render(f.rgb, cam=cam, outlines=[(m.pixels, m.label) for m in masks[:3]])[0]
            )
        return masks

    def measure(self, target, *, cams="auto"):
        key = None
        if isinstance(target, R.Thing):
            key = target.id
            target = target.label
        label = target if isinstance(target, str) else "object"
        if isinstance(target, str):
            cam = "head" if cams == "auto" else cams if isinstance(cams, str) else cams[0]
            masks = self.find(cam, target)
            if len(masks) > 1:
                return R.Thing(0, label, False, why_missing=f"有 {len(masks)} 个候选，请从 find 结果中指定单个掩膜")
        elif isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], str):
            masks = self.find(target[0], at=target[1])[:1]
        else:
            masks = R.mask_items(target)
        clouds, views = [], R.Views()
        for mask in masks:
            f = self.scenes.get(mask.seq)
            if f is None:
                raise ValueError("Old observation. Find the object again.")
            label = mask.label
            if f.depth is not None:
                pts = self._depth(f, mask.pixels).points(mask.pixels)
                if len(pts) >= 10:
                    clouds.append(pts)
                    views[mask.cam] = mask
        if not clouds:
            return R.Thing(0, label, False, why_missing="No matching mask with valid head depth")
        cloud = np.vstack(clouds)
        mid = np.median(cloud, axis=0)
        cloud = cloud[np.linalg.norm(cloud - mid, axis=1) <= 0.30]
        if len(cloud) < 10:
            return R.Thing(0, label, False, why_missing="Insufficient depth samples")
        z0, z1 = np.percentile(cloud[:, 2], [3, 97])
        xy = cloud[:, :2]
        axes = np.linalg.eigh(np.cov(xy.T))[1][:, ::-1]
        lo, hi = np.percentile(xy @ axes, [3, 97], axis=0)
        dx, dy = hi - lo
        center = axes @ ((lo + hi) / 2)
        yaw = None if dx <= 1.2 * dy else float(np.rad2deg(np.arctan2(axes[1, 0], axes[0, 0])) % 180)
        # The near surface alone biases the centroid of a round vessel.
        # Compensate along the camera ray, as in X1-VLA's cylindrical cup fit.
        if any(part in label.lower() for part in ("cup", "shaker", "tumbler", "雪克壶", "摇酒壶", "杯")):
            cam_xy = self.scenes[views["head"].seq].pose[:2, 3]
            direction = np.median(xy, axis=0) - cam_xy
            direction /= max(np.linalg.norm(direction), 1e-8)
            normal = np.array([-direction[1], direction[0]])
            a, b = np.percentile(xy @ normal, [5, 95])
            radius = (b - a) * 0.5
            if 0.02 <= radius <= 0.085:
                center = direction * (np.percentile(xy @ direction, 5) + radius) + normal * ((a + b) * 0.5)
                dx = dy = 2 * radius
                yaw = None
        key = key or len(self.measured) + 1
        thing = R.Thing(
            key,
            label,
            True,
            xyz_tuple([*center, (z0 + z1) / 2]),
            float(z1),
            xyz_tuple([dx, dy, z1 - z0]),
            yaw,
            on=f"z {z0:.3f}",
            on_z=float(z0),
            views=list(views),
            masks=views,
            seq=self.seq,
        )
        self.measured[key] = thing
        return thing

    def things(self):
        return R.ThingList(self.measured.values())

    def look(
        self,
        cams="head",
        *,
        grid=False,
        marks=None,
        masks=None,
        crop=None,
        zoom=None,
        tile=False,
        note=None,
    ):
        names = CAMS if cams == "all" else [cams] if isinstance(cams, str) else cams
        pictures, notes = [], []
        for name in names:
            cam = camera_name(name)
            outlines = []
            for item in R.mask_items(masks):
                m = item.masks.get(cam) if isinstance(item, R.Thing) else item
                if m is not None and m.cam == cam:
                    outlines.append((m.pixels, m.label))
            pic, msg = overlay.render(
                self.image(cam),
                cam=cam,
                grid=grid,
                marks=marks,
                outlines=outlines,
                crop=crop,
                zoom=zoom,
                project=lambda p, cam=cam: self.to_pixel(p, cam),
            )
            pictures.append(pic)
            notes.extend(msg)
            self.show(cam, pic)
        attachments = [overlay.side_by_side(pictures)] if tile else pictures
        self.pictures.extend(attachments)
        if grid or tile or marks is not None or masks is not None or crop is not None or zoom is not None:
            self.supplements.extend(attachments)
        return R.Picture(list(names), note or ", ".join(names), notes)
