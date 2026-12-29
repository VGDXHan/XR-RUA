"""Absolute liquid height in a round vessel seen by the head camera.

Project candidate surfaces from the measured foot to the mouth. Look for the meniscus
or a colour boundary in the current picture. When ice breaks the outline, compare
against the original view of the cup. The reference itself need not be empty.
All geometry is in lift_link. Only the aligned LingBot depth is used for occlusion.
"""

from collections import deque

import cv2
import numpy as np

from .rim import rim_center
from .stream import Stream

STEP = 0.001  # m between samples, about one pixel of the head camera on the table
BINS = 100  # 1% spacing, roughly a pixel on a 10 cm cup. Not a bound on measurement error.
CHANGES = (9, 11)  # of 255, blurred. The fine one sees pale liquids, the coarse one bears glints that came or went
SHIFT = 2  # px the vessel may be off its measured place between both pictures
FRONT = 0.015  # m before the near wall from which depth belongs to something else. Fingers stand 25 to 35 mm before it
BESIDE = 1.5, 2.0  # radii of the body between which the picture beside it is watched, clear of a wider mouth
HIDDEN = 8  # same obscured height as two of the original 24 bins
SEEN = 0.5  # share of the pixels of a level that must be free to judge it
ARC = 1 / 3  # equivalent to 8 of the 24 samples on each side at full contrast, required in three views


class Level:
    def __init__(self, before, center, size, axis=(0.0, 0.0, 1.0), *, held=False, flow_only=False):
        self.flow_only = flow_only
        self.reference, self.held = before, held
        self.radius, self.height = size[0] / 2, size[2]
        self.shift_bins = SHIFT * STEP * BINS / self.height
        self.center, self.axis = np.asarray(center, float), np.asarray(axis, float)
        rim = rim_center(before, {"center": center, "size": size}) if self.axis[2] == 1 else None
        # A flared lip often projects below the top of the fitted cylinder.
        self.lip = 1.0 if rim is None else 0.5 + (rim[2] - center[2]) / self.height
        self.before, self.clear, pixels = self._sample(before, self.center, self.axis)
        reach = cv2.remap(self._reach(before), *pixels, cv2.INTER_NEAREST, borderValue=-1)
        self.body = reach >= 0
        self.beside = np.zeros_like(self.body)
        self.beside[:, np.abs(np.linspace(-BESIDE[1], BESIDE[1], self.body.shape[1])) > BESIDE[0]] = True
        self.bins = np.maximum(reach, 0).astype(int)
        self.total = np.bincount(self.bins[reach >= 0], minlength=BINS)
        radius = self.radius / STEP
        self.stream = Stream(self.before, radius, radius + (1 - self.lip) * self.height / STEP, CHANGES[-1])
        self.arcs = deque(maxlen=3)
        self.previous = self.before, np.zeros_like(self.clear)
        self.liquid_seen = False
        self.last = self.answer = self.initial = None
        self.initial = self.fraction(before) or None

    def _project(self, frame, points):
        seen = (points - frame.pose[:3, 3]) @ frame.pose[:3, :3]
        uv = seen @ frame.k.T
        return (uv[..., :2] / uv[..., 2:]).astype(np.float32), seen[..., 2]

    def _reach(self, frame):
        """For each pixel the lowest level, in bins, at which a liquid in the body covers it. -1 outside."""
        side = np.cross(self.axis, [1.0, 0, 0])
        side /= np.linalg.norm(side)
        turn = np.linspace(0, 2 * np.pi, 48, endpoint=False)[:, None]
        ring = self.radius * (np.cos(turn) * side + np.sin(turn) * np.cross(self.axis, side))
        levels = self.center + self.axis * (np.arange(BINS + 1)[:, None] / BINS - 0.5) * self.height
        rings = self._project(frame, levels[:, None] + ring)[0]
        page = np.full(frame.rgb.shape[:2], -1, np.float32)
        for n in range(BINS, 0, -1):
            hull = cv2.convexHull(np.vstack((rings[0], rings[n])))
            cv2.fillConvexPoly(page, np.rint(hull).astype(np.int32), n - 1)
        return page

    def _sample(self, frame, center, axis):
        """The body on a plane through its axis facing the camera, where nothing stands before it, and the pixels."""
        side = np.cross(axis, center - frame.pose[:3, 3])
        side /= np.linalg.norm(side)
        along = np.arange(self.height / 2 + self.radius, -self.height / 2 - self.radius, -STEP)
        across = np.arange(-BESIDE[1] * self.radius, BESIDE[1] * self.radius, STEP)
        plane = center + along[:, None, None] * axis + across[:, None] * side
        uv, away = self._project(frame, plane)
        pixels = uv[..., 0], uv[..., 1]
        picture = cv2.GaussianBlur(cv2.remap(frame.rgb, *pixels, cv2.INTER_LINEAR), (0, 0), 1.5).astype(np.float32)
        free = np.ones(away.shape, bool)
        if frame.depth is not None:
            depth = cv2.remap(np.asarray(frame.depth, dtype=np.float32), *pixels, cv2.INTER_NEAREST)
            ahead = frame.pose[:3, 2]
            wall = away - self.radius * np.linalg.norm(ahead - ahead @ axis * axis)
            free = depth > wall - FRONT  # no depth is no free view either
            free = cv2.erode(free.astype(np.uint8), np.ones((5, 5))) > 0  # the blur carries a finger over its edge
        return picture, free, pixels

    def _difference(self, now, free):
        """Change of each sample, after the small shift that makes both pictures agree best and at equal brightness."""
        beside = free & self.beside
        if beside.any():
            # Pair the pixels before taking the median. Shadows on one side of
            # the cup can move the two independent brightness medians apart.
            now = now + np.median(self.before[beside] - now[beside], 0)
        gray, was = now.mean(-1), self.before.mean(-1)[free]
        shifts = [(dy, dx) for dy in range(-SHIFT, SHIFT + 1) for dx in range(-SHIFT, SHIFT + 1)]
        shift = min(shifts, key=lambda shift: np.percentile(np.abs(np.roll(gray, shift, (0, 1))[free] - was), 30))
        return np.abs(np.roll(now, shift, (0, 1)) - self.before).max(-1), shift[1]

    def _flow(self, now, free, center, axis):
        """Compare like samples in both the opening and the body."""
        if self.last is not None and not self.held:
            # The latest table fit defines the grid for BOTH exposures. Each
            # camera pose and depth mask still belongs to its original image.
            previous, seen, _ = self._sample(self.last, center, axis)
        else:
            # A carried receiver actually moves. Its samples already share cup
            # coordinates through the measured hand pose at each exposure.
            previous, seen = self.previous
        self.previous = now, free
        shared = seen & free
        motion = self._inside_motion(now, previous, shared & self.body)
        self.flow_state = self.stream.observe(now, free, previous, shared, motion, self.diagnostics)
        self.flowing = self.flow_state == "flowing"
        self.diagnostics.update(flowing=self.flowing, flow_state=self.flow_state, inside_motion=motion)

    @staticmethod
    def _inside_motion(now, before, common):
        """Fraction changing between consecutive views, discounting a uniform exposure change."""
        if not common.any():
            return None
        delta = now[common] - before[common]
        delta -= np.median(delta, axis=0)
        return float(np.mean(np.abs(delta).max(axis=1) > CHANGES[-1]))

    def _trace_arc(self, stamp, h, r, radii, score, old):
        """A weaker pair of arcs must be new and follow one surface across three exposures."""
        band = np.abs(np.arange(len(score)) - h)
        if (self.last is None or old or score[h, r] < ARC or score[band > HIDDEN].max() >= ARC
                or self.diagnostics["visible_fraction"] < SEEN):
            self.arcs.clear()
            return False
        if self.arcs:
            previous, height, radius = self.arcs[-1]
            # The surface can rise. A fall beyond registration error, an unresolved
            # jump in height or a different wall radius breaks the observation.
            if (stamp <= previous or not -self.shift_bins <= h - height <= HIDDEN
                    or abs(radii[r] - radius) > SHIFT * STEP):
                self.arcs.clear()
        self.arcs.append((stamp, h, radii[r]))
        if len(self.arcs) < self.arcs.maxlen:
            return False
        self.diagnostics["arc_rise"] = float(h - self.arcs[0][1]) / BINS
        return True

    def _rings(self, frame, center, axis, dx, heights, radii):
        """Sample the near and far wall of each ring in the specified exposure."""
        side = np.cross(axis, center - frame.pose[:3, 3])
        side /= np.linalg.norm(side)
        # The measured lateral shift registers the image to the reference.
        # Shift the projected circles in the opposite direction on this image.
        center = center - side * dx * STEP
        angle = np.linspace(-np.pi / 3, np.pi / 3, 24)[:, None]
        near = np.cos(angle) * np.cross(axis, side) + np.sin(angle) * side
        rings = radii[:, None, None] * np.vstack((-near, near))
        levels = center + self.height * (heights[:, None] / BINS - 0.5) * axis
        uv, _ = self._project(frame, levels[:, None] + rings.reshape(-1, 3))
        rgb = cv2.remap(frame.rgb, uv, None, cv2.INTER_LINEAR).reshape(len(heights), len(radii), 2, -1, 3)
        valid = np.ones(rgb.shape[:-1], bool)
        if frame.depth is not None:
            wall = self._project(frame, levels + self.radius * np.cross(axis, side))[1]
            depth = cv2.remap(frame.depth, uv, None, cv2.INTER_NEAREST)
            valid = (depth > wall[:, None] - FRONT).reshape(valid.shape)
        return rgb, valid

    @staticmethod
    def _arc_support(rgb, valid):
        # A bright or dark line is coherent along both arcs. Clip its contrast
        # against adjacent heights so isolated reflections on ice cannot dominate.
        # Both arcs need nearly half their length at full contrast.
        gray = rgb.mean(-1, dtype=np.float32)
        ridge = gray[2:-2] - (gray[:-4] + gray[4:]) / 2
        clear = valid[:-4] & valid[2:-2] & valid[4:]
        return np.abs((clear * ridge / (np.abs(ridge) + CHANGES[-1])).mean(-1))

    def _outline(self, frame, center, axis, dx=0):
        """Match the two arcs of a horizontal highlight or the far edge of tinted liquid."""
        # Allow 20% taper each way, in roughly 1 mm steps for an 80 mm body.
        radii = self.radius * np.linspace(0.8, 1.2, 17)
        heights = np.arange(BINS + 1)
        rgb, valid = self._rings(frame, center, axis, dx, heights, radii)
        valid[heights + 2 >= min(self.lip, 1.0) * BINS] = False
        score = self._arc_support(rgb, valid).min(-1)
        h, r = np.unravel_index(score.argmax(), score.shape)
        candidate = float(h + 2) / BINS
        old = False
        strong = score[h, r] > 0.45
        if self.last is not None and score[h, r] >= ARC:
            # Reproject the candidate onto the original RGB, including the lip
            # excluded from liquid heights. A strong new pair can overlap a
            # single old glint. Reject it when the pair itself was already there.
            pose = (self.center, self.axis, 0) if self.held else (center, axis, dx)
            # Match within the same spatial registration error in radius and
            # height. Each ridge uses two samples above and two below its centre.
            margin = int(self.shift_bins)
            band = np.arange(h - margin, h + 5 + margin)
            nearby = radii[np.abs(radii - radii[r]) <= SHIFT * STEP]
            base = self._rings(self.reference, *pose, band, nearby)
            support = self._arc_support(*base)
            reference = support.min(axis=-1).max() if strong else support.max()
            self.diagnostics["arc_reference"] = round(float(reference), 3)
            old = reference >= ARC
        traced = self._trace_arc(frame.stamp, h, r, radii, score, old)
        self.diagnostics.update(arc_support=round(float(score[h, r]), 3), arc_frames=len(self.arcs),
                                arc_candidate=candidate if score[h, r] else None)
        initial = self.initial is not None and abs(candidate - self.initial) * self.height <= SHIFT * STEP
        if strong and (not old or initial):
            self.diagnostics["method"] = "meniscus"
            return candidate

        # The far arc is the top of the coloured region in a downward view.
        # Removing luminance leaves the colour step across the liquid surface.
        far = rgb[:, len(radii) // 2, 0].astype(np.float32)
        clear = valid[:, len(radii) // 2, 0]
        delta = (far[:-6] - far[6:]) * (clear[:-6] & clear[6:])[..., None]
        colour = delta - delta.mean(-1, keepdims=True)
        contrast = np.abs(np.median(colour, axis=1)).max(-1)
        self.diagnostics["color_step"] = round(float(contrast.max()), 2)
        if contrast.max() > 2 * CHANGES[0]:
            # Centre the step within its six-sample support.
            self.diagnostics["method"] = "color"
            indexes = np.flatnonzero(np.abs(np.arange(len(contrast)) - contrast.argmax()) <= 3)
            return float(np.average(indexes + 3, weights=contrast[indexes])) / BINS
        if traced:
            self.diagnostics["method"] = "tracked_meniscus"
            return candidate
        return None

    def fraction(self, frame, center=None, axis=None):
        """Update diagnostics and flowing once per image. Flow alone gives no height."""
        if frame is not self.last:
            self.last, self.answer = frame, self._read(frame, center, axis)
            if self.answer:
                self.liquid_seen = True
        return self.answer

    def _read(self, frame, center, axis):
        center = self.center if center is None else np.asarray(center, float)
        axis = self.axis if axis is None else np.asarray(axis, float)
        now, free, _ = self._sample(frame, center, axis)
        free &= self.clear
        inside = free & self.body
        count = np.bincount(self.bins[inside], minlength=BINS)
        known = count >= np.maximum(SEEN * self.total, 1)
        self.diagnostics = {"method": "unknown", "reason": "", "visible_fraction": float(known.mean())}
        self._flow(now, free, center, axis)
        if self.flow_only:
            return None
        enough = np.count_nonzero(known) >= BINS / 2
        difference, dx = self._difference(now, free) if enough else (None, 0)
        outline = self._outline(frame, center, axis, dx)
        if outline is not None:
            return outline
        if not enough:
            self.diagnostics["reason"] = "too_few_visible_bands"
            return None
        # Once a surface is visible in the reference, a change below it could
        # be the old surface disappearing. It cannot identify the new height.
        if self.initial is not None:
            self.diagnostics["reason"] = "outline_lost"
            return None
        beside = difference[free & self.beside]
        for change in CHANGES:
            changed = np.bincount(self.bins[inside & (difference > change)], minlength=BINS) / np.maximum(count, 1)
            found = self._surface(np.where(known, changed, 0.5), known)
            # A liquid changes nothing beside the vessel. An arm or another vessel before it does.
            outside = float(np.mean(beside > change)) if beside.size else None
            self.diagnostics.update(change_threshold=change, outside_change=None if outside is None else round(outside, 3))
            if outside is not None and outside > 0.3:
                reason = "outside_change"
            elif found is None:
                reason = "no_clear_boundary"
            elif found > self.lip:
                reason = "above_rim"
            elif not found and not self._empty(now, free, inside, count, known):
                reason = "empty_unconfirmed"
            else:
                self.diagnostics["method"] = "change" if found else "empty"
                return found
        self.diagnostics["reason"] = reason
        return None

    def _empty(self, now, free, inside, count, known):
        """Look through to a textured background. Unchanged ice is not an empty cup."""
        if self.liquid_seen or self.diagnostics["arc_support"] >= ARC:
            return False
        outside = now[free & self.beside]
        if not len(outside) or not known[0]:
            return False
        background = np.median(outside, 0)
        distance = np.abs(now - background).max(-1)
        if not np.any(outside != background) or np.median(distance[inside & (self.bins == 0)]) > CHANGES[-1]:
            return False
        # Allow a narrow jet through the body, but no band spanning most of its width.
        different = np.bincount(self.bins[inside & (distance > 2 * CHANGES[-1])], minlength=BINS)
        return not np.any(different[known] > count[known] / 2)

    def _surface(self, share, known):
        """The level that parts changed from unchanged. Hidden levels speak neither way."""
        gain = np.r_[0, np.cumsum(share - 0.5)]
        best = np.flatnonzero(gain > gain.max() - 1e-6)
        top = int(best[0])
        below, above = share[:top][known[:top]], share[top:][known[top:]]
        self.diagnostics.update(
            candidate=top / BINS, hidden_bins=int(best[-1] - top),
            below_change=round(float(below.mean()), 3) if below.size else None,
            above_change=round(float(above.mean()), 3) if above.size else None,
        )
        # The surface may be behind a finger. Something before the vessel or a change of the light ends at no level.
        if best[-1] - top > HIDDEN or top and below.mean() < 0.7 or not len(above) or above.mean() > 0.3:
            return None
        return top / BINS
