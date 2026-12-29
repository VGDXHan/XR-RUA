"""Observe liquid crossing a rim in the camera-facing plane sampled by Level."""

import cv2
import numpy as np


class Stream:
    def __init__(self, before, radius, rim, change):
        """Radius and rim row are in sample cells. Change is the photometric noise threshold."""
        self.radius, self.change = radius, change
        middle = before.shape[1] // 2
        reach = round(0.7 * radius)  # stay off the walls
        self.cols = np.arange(middle - reach, middle + reach)
        # The flared wall can sweep the margins when the cup moves. Count
        # motion in the central half, but measure width over the wider band.
        self.core = slice(reach - round(radius / 2), reach + round(radius / 2))
        # A close spout may expose only half a radius of free fall. Follow the
        # jet into the cup for another half radius to distinguish glints on ice.
        top = max(0, round(rim - radius / 2))
        self.band = slice(top, round(rim + radius / 2))
        self.split = round(rim) - top
        self.lip = round(rim + radius / 8) - top
        self.before = before[self.band].mean(-1)
        self.crossing = False

    def _highlight(self, gray, free):
        """A single unbroken bright jet against two unchanged, visible flanks."""
        cols = self.cols
        gap = round(self.radius / 4)
        left, right = cols - gap, cols + gap
        delta = gray - self.before
        contrast = gray[:, cols] - np.maximum(gray[:, left], gray[:, right])
        changed = np.maximum(np.abs(delta[:, left]), np.abs(delta[:, right]))
        visible = free[:, cols] & free[:, left] & free[:, right]
        bright = np.minimum(delta[:, cols], contrast) > 2 * self.change
        narrow = (visible & bright & (changed < 2 * self.change))[:self.lip]
        _, _, stats, _ = cv2.connectedComponentsWithStats(narrow.astype(np.uint8))
        return int(stats[1:, cv2.CC_STAT_HEIGHT].max(initial=0)) / len(narrow)

    def _crossing(self, moving, shared):
        """Fraction of rows supported on both sides of the opening by one moving streak."""
        # Join breaks within the same 5-cell blur footprint as the visibility
        # mask. Count only observed rows and let the streak run obliquely.
        joined = cv2.dilate(moving.astype(np.uint8), np.ones((5, 5), np.uint8)) & shared
        count, labels = cv2.connectedComponents(joined)
        support = 0.0
        for label in range(1, count):
            streak = moving & (labels == label)
            rows = streak[:, self.core].any(axis=1)
            # No broader on average than the separation of the two flanks.
            if streak.sum() > rows.sum() * self.radius / 2:
                continue
            support = max(support, min(rows[:self.split].mean(), rows[self.split:].mean()))
        return float(support)

    def observe(self, now, free, previous, shared, inside_motion, diagnostics):
        gray, visible = now[self.band].mean(-1), free[self.band]
        span = self._highlight(gray, visible)
        shared = shared[self.band, self.cols]
        delta = gray[:, self.cols] - previous[self.band, self.cols].mean(-1)
        if shared.any():
            delta -= np.median(delta[shared])  # subtract the common change in illumination
        moving = shared & (np.abs(delta) > self.change)
        support = self._crossing(moving, shared)
        diagnostics.update(stream_span=round(span, 3), stream_motion=round(support, 3))

        # Transparent flow changes sign with the background. Require two
        # successive crossings and motion inside the vessel as corroboration.
        crossed = self.crossing
        self.crossing = support >= 2 / 3
        # On stationary ice a few glints remain after exposure correction.
        # Allow 5% changing area, while requiring two thirds of the mouth
        # to be both observable and still for a negative reading.
        quiet = inside_motion is not None and inside_motion < 0.05
        if span == 1 or (crossed and self.crossing and inside_motion is not None and not quiet):
            return "flowing"
        if quiet and support < 1 / 3 and (shared & ~moving).mean() >= 2 / 3:
            return "clear"
        return "unknown"
