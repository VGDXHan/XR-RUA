"""Where glass and metal things stand while the arm hides a part of them."""

from dataclasses import dataclass

import cv2
import numpy as np

SAME = 0.9  # this much of what is left of an outline has to lie on the remembered one
LESS = 0.9  # an outline smaller than this part of its best view is hidden to some degree
SPREAD = np.ones((11, 11), np.uint8)  # outlines of a still thing differ by a few pixels
MIN_PIXELS = 60
GONE_S = 2.0  # in full view and without an outline for this long


@dataclass
class Thing:
    outline: np.ndarray  # slightly widened
    points: np.ndarray  # lift_link, empty when it stands out of range
    area: int  # pixels in its best view
    seen: float


class BestView:
    """Next to the arm LingBot-Depth gives a half hidden thing the depth of the arm. Its place before that is better.

    A thing that was never seen better, or that no longer lies where it was, is measured as it is now.
    """

    def __init__(self):
        self.things = []

    def split(self, frame, outlines, robot, targets, usable):
        """Pixels to measure in this frame, and the remembered points of the things the arm hides a part of.

        `targets` are the pixels of tracked things, which have a model of their own. `usable` are the pixels whose
        depth may become an obstacle.
        """
        # What is about to be picked up must not be left behind as a memory.
        self.things = [t for t in self.things if (t.outline & targets).sum() < 0.3 * t.outline.sum()]
        visible = outlines & ~robot & ~targets
        beside = cv2.dilate(robot.astype(np.uint8), SPREAD) > 0
        count, label, stats, _ = cv2.connectedComponentsWithStats(visible.astype(np.uint8))
        pixels, recalled, viewed = outlines & ~robot, [], []
        for i in range(1, count):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < MIN_PIXELS:
                continue
            part = label == i
            known, best = [], 0
            if (part & beside).any():
                known, covered = self._under(part, area)
                best = sum(t.area for t in known) if covered >= SAME else 0
            if area < LESS * best:
                pixels &= ~part
                recalled += [t for t in known if not any(t is r for r in recalled)]
            else:
                # The best area stays, so that an arm creeping over a thing does not wear the memory away.
                wide = cv2.dilate(part.astype(np.uint8), SPREAD) > 0
                viewed.append(Thing(wide, frame.points(part & usable), max(area, best), frame.stamp))
        kept = []
        for thing in self.things:
            if (thing.outline & (outlines | beside)).any():
                thing.seen = frame.stamp
            replaced = any((thing.outline & new.outline).sum() > 0.3 * min(thing.outline.sum(), new.outline.sum()) for new in viewed)
            if any(thing is r for r in recalled) or not replaced and frame.stamp - thing.seen <= GONE_S:
                kept.append(thing)
        self.things = kept + viewed
        return pixels, np.vstack([np.empty((0, 3)), *(t.points for t in recalled)])

    def _under(self, part, area):
        """The fewest remembered things that lie under a visible part, and how much of it they cover."""
        found, left = [], part.copy()
        for thing in sorted(self.things, key=lambda t: -(t.outline & part).sum()):
            if (thing.outline & left).sum() < 0.1 * area:  # the rim of a neighbour, or the same thing again
                continue
            found.append(thing)
            left &= ~thing.outline
        return found, 1 - left.sum() / area
