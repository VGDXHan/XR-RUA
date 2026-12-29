"""Offline checks of the x1_core motion planner on the station layouts. No ROS and no simulator."""

import time
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from x1_rua.config import HZ
from x1_rua.l0 import motion
from x1_rua.l0.device import Paused
from x1_rua.l0.geometry import Box, World, arm_boxes, fixed_box
from x1_rua.l0.planner import Planner
from x1_rua.l1.occupancy import VOXEL, embedded
from x1_rua.sim.layouts import LAYOUTS, resolve_layout
from x1_rua.station.planning import StationPlanner

ROW = np.tile([0, 0.05, -0.10, 0.05, 0, 0, 1.0], 2)
TABLE = fixed_box("table", [0.716, 0, 0.085], [0.70, 1.48, 0.08])
TOP = 0.125
# The obstacles leave no room for the hand here. The planner answers with a motion that touches them.
TIGHT = {("posts", ("left",)), ("posts", ("right",)), ("posts", ("left", "right")), ("random-1", ("right",)), ("random-4", ("right",))}
SHAKER, CUP = (0.034, 0.20), (0.036, 0.10)


def never():
    return False


def corners(box):
    return box.center[0] + (np.array(np.meshgrid(*[[-1, 1]] * 3)).T.reshape(-1, 3) * box.half) @ box.axes[0].T


def distance(a, b):
    """Between two convex bodies given by their vertices. Exact, unlike the axis projections of check_path."""
    middle, w = b.mean(axis=0), 100.0
    one, two = np.repeat([1.0, 0.0], [len(a), len(b)]), np.repeat([0.0, 1.0], [len(a), len(b)])
    x, _ = nnls(np.vstack((np.hstack(((a - middle).T, (middle - b).T)), w * one, w * two)), [0, 0, 0, w, w], maxiter=5000)
    return np.linalg.norm(np.hstack((a.T, -b.T)) @ x)


def vessel(name, xy, radius, height):
    center = np.array([*xy, TOP + height / 2])
    box = Box(name, center[None], np.eye(3)[None], np.array([radius, radius, height / 2]), cylinder=True)
    return box, {"shape": "cylinder", "center": tuple(center), "size": (2 * radius, 2 * radius, height), "visible": True}


def voxels(center, size, cell=VOXEL):
    """The shell of an obstacle as the scene reports it."""
    axes = [np.arange(c - s / 2 + cell / 2, c + s / 2, cell) for c, s in zip(center, size, strict=True)]
    return [fixed_box("obstacle", p, [cell] * 3) for p in np.stack(np.meshgrid(*axes), -1).reshape(-1, 3)]


def mapped(fixtures, objects):
    """What the map keeps: nothing 3 mm or more inside the arms or a target. Some presets start inside a glass."""
    kin = Planner().kin
    arms = [b for i, arm in enumerate(("left", "right")) for b in arm_boxes(kin, arm, ROW[7 * i : 7 * i + 6], 1.0, stroke=0.0975)]
    filled = embedded(np.array([f.center[0] for f in fixtures]).reshape(-1, 3), (*arms, *objects))
    return tuple(f for f, inside in zip(fixtures, filled, strict=True) if not inside)


def station(name):
    layout = resolve_layout(name)
    shaker = vessel("O1", np.array(layout.shaker) / 1000, *SHAKER)
    cup = vessel("O2", np.array(layout.cup) / 1000, *CUP)
    fixtures = []
    for slot in (layout.left, layout.right, *layout.extra):
        if slot:
            x, y, dx, dy, dz = np.array(slot) / 1000
            fixtures += voxels((x, y, TOP + dz / 2), (dx, dy, dz))
    world = World(TABLE, (shaker[0], cup[0]), cKDTree(np.empty((0, 3))), {}, True, 0.0975, fixtures=mapped(fixtures, (shaker[0], cup[0])))
    return SimpleNamespace(row=ROW, world=world, items={"O1": shaker[1], "O2": cup[1]})


class MotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = Planner().kin
        cls.planner = StationPlanner(None, None)

    def tcp(self, arm, rows):
        return np.array([self.kin.fk_and_jacobian(arm, q)[0] for q in rows])

    def verify(self, frame, found):
        """Limits of the device, and the smallest gap to measured obstacles with exact geometry."""
        for arm, rows in found.rows.items():
            i = 7 * ("left", "right").index(arm)
            np.testing.assert_allclose(rows[0], frame.row[i : i + 6], atol=1e-9)
            padded = np.vstack((rows[0], rows, rows[-1]))
            self.assertLessEqual(np.abs(np.diff(padded, axis=0)).max() * HZ, 1.1 + 1e-6)
            self.assertLessEqual(np.abs(np.diff(padded, n=2, axis=0)).max() * HZ**2, 4.0 + 1e-6)
        lows = np.array([f.center[0] - f.half for f in frame.world.fixtures]).reshape(-1, 3)
        highs = np.array([f.center[0] + f.half for f in frame.world.fixtures]).reshape(-1, 3)
        ticks = range(0, len(next(iter(found.rows.values()))), 3)
        gaps = np.full(len(ticks), 0.06)
        for arm, rows in found.rows.items():
            for box in arm_boxes(self.kin, arm, rows, 1.0, stroke=0.0975):
                if box.link < 6:
                    continue
                for n, k in enumerate(ticks):
                    body = box.center[k] + np.asarray(box.support) @ box.axes[k].T
                    apart = np.maximum(lows - body.max(axis=0), body.min(axis=0) - highs).max(axis=1)
                    for f in np.argsort(apart)[:12]:
                        if apart[f] < gaps[n]:
                            gaps[n] = min(gaps[n], distance(body, corners(frame.world.fixtures[f])))
        # Some presets start in contact. It counts from where the hand has left it.
        away = np.flatnonzero(gaps > 0.001)
        self.assertTrue(len(away))
        self.start_gap = gaps[0]
        return gaps[away[0] :].min()

    def attempt(self, name, targets, **angles):
        frame = station(name)
        goals = {arm: self.planner.goal(frame, key, arm, **angles) for arm, key in targets.items()}
        began = time.perf_counter()
        found = motion.plan(ROW, frame.world, goals, cancelled=never)
        spent = time.perf_counter() - began
        speed = max(np.abs(np.diff(q, axis=0)).max(axis=1)[found.entry - 1] * HZ for q in found.rows.values())
        length = [np.linalg.norm(p[found.entry, :3, 3] - p[-1, :3, 3]) for p in (self.tcp(a, q) for a, q in found.rows.items())]
        print(f"{name} {'+'.join(targets)} plan {spent:.2f} s, move {(len(next(iter(found.rows.values()))) - 1) / HZ:.2f} s, "
              f"entry {speed:.2f} rad/s, line {np.round(np.array(length) * 1000)} mm, gap {found.clearance * 1000:.1f} mm {found.nearest}, "
              f"{'direct' if found.direct else 'search'}, {[np.round(np.degrees(g[:2])).tolist() for g in found.grasps.values()]}")
        return frame, found, speed

    def check(self, name, targets, frame, found):
        gap = self.verify(frame, found)
        print(f"    exact gap {gap * 1000:.1f} mm, at the start {self.start_gap * 1000:.1f} mm")
        if (name, tuple(targets)) not in TIGHT:
            self.assertGreater(gap, 1e-4)

    def test_single_grasps(self):
        self.single(LAYOUTS)

    def test_single_grasps_random(self):
        self.single([f"random-{n}" for n in range(8)])

    def single(self, layouts):
        for name in layouts:
            for targets in ({"left": "O1"}, {"right": "O2"}):
                with self.subTest(layout=name, targets=targets):
                    frame, found, speed = self.attempt(name, targets)
                    self.check(name, targets, frame, found)
                    self.assertGreater(speed, 0.03)  # it does not stop where the insertion begins

    def test_both_hands(self):
        for name in LAYOUTS:
            with self.subTest(layout=name):
                targets = {"left": "O1", "right": "O2"}
                frame, found, _ = self.attempt(name, targets)
                self.check(name, targets, frame, found)

    def test_a_given_angle_is_kept(self):
        _, found, _ = self.attempt("default", {"left": "O1"}, yaw=0, pitch=0)
        np.testing.assert_allclose(self.tcp("left", found.rows["left"][-1:])[0, :3, 0], [1, 0, 0], atol=1e-3)

    def test_lines(self):
        frame = station("default")
        start = self.tcp("left", [ROW[:6]])[0]
        up = [(start[:3, 3] + [0, 0, 0.005 * n], start[:3, :3]) for n in range(1, 21)]
        line = motion.trace(ROW, frame.world, {"left": motion.track("left", ROW[:6], up)})
        self.verify(frame, line)
        np.testing.assert_allclose(self.tcp("left", line.rows["left"][-1:])[0, :3, 3], up[-1][0], atol=1e-3)
        with self.assertRaises(Paused):
            motion.plan(ROW, frame.world, {"left": self.planner.goal(frame, "O1", "left")}, cancelled=lambda: True)

    def test_overlap_never_refuses(self):
        start = self.tcp("left", [ROW[:6]])[0]
        inside = World(TABLE, (), cKDTree(np.empty((0, 3))), {}, fixtures=(fixed_box("at", start[:3, 3], [0.12] * 3),))
        found = motion.plan(ROW, inside, {"left": motion.Goal(joints=(ROW[:6] + [0.2, 0.2, -0.2, 0.2, 0.2, 0.2],))}, cancelled=never)
        np.testing.assert_allclose(found.rows["left"][-1], ROW[:6] + [0.2, 0.2, -0.2, 0.2, 0.2, 0.2], atol=1e-6)
        self.assertLess(found.clearance, 0)
        self.assertIn("at", found.nearest)
        up = [(start[:3, 3] + [0, 0, 0.005 * n], start[:3, :3]) for n in range(1, 11)]
        self.assertLess(motion.trace(ROW, inside, {"left": motion.track("left", ROW[:6], up)}).clearance, 0)

    def test_motion_keeps_away_when_there_is_room(self):
        """A post beside the straight way is passed at a distance, although touching distance would be faster."""
        start = self.tcp("left", [ROW[:6]])[0]
        goal = start[:3, 3] + [0.25, 0, 0]
        ends = tuple(motion.inverse("left", ROW[:6], goal, start[:3, :3]))
        side = start[:3, 3] + [0.15, 0.13, 0]
        world = World(TABLE, (), cKDTree(np.empty((0, 3))), {}, True, 0.0975, fixtures=tuple(voxels(side, (0.04, 0.04, 0.2))))
        way = [(start[:3, 3] + [0.005 * n, 0, 0], start[:3, :3]) for n in range(1, 51)]
        line = motion.trace(ROW, world, {"left": motion.track("left", ROW[:6], way)})
        found = motion.plan(ROW, world, {"left": motion.Goal(joints=ends)}, cancelled=never)
        print(f"straight {line.clearance * 1000:.1f} mm {line.nearest}, planned {found.clearance * 1000:.1f} mm {found.nearest}")
        self.assertGreater(found.clearance, max(0.01, line.clearance))


if __name__ == "__main__":
    unittest.main()
