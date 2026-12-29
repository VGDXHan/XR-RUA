"""Replacing the rest of a running path. Real kinematics, synthetic observations."""

import unittest
from time import monotonic
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from x1_rua.config import HZ
from x1_rua.l0.device import grip_start
from x1_rua.l0.geometry import World, fixed_box
from x1_rua.l0.joint_planner import _rate_ratio
from x1_rua.l0.planner import Planner
from x1_rua.l1.follow import LEAD, Follower, LivePath, Track, ahead, without

TARGET = np.array([0.60, 0.20, 0.30])
GRIP = np.array([-0.01, 0.0, 0.0])


class LivePathTests(unittest.TestCase):
    def path(self, velocity=(0, 0, 0), **options):
        track = Track(np.zeros(3), np.asarray(velocity, float), 0.0)
        return LivePath(np.zeros((60, 6)), "O1", track, **options)

    def test_ticks_already_sent_are_never_replaced(self):
        live = self.path()
        live[10]
        self.assertFalse(live.splice(10, np.ones((60, 6))))
        self.assertTrue(live.splice(11, np.ones((70, 6))))
        self.assertEqual(len(live), 81)
        np.testing.assert_array_equal(live[10], np.zeros(6))
        np.testing.assert_array_equal(live[11], np.ones(6))

    def test_target_must_match_the_track_the_path_was_built_for(self):
        live = self.path(velocity=(0.1, 0, 0))
        seen = {"visible": True, "center": (0.05, 0, 0)}
        self.assertTrue(live.holds(seen, 0.5))
        self.assertFalse(live.holds(dict(seen, center=(0.10, 0, 0)), 0.5))
        self.assertFalse(live.holds(dict(seen, visible=False), 0.5))
        self.assertFalse(live.holds(dict(seen, center=(0.1, 0, 0)), 1.0))  # not updated for too long

    def test_grippers_wait_for_arrival(self):
        self.assertEqual(grip_start({"left": self.path(grip=True)}), 59)
        self.assertEqual(grip_start({"left": self.path()}), 0)
        self.assertEqual(grip_start({"left": np.zeros((9, 6))}), 0)


class FollowerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = Planner()
        row = np.array([0.0, 0.05, -0.10, 0.05, 0, 0])
        cls.start = cls.kin.solve("left", row, np.array([0.45, 0.20, 0.30]), np.eye(3))
        rows = cls.kin.cartesian("left", cls.start, TARGET + GRIP, np.eye(3), "line", gentle=True)
        cls.rows = np.vstack((rows, np.repeat(rows[-1:], max(0, 3 * LEAD - len(rows)), axis=0)))

    def follower(self, ok=True, **options):
        self.checked = []

        def check(row, world, arm, target, rows):
            self.checked.append((world, rows))
            return "" if ok else "碰撞"

        robot = SimpleNamespace(plan=self.kin, log=lambda *_: None)
        return Follower(robot, None, "left", "O1", self.rows, TARGET, check, **options)

    def frame(self, center, velocity=(0, 0, 0), step=0):
        row = np.tile([0.0, 0.05, -0.10, 0.05, 0, 0, 1], 2)
        row[:6] = self.rows[step]
        table = fixed_box("table", [0.716, 0, 0.085], [0.70, 1.48, 0.08])
        body = fixed_box("O1", center, [0.07, 0.07, 0.2])
        world = World(table, (body,), cKDTree(np.empty((0, 3))), {})
        item = {"visible": True, "center": tuple(center), "velocity": tuple(velocity)}
        return SimpleNamespace(items={"O1": item}, world=world, row=row, received=monotonic(), seq=1)

    def end(self, live):
        return self.kin.fk("left", np.asarray(live)[-1])[:3, 3]

    def test_shifted_target_moves_the_end_and_keeps_the_sent_part_and_the_limits(self):
        f = self.follower()
        for n in range(6):
            f.path[n]
        shift = np.array([0.0, 0.02, 0.0])
        f.update(self.frame(TARGET + shift, step=5))
        rows = np.asarray(f.path)
        np.testing.assert_array_equal(rows[: 5 + LEAD], self.rows[: 5 + LEAD])
        np.testing.assert_allclose(self.end(f.path), TARGET + GRIP + shift, atol=0.002)
        self.assertLessEqual(_rate_ratio(rows), 1.0)
        self.assertEqual(len(self.checked), 1)

    def test_rejected_or_too_fast_corrections_leave_the_path_unchanged(self):
        blocked = self.follower(ok=False)
        with self.assertRaisesRegex(ValueError, "碰撞"):
            blocked.update(self.frame(TARGET + [0, 0.02, 0]))
        np.testing.assert_array_equal(np.asarray(blocked.path), self.rows)
        fast = self.follower()
        with self.assertRaises(ValueError):
            fast.update(self.frame(TARGET + [0, 0.02, 0], (0, 3.0, 0)))
        np.testing.assert_array_equal(np.asarray(fast.path), self.rows)

    def test_moving_target_is_met_where_it_will_be(self):
        f = self.follower(hold_s=0.75)
        velocity = np.array([0.0, -0.04, 0.0])
        f.update(self.frame(TARGET, velocity), start=0)
        self.assertGreater(len(f.path), len(self.rows))
        at = self.kin.fk("left", np.asarray(f.path)[f.path.arrival])[:3, 3]
        expected = TARGET + GRIP + velocity * f.path.arrival / HZ
        np.testing.assert_allclose(at, expected, atol=0.004)
        # The hand stays with the target while it closes. The target is no obstacle to itself.
        later = self.kin.fk("left", np.asarray(f.path)[f.path.arrival + 20])[:3, 3]
        np.testing.assert_allclose(later - at, velocity * 20 / HZ, atol=0.003)
        # The initial correction is reviewed too, excluding the moving target from its own path.
        self.assertEqual(len(self.checked), 1)
        self.assertEqual(self.checked[0][0].objects, ())
        f.path[0]
        f.update(self.frame(TARGET + [0, 0.02, 0], velocity))
        self.assertEqual(len(self.checked), 2)
        self.assertEqual(self.checked[-1][0].objects, ())

    def test_small_noise_and_hidden_targets_change_nothing(self):
        f = self.follower()
        f.update(self.frame(TARGET + [0.001, 0, 0]))
        hidden = self.frame(TARGET + [0.05, 0, 0])
        hidden.items["O1"]["source"] = "occluded"
        f.update(hidden)
        np.testing.assert_array_equal(np.asarray(f.path), self.rows)
        self.assertFalse(self.checked)


class PredictionTests(unittest.TestCase):
    def test_first_plan_looks_ahead_by_a_bounded_distance(self):
        from dataclasses import make_dataclass

        body = fixed_box("O1", [0.6, 0, 0.3], [0.05] * 3)
        world = World(fixed_box("table", [0.7, 0, 0.1], [1, 1, 0.1]), (body,), cKDTree(np.empty((0, 3))), {})
        frame_type = make_dataclass("FrameLike", ["items", "world"])
        frame = frame_type({"O1": {"center": (0.6, 0.0, 0.3), "velocity": (0.0, 0.05, 0.0)}}, world)
        near = ahead(frame, "O1")
        np.testing.assert_allclose(near.items["O1"]["center"], [0.6, 0.1, 0.3])
        np.testing.assert_allclose(near.world.objects[0].center[0], [0.6, 0.1, 0.3])
        frame.items["O1"]["velocity"] = (0.0, 1.0, 0.0)
        np.testing.assert_allclose(ahead(frame, "O1").items["O1"]["center"], [0.6, 0.25, 0.3])
        self.assertEqual(without(world, "O1").objects, ())


if __name__ == "__main__":
    unittest.main()
