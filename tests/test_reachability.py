"""Offline regressions for the 2026-12-19 shaker and cup targets, in lift_link."""

import unittest

import numpy as np

from x1_rua.config import HZ
from x1_rua.l0.kinematics import DEFAULT_TCP_OFFSET
from x1_rua.l0.planner import Planner, rotation_error
from x1_rua.l1.robot import BASIS, rotation_of

# Only rounded start poses were recorded, not raw joint positions.
CASES = (
    ("left", (0.484, 0.267, 0.181), (0, -1, -1), (0.680, 0.268, 0.220)),
    ("right", (0.483, -0.260, 0.182), (1, 1, -1), (0.719, -0.253, 0.183)),
)


class ReachabilityTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner()

    def check_path(self, side, start, target, pitch):
        rot = BASIS.T @ rotation_of(pitch, 0, 0)
        rows = self.plan.cartesian(side, start, np.array(target), rot, "auto")
        lo, hi = self.plan.kin.limits(side)
        self.assertTrue(((lo <= rows) & (rows <= hi)).all())
        np.testing.assert_allclose(rows[0], start, atol=1e-9)
        self.assertLessEqual(np.max(abs(np.diff(rows, axis=0))) * HZ, 1.1)
        self.assertLessEqual(np.max(abs(np.diff(rows, n=2, axis=0))) * HZ**2, 4)
        tip = self.plan.fk(side, rows[-1])
        self.assertLess(np.linalg.norm(tip[:3, 3] - target), 0.004)
        self.assertLess(np.linalg.norm(rotation_error(tip[:3, :3], rot)), 0.04)

    def test_logged_targets_depend_on_pitch(self):
        for side, xyz, angles, target in CASES:
            start = self.plan.solve(side, np.zeros(6), np.array(xyz), BASIS.T @ rotation_of(*angles))
            with (
                self.subTest(side=side, pitch=90),
                self.assertRaisesRegex(ValueError, "Waypoint 18/20: .*endpoint: .*IK failed"),
            ):
                self.check_path(side, start, target, 90)
            for pitch in (0, 30, 45, 60, 70):
                with self.subTest(side=side, pitch=pitch):
                    self.check_path(side, start, target, pitch)

    def test_downward_targets_exceed_link_lengths_even_with_ik_tolerances(self):
        # A geometric bound independent of the numerical solver and its seed.
        for side, _, _, target in CASES:
            chain = self.plan.kin.chains[side]
            j1, j2, j3, j4, j5, j6 = (origin[:3, 3] for origin in chain.origins)
            reach = np.linalg.norm(j3) + np.linalg.norm(j4)  # J2 to J4
            delta = target - chain.base_in_lift[:3, 3] - j1
            radial = np.linalg.norm(delta[:2]) - j2[0]
            wrist = j5[0] + j6[0] + DEFAULT_TCP_OFFSET[0]
            required = np.hypot(radial, delta[2] - j2[2] + wrist)
            # J5 rotates about local z, J6 about tool x. The y/z offsets
            # have fixed combined length. With the tip within 0.04 rad of
            # vertical, |J5| <= 0.04 too (its transverse component is sin J5).
            offset = np.hypot(j5[1], j5[2] + j6[2])
            slack = offset + (wrist + j5[0]) * 0.04 + 0.004
            self.assertGreater(required - slack, reach)

    def test_horizontal_from_joint_bounds(self):
        # Zero seed used to stop IK after two evaluations on the left.
        # On the right the cubic spline exceeded J3's upper limit.
        for side, _, _, target in CASES:
            with self.subTest(side=side):
                self.check_path(side, np.zeros(6), target, 0)

    def test_endpoint_probe_cannot_authorize_a_failed_line(self):
        with self.assertRaisesRegex(ValueError, "Waypoint .*endpoint IK solved, path failed"):
            self.check_path("left", np.zeros(6), (0.52, 0.268, -0.15), 60)
