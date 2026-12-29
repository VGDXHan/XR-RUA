"""Station pour recovery from the recorded divider-high joint feedback."""

import importlib.util
import unittest
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from x1_rua.l0.geometry import World, check_path, fixed_box
from x1_rua.l0.planner import Planner
from x1_rua.tasks.cocktail.poses import FLANGE_TCP, Attachment, pose


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires ./sim.sh --setup")
class PourPathTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner()
        # Final feedback and reconstructed align target, rounded to six decimals.
        self.row = np.array(
            [
                -0.740251,
                1.895181,
                -2.790796,
                0.873275,
                0.737370,
                1.660379,
                0.695,
                0.737512,
                1.374824,
                -1.456468,
                0.084204,
                -0.737511,
                -0.000021,
                0.672,
            ]
        )
        self.tool = Attachment(np.eye(4), pose([0.000028, -0.000084, 0.000009]))
        self.align = pose([0.610265, 0.081401, 0.592119])

    def test_empty_shaker_corrects_only_after_rotating_about_its_own_center(self):
        from x1_rua.tasks.cocktail.poses import pour_path

        # An elevated, angled grip makes rotation around the TCP distinguishable.
        tool = Attachment(np.eye(4), pose([0, 0, 0.012], Rotation.from_euler("y", -0.05).as_matrix()))
        pivot = tool.body_at(self.plan.fk("left", self.row[:6]))[:3, 3]
        target = pose(pivot - [0.019, 0, 0]) @ tool.body_tcp
        path = pour_path(self.plan, self.row, tool, target, drained=True)
        bodies = np.array([tool.body_at(self.plan.fk("left", q)) for q in path])
        tilted = bodies[bodies[:, 2, 2] <= 0.996]
        self.assertLess(np.linalg.norm(tilted[:, :3, 3] - pivot, axis=1).max(), 0.001)
        self.assertGreater(bodies[-1, 2, 2], 0.996)
        np.testing.assert_allclose(bodies[-1, :3, 3], pivot - [0.019, 0, 0], atol=0.001)
        self.assertLessEqual(self.plan._rate_ratio(path), 1)

    def test_out_of_position_tilt_remains_blocked(self):
        from x1_rua.tasks.cocktail.poses import pour_path

        target = self.plan.fk("left", self.row[:6])
        target[0, 3] += 0.010
        with self.assertRaisesRegex(ValueError, "倾倒前壶心偏差"):
            pour_path(self.plan, self.row, self.tool, target)

    def test_only_drained_can_correct_and_obstructed_correction_blocks_entire_move(self):
        from x1_rua.tasks.cocktail.poses import pour_path

        local = FLANGE_TCP @ np.linalg.inv(self.tool.body_tcp) @ pose([0, 0, 0.0155])
        world = World(
            table=fixed_box("table", [0.65, 0, 0.1], [0.32, 1, 0.05]),
            objects=(),
            obstacles=cKDTree(np.empty((0, 3))),
            held={
                "left": ("shaker", local, (0.074, 0.074, 0.215)),
                "right": ("cup", FLANGE_TCP, (0.066, 0.066, 0.11)),
            },
            refine_mesh=True,
            stroke=0.0975,
        )
        # Volume is not a simulation counter in the motion API. Exercise both explicit
        # geometry policies directly, without injecting any simulator fields into Motion.
        with self.assertRaisesRegex(ValueError, "余量"):
            pour_path(self.plan, self.row, self.tool, self.align, drained=False)
        corrected = pour_path(self.plan, self.row, self.tool, self.align, drained=True)
        self.assertTrue(check_path(self.plan.kin, world, self.row, {"left": corrected}).ok)
        ledge = fixed_box("ledge", [0.61, 0.106, 0.717], [0.012, 0.01, 0.002])
        occupied = replace(world, objects=(ledge,))
        pivot = self.tool.body_at(self.plan.fk("left", self.row[:6]))[:3, 3]
        arc = self.plan.cartesian("left", self.row[:6], self.align[:3, 3], np.eye(3), "line", arc=pivot)
        self.assertTrue(check_path(self.plan.kin, occupied, self.row, {"left": arc}).ok)
        check = check_path(self.plan.kin, occupied, self.row, {"left": corrected})
        self.assertFalse(check.ok)
        self.assertIn("ledge", check.reason)
