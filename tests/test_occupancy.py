"""Raw-pixel support and geometric filters of the occupancy input."""

import unittest
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree

from tests.test_rua import FakeDevice
from tests.test_scene import Synthetic
from x1_rua.l0.geometry import World, arm_boxes, check_path, fixed_box
from x1_rua.l0.planner import Planner
from x1_rua.l1.occupancy import DynamicOccupancy
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import Scene
from x1_rua.l1.tracking import SceneFrame, _above_table, _remove_robot, observe


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        self.empty = np.empty((0, 3))
        self.grid = DynamicOccupancy()

    def test_count_pixels_before_decimation_and_ignore_completion(self):
        cam = Synthetic()
        cam.visible = False
        head = cam.frame("head")
        # Four pixels in one voxel. Neither row nor column intersects the display stride.
        head.depth[151:153, 181:183] = .60
        head.depth[155, 188] = .5
        plan = Planner()
        for n in (1, 2):
            fill = Mock(side_effect=AssertionError("no target needs depth completion"))
            f = observe(plan.kin, replace(head, stamp=n), np.zeros(14), {}, {}, None, fill, n,
                        occupancy=self.grid)
            self.assertIsNotNone(f.world.table)
            self.assertEqual(self.grid.counts["raw"], 5)
            self.assertEqual(self.grid.counts["current"], len(f.world.fixtures))
            self.assertTrue(f.world.fixtures)
            self.assertEqual(f.world.obstacles.n, 0)
            self.assertLess(f.xyz[:, 2].max(), .1)
            fill.assert_not_called()

    def test_fast_plane_and_self_filters_match_direct_geometry(self):
        head = Synthetic().frame("head")
        head.pose[:3, :3] = np.array([[.6, 0, .8], [0, -1, 0], [.8, 0, -.6]])
        full = head.points(np.ones_like(head.depth, bool))
        z = np.median(full[:, 2]) + .0012
        np.testing.assert_array_equal(_above_table(head, z).ravel(), full[:, 2] > z)
        boxes = arm_boxes(Planner().kin, "left", np.array([.1, .4, -.5, .2, .3, -.3]), .5)
        points = np.vstack([b.corners() for b in boxes] + [full[::10]])
        free = np.ones(len(points), bool)
        _remove_robot(points, boxes, free)
        np.testing.assert_array_equal(free, ~np.any([b.contains(points, .006) for b in boxes], axis=0))

    def test_dispatch_ignores_the_scene(self):
        """A box over the resting palm and an expired scene do not hold back a command."""
        device = FakeDevice()
        self.addCleanup(device.close)
        robot = Robot(device, "test", Event(), Mock(), Mock(), Mock())
        self.addCleanup(robot.close_scene)
        with patch.object(Scene, "workers", return_value=()):
            robot.scene()
        row = device.state()
        palm = next(b for b in arm_boxes(robot.plan.kin, "left", row[:6], row[6]) if b.name == "left.palm")
        table = fixed_box("table", [.7, 0, -.1], [.4, 1., .08])
        world = World(table, (), cKDTree(self.empty), {}, fixtures=(fixed_box("背景障碍1", palm.center[0], [.05] * 3),))
        robot.live_scene.frame = SceneFrame(2, monotonic() - 5, 1., row, None, None, {}, world)
        self.assertFalse(check_path(robot.plan.kin, world, row, {"left": row[None, :6]}).ok)
        robot.run_path({}, {"left": 1.0})
        self.assertEqual(len(device.calls), 1)
        self.assertFalse(robot.live_scene.moving)
