"""Geometry invariants of the obstacle map. No simulator, models, ROS or hardware required."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import fixed_box
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.occupancy import (
    DynamicOccupancy,
    _cells,
    depth_support,
)


class OccupancyTests(unittest.TestCase):
    def setUp(self):
        self.grid = DynamicOccupancy()
        self.frame = Frame(
            np.zeros((45, 45, 3), np.uint8),
            1.0,
            np.array([[120.0, 0, 22], [0, 120.0, 22], [0, 0, 1]]),
            np.eye(4),
            np.ones((45, 45), np.float32),
        )
        self.points = np.repeat([[0.005, 0.004, 0.50], [0.015, 0.004, 0.50], [0.025, 0.004, 0.50]], 4, axis=0)
        self.empty = np.empty((0, 3))

    def tick(self, points, depth=1.0, objects=(), attached=()):
        self.frame.stamp += 0.05
        self.frame.depth.fill(depth)
        return self.grid.update_frame(points, self.frame, objects, attached)

    def test_only_what_is_seen_now_is_an_obstacle(self):
        first = self.tick(self.points, 0.50)
        self.assertEqual(len(first), 3)
        self.assertIs(self.grid.update_frame(self.empty, self.frame, (), ()), first)  # the same exposure
        for depth in (0.3, 1.0, 0.0):  # hidden, seen through, no depth
            self.tick(self.points, 0.50)
            self.assertFalse(self.tick(self.empty, depth))

    def test_voxels_are_one_centimetre_cubes_and_never_merge(self):
        for box in self.tick(self.points, 0.5):
            np.testing.assert_allclose(box.half, 0.005)

    def test_point_threshold_is_the_same_surface_share_at_any_resolution_and_range(self):
        # 12 points for the X1 head camera at 0.8 m, a quarter of that at half the resolution or twice the range.
        for focal, z, need in ((718, 0.8, 12), (359, 0.8, 3), (718, 1.6, 3)):
            self.frame.k[:2, :2] = np.eye(2) * focal
            for n in (need - 1, need + 1):
                points = np.repeat([[0.005, 0.005, z + 0.005]], n, axis=0)
                self.assertEqual(len(_cells(points, self.frame)), n > need, (focal, z, n))

    def test_voxels_1_mm_inside_a_body_are_cleared_one_by_one(self):
        # The voxels span 0 to 10, 10 to 20 and 20 to 30 mm along x.
        turned = fixed_box("arm", [0, 0.004, 0.50], [0.04, 0.04, 0.04])
        turned = replace(turned, axes=np.array([[[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]]))
        round_ = replace(fixed_box("cup", [0, 0.005, 0.50], [0.04, 0.04, 0.10]), cylinder=True)
        faces = np.c_[np.vstack((np.eye(3), -np.eye(3))), np.full(6, -0.02)]
        hull = replace(turned, planes=faces, support=turned.corners() - turned.center[0])
        for body in (turned, round_, hull):
            for reach, left in ((0.0105, 2), (0.012, 1)):  # 0.5 and 2 mm into the second voxel
                self.setUp()
                moved = replace(body, center=body.center + [reach - 0.02, 0, 0])
                kept = self.grid.update_frame(self.points, self.frame, (), (), bodies=(moved,))
                self.assertEqual(len(kept), left, (body.name, reach))
        self.setUp()
        self.assertEqual(len(self.tick(self.points, 0.5, (replace(round_, center=round_.center - [0.006, 0, 0]),))), 1)

    def test_jump_filter_and_fresh_obstacle(self):
        d = self.frame.depth
        d[10, 10] = 0.63
        self.assertFalse(depth_support(d)[10, 10])
        self.assertTrue(depth_support(d)[3, 3])
        self.assertEqual(d[10, 10], np.float32(0.63))
        self.assertEqual(len(self.tick(self.points, 0.5)), 3)

    def test_expanded_target_volume_removes_final_voxels_without_pixel_matches(self):
        geometry = geometry_from_item({"shape": "cylinder", "size": (.06, .06, .14)})
        # The first two cells are inside the model and 10 mm beyond its wall.
        # The third is 20 mm outside, and the fourth is in an empty box corner.
        centers = np.array([[.005, .005, .505], [.045, .005, .505],
                            [.055, .005, .505], [.045, .045, .505]])
        points = np.repeat(centers, 10, axis=0)
        model = SimpleNamespace(center=centers[0], geometry=geometry, rotation=np.eye(3))
        for source in ("head", "depth", "attached"):
            model.pose = SimpleNamespace(source=source)
            self.frame.stamp += .1
            boxes = self.grid.update_frame(points, self.frame, (), (), classified=True, models=[model])
            np.testing.assert_allclose([b.center[0] for b in boxes], centers[[3, 2]])
            self.assertEqual(self.grid.counts["current"], len(boxes))
            self.assertEqual(self.grid.counts["embedded"], 2)

        # A rotated binding now covers the third cell as well. No stale hole
        # remains at the old position after the hand moves away.
        model.rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        self.frame.stamp += .1
        self.assertFalse(self.grid.update_frame(points, self.frame, (), (), classified=True, models=[model]))
        model.center = [.25, .005, .505]
        self.frame.stamp += .1
        self.assertEqual(len(self.grid.update_frame(points, self.frame, (), (), classified=True, models=[model])), 4)
