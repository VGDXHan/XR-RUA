"""Where obstacles come from: the sensor, and LingBot-Depth only inside outlined glass. Synthetic, no models or ROS."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import Box
from x1_rua.l1.occupancy import DynamicOccupancy
from x1_rua.l1.self_filter import robot_pixels
from x1_rua.l1.tracking import _remove_robot, obstacle_points

SPOT = np.s_[80:120, 140:180]


class LowerEdgeTests(unittest.TestCase):
    def setUp(self):
        self.arm = Box("arm", np.array([[0.6, 0., 0.4]]), np.eye(3)[None], np.array([0.04, 0.04, 0.03]), 5)
        self.distances = (np.arange(30) + 0.75) / 1000  # sample either side of the millimetre boundaries
        self.edge = self.arm.center + np.outer(self.arm.half[2] + self.distances, [0, 0, -1])

    def remaining(self, box, points, glass=False, masked=False):
        free = np.ones(len(points), bool)
        _remove_robot(points, [box], free, (np.full(len(points), masked), np.full(len(points), glass)))
        return points[free]

    def test_both_arms_expand_down_in_lift_not_link_coordinates(self):
        for side, sign in (("left", 1), ("right", -1)):
            for roll in (0, 25, 90):
                with self.subTest(side=side, roll=roll):
                    axes = Rotation.from_euler("x", sign * roll, degrees=True).as_matrix()
                    arm = replace(self.arm, name=side, center=self.arm.center + [0, sign * .2, 0], axes=axes[None])
                    bottom = arm.center - arm.half[2] * axes[:, 2]
                    if roll == 90:
                        bottom = arm.center - [0, 0, arm.half[1]]
                    edge = bottom - np.outer(self.distances, [0, 0, 1])
                    np.testing.assert_allclose(self.remaining(arm, edge), edge[27:])

    def test_sloped_returns_expand_the_layer_without_bridging_a_vertical_gap(self):
        # One sample every 1.5 mm down and 3.5 mm across, starting on the arm.
        slope = self.edge[0] + np.arange(18)[:, None] * [.0035, 0, -.0015] - [.03, 0, 0]
        self.assertEqual(len(self.remaining(self.arm, slope)), 0)
        broken = np.vstack([slope[:10], slope[12:]])
        np.testing.assert_allclose(self.remaining(self.arm, broken), slope[12:])

    def test_lower_edge_does_not_spread_across_a_level_obstacle(self):
        shelf = self.edge[16] + np.arange(1, 6)[:, None] * [.004, 0, 0]
        points = np.vstack([self.edge[:17], shelf])
        np.testing.assert_allclose(self.remaining(self.arm, points), shelf)

    def test_separate_obstacle_below_and_points_above_or_beside_remain(self):
        for masked in (False, True):
            points = np.vstack([self.edge[:4], self.edge[13:20]])
            np.testing.assert_allclose(self.remaining(self.arm, points, masked=masked), points[4:])
        for axis in np.eye(3):
            points = self.arm.center + np.outer(self.arm.half @ axis + self.distances, axis)
            np.testing.assert_allclose(self.remaining(self.arm, points), points[6:])

    def test_a_thin_obstacle_crossing_the_old_margin_cannot_start_an_extension(self):
        for masked, first in ((False, 6), (True, 12)):
            kept = self.remaining(self.arm, self.edge[3:18], masked=masked)
            np.testing.assert_allclose(kept, self.edge[first:18])

    def test_extension_excludes_glass_held_objects_body_and_non_obstacle_queries(self):
        for link, glass in ((5, True), (8, False), (-1, False)):
            kept = self.remaining(replace(self.arm, link=link), self.edge, glass)
            np.testing.assert_allclose(kept, self.edge[6:])
        free = np.ones(len(self.edge), bool)
        _remove_robot(self.edge, [self.arm], free)
        np.testing.assert_allclose(self.edge[free], self.edge[6:])


class ObstaclePointTests(unittest.TestCase):
    def setUp(self):
        self.sensor = np.zeros((240, 320), np.float32)
        self.dense = np.full((240, 320), 0.9, np.float32)
        self.sensor[::2, ::3] = 0.9
        self.glass = np.zeros((240, 320), bool)

    def voxels(self, near, boxes=()):
        """Voxels nearer than 0.8 m. The camera looks along x from the origin of lift_link."""
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        k = np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]])
        frame = Frame(np.zeros((240, 320, 3), np.uint8), 1.0, k, pose, depth=self.dense, depth_source="lingbot", sensor_depth=self.sensor)
        points, share = obstacle_points(frame, list(boxes), None, [], {}, self.glass, robot_pixels(frame, boxes))
        return sum(b.center[0][0] < near for b in DynamicOccupancy().update_frame(points, frame, (), (), share=share))

    def test_extra_padding_only_removes_sensor_returns_inside_the_robot_mask(self):
        patch = np.s_[116:124, 156:164]
        self.sensor[patch] = 0.6
        for gap_mm in (7, 9, 11, 14, 16):
            with self.subTest(gap_mm=gap_mm):
                front = 0.6 + gap_mm / 1000
                link = Box("arm", np.array([[front + 0.02, 0., 0.]]), np.eye(3)[None], np.array([0.02, 0.06, 0.06]), 5)
                self.dense[patch] = front
                self.assertEqual(self.voxels(0.8, [link]) > 0, gap_mm > 12)
                self.dense[patch] = 0.6  # a separate foreground surface in both depth maps
                self.assertGreater(self.voxels(0.8, [link]), 0)

    def test_held_body_keeps_its_original_margin(self):
        self.sensor[116:124, 156:164] = 0.6
        self.dense[116:124, 156:164] = 0.61
        body = Box("O1", np.array([[0.63, 0., 0.]]), np.eye(3)[None], np.array([0.02, 0.06, 0.06]), 8)
        self.assertGreater(self.voxels(0.8, [body]), 0)

    def test_extra_padding_preserves_sensor_points_inside_glass_outline(self):
        self.sensor[116:124, 156:164] = 0.6
        self.dense[SPOT] = 0.61
        self.glass[SPOT] = True
        link = Box("arm", np.array([[0.63, 0., 0.]]), np.eye(3)[None], np.array([0.02, 0.06, 0.06]), 5)
        self.assertGreater(self.voxels(0.8, [link]), 0)

    def test_only_continuous_returns_between_adjacent_links_are_removed(self):
        # Two faces 44 mm apart, with a strip visible between the projected edges.
        a = Box("left.A", np.array([[.62, .042, 0.]]), np.eye(3)[None], np.full(3, .02), 4)
        b = replace(a, name="left.B", center=a.center * [1, -1, 1], link=5)
        self.sensor.fill(0.)
        self.dense.fill(.6)
        self.sensor[114:126, 135:185] = .603
        self.assertEqual(self.voxels(.8, [a, b]), 0)
        for other in (replace(b, name="right.B"), replace(b, link=6), replace(b, link=8)):
            self.assertGreater(self.voxels(.8, [a, other]), 0)
        self.glass[114:126, 157:163] = True
        self.assertGreater(self.voxels(.8, [a, b]), 0)
        self.glass.fill(False)
        self.dense[:, 152:154] = 0
        self.assertGreater(self.voxels(.8, [a, b]), 0)
        self.dense.fill(.6)
        self.sensor[:, :157] = self.sensor[:, 163:] = 0
        self.assertGreater(self.voxels(.8, [a, b]), 0)
        for separation in (.007, .012, .025):
            for measured in (False, True):
                self.sensor[114:126, 135:185] = .603
                self.sensor[114:126, 157:163] = .6 - separation
                self.dense[114:126, 157:163] = .6 - separation if measured else .6
                self.assertGreater(self.voxels(.8, [a, b]), 0)

    def test_completed_depth_alone_is_no_obstacle_outside_glass(self):
        self.sensor[SPOT], self.dense[SPOT] = 0, 0.5
        self.assertEqual(self.voxels(0.8), 0)

    def test_completed_depth_counts_inside_glass(self):
        self.sensor[SPOT], self.dense[SPOT] = 0, 0.5
        self.glass[SPOT] = True
        self.assertGreater(self.voxels(0.8), 20)

    def test_sparse_sensor_surface_is_an_obstacle(self):
        self.sensor[SPOT] = 0
        self.sensor[80:120:2, 140:180:3] = 0.5
        self.assertGreater(self.voxels(0.8), 20)

    def test_readings_that_mix_a_thing_with_its_background_count_for_neither(self):
        self.glass[SPOT] = True
        self.dense[SPOT] = 0.95  # out of the counted range
        self.sensor[76:124, 136:184] = 0.7  # 4 px wider than the outline
        self.sensor[SPOT] = 0
        self.assertEqual(self.voxels(0.8), 0)
        self.sensor[50:62, 140:180] = 0.7  # farther from the outline it is a thing of its own
        self.assertGreater(self.voxels(0.8), 5)

    def test_a_speck_in_the_outlines_hides_nothing(self):
        self.sensor[SPOT] = 0.6
        before = self.voxels(0.8)
        self.glass[100:103, 160:163] = True
        self.assertEqual(self.voxels(0.8), before)

    def test_what_a_hand_holds_is_no_obstacle_to_itself(self):
        """Its real outline is wider than its model."""
        self.sensor[76:124, 136:184] = 0.6
        self.dense[SPOT] = 0.6
        self.glass[78:122, 138:182] = True
        half = np.array([0.02, 0.03, 0.03])
        body = Box("O1", np.array([[0.62, 0.0, 0.04]]), np.eye(3)[None], half, 8)
        self.assertGreater(self.voxels(0.8), 5)
        self.assertEqual(self.voxels(0.8, [body]), 0)


if __name__ == "__main__":
    unittest.main()
