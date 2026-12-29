"""Offline scene regressions. Keep simulated inference waits independent of camera timestamps."""

import time
import unittest
from dataclasses import replace
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np

from tests.test_rua import FakeDevice
from tests.test_scene import Synthetic
from x1_rua.l1.depth import predicted
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import MAX_AGE, Scene
from x1_rua.l1.services import VisionServices
from x1_rua.l1.vision import Vision


class LiveDepthTests(unittest.TestCase):
    def setUp(self):
        self.cam = Synthetic()
        self.source = self.cam.frame("head")
        self.mask = self.source.rgb[:, :, 0] > 0
        depth = self.source.depth.copy()
        depth[130:160, 160:200] = 0
        self.sparse = replace(self.source, depth=depth)
        self.fill = Mock(return_value=self.source.depth)

    def test_prediction_replaces_valid_sensor_values_and_preserves_missing(self):
        frame = replace(self.source, depth_source="sensor")
        depth = frame.depth.copy()
        depth[166, 180] = 0.48
        depth[165, 180] = np.nan
        predicted_frame = predicted(frame, lambda _: depth)
        self.assertEqual(predicted_frame.received, frame.received)
        self.assertEqual(predicted_frame.stamp, frame.stamp)
        self.assertEqual(predicted_frame.depth_source, "lingbot")
        self.assertAlmostEqual(predicted_frame.depth[166, 180], 0.48)
        self.assertEqual(predicted_frame.depth[165, 180], 0)
        self.assertGreater(frame.depth[165, 180], 0)
        with self.assertRaisesRegex(ValueError, "传感器"):
            frame.points(self.mask)
        self.assertIs(predicted(predicted_frame, None), predicted_frame)

    def test_no_valid_prediction_no_geometry(self):
        for output in (np.zeros_like(self.source.depth), np.ones((3, 2)), None):
            with self.assertRaises(ValueError):
                predicted(self.source, Mock(return_value=output))
        with self.assertRaisesRegex(RuntimeError, "offline"):
            predicted(self.source, Mock(side_effect=RuntimeError("offline")))

    def test_explicit_measurement_uses_one_prediction_per_exposure(self):
        vision = Vision(self.cam, self.cam.segment, Mock())
        vision.completion = self.fill
        self.sparse.depth[166, 180] = 0.1
        frame = vision._depth(self.sparse)
        self.assertIs(frame, vision._depth(self.sparse))
        self.assertGreater(frame.depth[166, 180], 0.5)
        self.assertEqual(frame.depth[137, 180], self.source.depth[137, 180])
        self.fill.assert_called_once()
        self.assertEqual(self.sparse.depth[137, 180], 0)

    def test_stale_frame_does_not_become_fresh_after_inference(self):
        device = FakeDevice()
        self.addCleanup(device.close)
        robot = Robot(device, "offline", Event(), self.cam.segment, Mock(), Mock())
        self.addCleanup(robot.close_scene)
        with patch.object(Scene, "workers", return_value=()):
            robot.scene()
        scene = robot.live_scene
        frame = replace(self.sparse, received=time.monotonic() - 2 * MAX_AGE)
        scene.frame = scene.observe(
            robot.plan.kin, frame, device.state(), {}, {}, self.cam.segment, self.fill, 1
        )
        with self.assertRaisesRegex(ValueError, "过期"):
            scene.fresh()
        self.assertFalse(device.calls)

    def test_foreground_not_removed_by_link_projection(self):
        from x1_rua.l0.geometry import fixed_box
        from x1_rua.l1.self_filter import robot_pixels

        box = replace(fixed_box("link", [0.68, 0.23, 0.2], [0.1, 0.1, 0.06]), link=2)
        frame = replace(self.source, depth=np.full_like(self.source.depth, 0.65))
        frame.depth[150, 180] = 0.4
        mask = robot_pixels(frame, [box])
        self.assertFalse(mask[150, 180])
        self.assertTrue(mask[150, 181])
        self.assertFalse(mask[0, 0])

    def test_link_margin_follows_the_error_of_the_exposure(self):
        from x1_rua.l0.geometry import fixed_box
        from x1_rua.l1.self_filter import MAX_MARGIN_M, expected_depth, robot_pixels

        box = replace(fixed_box("left.J4", [0.68, 0.23, 0.2], [0.1, 0.1, 0.06]), link=4)
        true = expected_depth(self.source, [box], 1)[0]
        seen = np.isfinite(true)
        inner = np.zeros_like(seen)
        y, x = (int(np.median(v)) for v in np.nonzero(seen))
        inner[y - 3:y + 4, x - 3:x + 4] = True
        inner &= seen

        def covered(offset, block=None):
            depth = np.where(seen, true - offset, 1.5)
            if block:
                depth[inner] = true[inner] - block
            return robot_pixels(replace(self.source, depth=depth.astype(np.float32)), [box])[inner]

        # A biased prediction of the whole link is still the link, up to a fixed limit.
        self.assertTrue(covered(0.020).all())
        self.assertFalse(covered(MAX_MARGIN_M + 0.02).any())
        # A small body in front of an accurate link is kept, and does not widen the margin.
        self.assertFalse(covered(0.0, block=0.020).any())

    def test_halo_keeps_background_beside_link_and_ignores_closer_links(self):
        from x1_rua.l0.geometry import fixed_box
        from x1_rua.l1.self_filter import expected_depth, robot_pixels

        far_box = replace(fixed_box("left.J6", [0.68, 0.23, 0.2], [0.06, 0.06, 0.06]), link=6)
        # Put a second link close to the camera off to the side; it must not inflate the distant link's halo.
        near_pos = self.source.pose[:3, 3] + self.source.pose[:3, :3] @ np.array([-0.08, 0.0, 0.24])
        near_box = replace(fixed_box("left.J2", near_pos, [0.04, 0.04, 0.04]), link=2)
        true = expected_depth(self.source, [far_box], 1)[0]
        seen = np.isfinite(true)
        ys, xs = np.nonzero(seen)
        y_mid = int(np.median(ys))
        x_edge = int(xs[ys == y_mid].max())
        link_z = float(np.median(true[seen]))
        depth = np.full_like(self.source.depth, 1.5, dtype=np.float32)
        depth[seen] = true[seen]
        # Background surface right beside the link edge, farther behind it: must stay visible.
        depth[y_mid, x_edge + 2] = link_z + 0.12
        # Shifted robot edge within 6 mm laterally and at the link's own depth: must be masked.
        depth[y_mid, x_edge + 1] = link_z
        # Same-depth obstacle beyond the distant link's 6 mm halo: must not be swallowed by near_box.
        depth[y_mid, x_edge + 10] = link_z
        mask = robot_pixels(replace(self.source, depth=depth), [far_box, near_box])
        self.assertTrue(mask[y_mid, x_edge + 1])
        self.assertFalse(mask[y_mid, x_edge + 2])
        self.assertFalse(mask[y_mid, x_edge + 10])

    def test_internal_robot_seam_is_masked_while_foreground_and_background_stay(self):
        from x1_rua.l0.geometry import fixed_box
        from x1_rua.l1.self_filter import expected_depth, robot_pixels

        # Two overlapping robot links: front_box sits 60 mm nearer than back_box (like J4 over palm).
        back_pos = self.source.pose[:3, 3] + self.source.pose[:3, :3] @ np.array([0.02, 0.0, 0.36])
        front_pos = self.source.pose[:3, 3] + self.source.pose[:3, :3] @ np.array([-0.02, 0.0, 0.30])
        back_box = replace(fixed_box("right.palm", back_pos, [0.08, 0.06, 0.04]), link=6)
        front_box = replace(fixed_box("right.J4", front_pos, [0.06, 0.06, 0.04]), link=4)
        true_both, owner_both = expected_depth(self.source, [back_box, front_box], 1)
        back_only = owner_both == 0
        front_only = owner_both == 1
        ys, xs = np.nonzero(front_only)
        y_mid = int(np.median(ys))
        front_right = int(xs[ys == y_mid].max())
        back_xs = np.nonzero(back_only[y_mid])[0]
        back_right = int(back_xs.max())
        depth = np.where(np.isfinite(true_both), true_both, 1.5).astype(np.float32)
        # Seam pixel on back_box just 3 px from front_box pulled nearer by depth blend: must be masked.
        seam_x = front_right + 3
        self.assertTrue(back_only[y_mid, seam_x])
        depth[y_mid, seam_x] = float(true_both[y_mid, seam_x]) - 0.015
        # True foreground obstacle far from the seam (> 6 mm from front_box) 50 mm ahead of back_box: kept.
        fg_x = min(back_right - 4, front_right + 20)
        self.assertTrue(back_only[y_mid, fg_x])
        depth[y_mid, fg_x] = float(true_both[y_mid, fg_x]) - 0.050
        # Background object 3 px outside back_box silhouette and 120 mm behind it: kept.
        bg_x = back_right + 3
        depth[y_mid, bg_x] = float(true_both[y_mid, back_right]) + 0.120
        mask = robot_pixels(replace(self.source, depth=depth), [back_box, front_box])
        self.assertTrue(mask[y_mid, seam_x])
        self.assertFalse(mask[y_mid, fg_x])
        self.assertFalse(mask[y_mid, bg_x])

    def test_model_locks_are_independent(self):
        services = VisionServices()
        ready, release, done = Event(), Event(), Event()
        services.completer = lambda _: (ready.set(), release.wait(3))
        services.segmenter = Mock()
        dense = Thread(target=services.dense, args=(self.sparse,))
        segment = Thread(target=lambda: (services.segment(), done.set()))
        dense.start()
        try:
            self.assertTrue(ready.wait(1))
            segment.start()
            self.assertTrue(done.wait(1))
        finally:
            release.set()
            dense.join()
            if segment.ident:
                segment.join()
