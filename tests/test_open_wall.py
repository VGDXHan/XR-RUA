"""Geometric checks for the open-wall fit and the two widths used at pickup."""

import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import cv2
import numpy as np

from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import fixed_box
from x1_rua.l1.object_fusion import ObjectFusion
from x1_rua.l1.tracking import target_box


class OpenWallTests(unittest.TestCase):
    def observation(self, pitch, lateral=0, contrast=250):
        c, s = np.cos(pitch), np.sin(pitch)
        pose = np.eye(4)
        pose[:3, :3] = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
        pose[:3, 3] = [0.15, 0, 0.50]
        k = np.array([[720.0, 0, 640], [0, 720.0, 360], [0, 0, 1]])
        frame = Frame(np.zeros((720, 1280, 3), np.uint8), 0.0, k, pose, depth_source="lingbot")
        angle = np.linspace(0, 2 * np.pi, 180)

        def ring(z, r):
            return np.c_[0.74 + r * np.cos(angle), lateral + r * np.sin(angle), np.full_like(angle, z)]

        def pixels(points):
            return np.rint([frame.project(p) for p in points]).astype(np.int32)

        lip = pixels(ring(0.23, 0.05))
        base = pixels(ring(0.13, 0.03))
        wall = pixels(ring(0.23, 0.042))
        mask = np.zeros(frame.rgb.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.vstack((wall, base))), 1)
        cv2.fillConvexPoly(mask, lip, 1)
        cv2.polylines(frame.rgb, [lip], True, (contrast,) * 3, 2)
        cloud = np.vstack([ring(z, 0.03 + 0.12 * (z - 0.13)) for z in np.linspace(0.13, 0.23, 35)])
        # A long tail behind the visible wall has inflated the depth extent.
        cloud = np.vstack((cloud, cloud[::8] + [0.075, 0, 0]))
        item = {
            "label": "item",
            "shape": "box",
            "visible": True,
            "center": (0.776, lateral, 0.18),
            "size": (0.15, 0.082, 0.1),
            "cloud": cloud,
        }
        table = fixed_box("table", [0.75, 0, 0.09], [1, 1, 0.08])
        return frame, SimpleNamespace(mask=mask.astype(bool)), item, table

    def test_circular_lip_corrects_box_without_using_lip_as_grasp_width(self):
        for pitch in (0.42, 0.60):
            with self.subTest(pitch=pitch):
                frame, tracker, item, table = self.observation(pitch)
                measured = ObjectFusion.fitted(frame, tracker, item, table)
                self.assertEqual(measured["shape"], "cylinder")
                np.testing.assert_allclose(measured["center"], [0.74, 0, 0.18], atol=0.005)
                np.testing.assert_allclose(measured["size"], [0.072, 0.072, 0.1], atol=0.005)
                body = target_box("O1", measured)
                self.assertTrue(body.cylinder)
                self.assertAlmostEqual(body.half[0], 0.05, delta=0.003)
                np.testing.assert_allclose(2 * body.half, measured["payload_size"])

    def test_dim_rim_off_axis_needs_wall_and_table_agreement(self):
        for pitch, lateral, bias in product((0.42, 0.60), (-0.30, 0, 0.26), (-0.005, 0, 0.005)):
            with self.subTest(pitch=pitch, lateral=lateral, bias=bias):
                frame, tracker, item, table = self.observation(pitch, lateral, contrast=40)
                item["cloud"] += [bias, 0, 0]
                measured = ObjectFusion.fitted(frame, tracker, item, table)
                self.assertEqual(measured["shape"], "cylinder")
                np.testing.assert_allclose(measured["center"], [0.74, lateral, 0.18], atol=0.005 + abs(bias))
                np.testing.assert_allclose(measured["size"], [0.072, 0.072, 0.10], atol=0.005)
                self.assertAlmostEqual(measured["rim_radius"], 0.05, delta=0.003)
                blank = replace(frame, rgb=np.full_like(frame.rgb, 128))
                self.assertIs(ObjectFusion.fitted(blank, tracker, item, table), item)
                lower = replace(table, center=table.center - [0, 0, 0.03])
                self.assertIs(ObjectFusion.fitted(frame, tracker, item, lower), item)
                behind = dict(item, cloud=item["cloud"] + [0.06, 0, 0])
                self.assertIs(ObjectFusion.fitted(frame, tracker, behind, table), behind)

    def test_outline_without_supported_rim_does_not_override_box(self):
        frame, tracker, item, table = self.observation(0.55)
        blank = replace(frame, rgb=np.zeros_like(frame.rgb))
        for invalid in (blank, replace(frame, depth_source="sensor")):
            self.assertIs(ObjectFusion.fitted(invalid, tracker, item, table), item)
