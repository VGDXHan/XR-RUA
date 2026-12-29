"""Geometry-only checks for grasp sampling, off-axis attachments and pouring."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from x1_rua.l0.grasp_optimizer import Cylinder
from x1_rua.tasks.cocktail.poses import FLANGE_TCP, Attachment, pose, pour_targets


class StationPoseTests(unittest.TestCase):
    def test_pregrasp_starts_behind_or_above_contact(self):
        shell = Cylinder((0.694, 0.274, 0.2325), 0.074, 0.125, 0.295, 0.34, 0.217, (0.025, 0.004, 0.024))
        for yaw in (0.1, 0.5, 0.9):
            for slope in (0.0, 0.5, 1.0):
                with self.subTest(yaw=yaw, slope=slope):
                    g = shell.sample([yaw, 0.6, 0.5, 0.4, slope])
                    offset = g.pregrasp - g.position
                    if slope < 1.0:
                        self.assertLess(offset[:2] @ g.approach[:2], 0)
                    else:
                        np.testing.assert_allclose(offset[:2], 0, atol=1e-12)
                        self.assertGreater(g.pregrasp[2], shell.rim)
                    if slope > 0:
                        self.assertGreater(offset[2], 0)
                    else:
                        self.assertAlmostEqual(offset[2], 0)

    def test_cylinder_angles_are_continuous_and_insertion_is_independent(self):
        shell = Cylinder((0.68, 0.28, 0.23), 0.074, 0.125, 0.295, 0.34, 0.217, (0.025, 0.004, 0.024))
        u = np.array([0.73, 0.67, 0.5, 0.4, 0.51])
        a = shell.sample(u)
        b = shell.sample(u + [0.0001, 0, 0, 0, 0])
        c = shell.sample(u + [0, 0, 0, 0, 0.2])
        self.assertGreater(np.linalg.norm(a.rotation - b.rotation), 1e-6)
        self.assertLess(np.linalg.norm(a.rotation - b.rotation), 0.01)
        np.testing.assert_allclose(a.rotation, c.rotation)
        self.assertGreater(np.linalg.norm(a.pregrasp - c.pregrasp), 0.01)
        for g in (a, b, c):
            np.testing.assert_allclose(g.rotation.T @ g.rotation, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(g.closing[2], 0)
            self.assertAlmostEqual(np.dot(g.closing, g.pregrasp - g.position), 0)
            self.assertAlmostEqual(np.linalg.det(g.rotation), 1.0)

    def test_attachment_with_elevated_grasp_and_inclined_wrist(self):
        origin = pose([0.65, 0.32, 0.217])
        body_tcp = pose([0.001, 0, 0.016], Rotation.from_euler("ZY", [0.51, 0.20]).as_matrix())
        flange = origin @ body_tcp @ np.linalg.inv(FLANGE_TCP)
        box = origin @ pose([0, 0, 0.215 / 2 - 0.092])
        tool = Attachment.from_box(origin, np.linalg.inv(flange) @ box, 0.215, 0.092)
        np.testing.assert_allclose(tool.body_tcp, body_tcp, atol=1e-12)
        np.testing.assert_allclose(
            tool.body_at(tool.above_origin(0.065)), pose([0.65, 0.32, 0.282]), atol=1e-12
        )
        np.testing.assert_allclose(tool.above_origin(0), origin @ body_tcp, atol=1e-12)

    def test_varying_wrist_keeps_jet_at_cup_center(self):
        cup = np.array([0.61, -0.075, 0.28])
        for yaw, pitch, height in ((0, 0, 0), (0.41, -0.13, 0.017), (-0.18, 0.11, -0.012)):
            tool = Attachment(
                np.eye(4), pose([0, 0, height], Rotation.from_euler("ZY", [yaw, pitch]).as_matrix())
            )
            align, tilt = pour_targets(
                tool, cup, cup_height=0.11, spout=0.127, parcel_radius=0.004, speed=0.245, gravity=9.81
            )
            body = tool.body_at(tilt)
            np.testing.assert_allclose(tool.body_at(align)[:3, 3], body[:3, 3], atol=1e-12)
            np.testing.assert_allclose(tool.body_at(align)[:3, 2], [0, 0, 1], atol=1e-12)
            axis = body[:3, 2]
            self.assertLess(axis[2], 0)
            start = body[:3, 3] + 0.127 * axis
            v = 0.245 * axis
            flight = max(np.roots([-9.81 / 2, v[2], start[2] - cup[2] - 0.055]))
            np.testing.assert_allclose((start + v * flight)[:2], cup[:2], atol=1e-10)
