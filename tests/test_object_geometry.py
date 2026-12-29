"""Metric and visibility checks on analytic surfaces, no camera or controller."""

import unittest
from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import fixed_box
from x1_rua.l1.object_geometry import (
    ObjectGeometry,
    Primitive,
    boundary_missing,
    estimate,
    geometry_from_item,
    held_geometry,
    measure,
    support_below,
    supported_points,
)


def rings(z, radii):
    theta = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    return np.vstack([np.c_[r * np.cos(theta), r * np.sin(theta), np.full(len(theta), h)]
                      for h, r in zip(z, radii)])


class Measurement(unittest.TestCase):
    def setUp(self):
        self.center = np.array([.6, 0, .2])
        self.table = fixed_box("table", [.6, 0, .09], [1, 1, .06])
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        pose[2, 3] = self.center[2]
        mask = self.mask = np.zeros((240, 320), bool)
        mask[40:200, 130:190] = True
        self.frame = Frame(np.zeros((*mask.shape, 3), np.uint8), 1.,
                           np.array([[600., 0, 160], [0, 600., 120], [0, 0, 1.]]), pose,
                           np.where(mask, .6, .9).astype(np.float32), depth_source="lingbot")
        z = np.linspace(-.079, .079, 80)
        self.item = {"shape": "cylinder", "size": (.06, .06, .16), "center": tuple(self.center),
                     "cloud": rings(z, np.full(len(z), .03)) + self.center}

    def test_partial_silhouette_keeps_the_local_grip_and_only_closes_with_evidence(self):
        mask = self.mask.copy()
        mask[145:] = False
        for robot in [None, self.mask & ~mask]:
            g = estimate(self.item, self.frame, mask, robot, self.table)
            self.assertEqual(g.missing, ("bottom",))
            self.assertIsNone(g.support_z)
            self.assertIsNone(g.lowest_z(self.center, np.eye(3)))
            self.assertTrue(g.grasp_bands)
        g = estimate(self.item, self.frame, self.mask, None, self.table)
        self.assertFalse(g.missing)
        self.assertAlmostEqual(g.support_z, .12)
        self.assertAlmostEqual(g.lowest_z(self.center, np.eye(3)), .12)

    def test_no_table_assumption_for_a_raised_body(self):
        lower = replace(self.table, center=self.table.center - [0., 0., .05])
        g = estimate(self.item, self.frame, self.mask, None, lower)
        self.assertFalse(g.missing)
        self.assertIsNone(g.support_z)
        self.assertAlmostEqual(g.lowest_z(self.center, np.eye(3)), .12)

    def test_measured_support_must_span_the_footprint(self):
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = [.6, 0, .8]
        depth = np.full((240, 320), .68, np.float32)
        depth[:, 160:] = .63
        frame = replace(self.frame, pose=pose, depth=depth)
        xy, half = [.6, 0], np.array([.03, .03])
        self.assertAlmostEqual(support_below(frame, self.table, xy, half, .2), .12)
        depth[:] = .63
        self.assertAlmostEqual(support_below(frame, self.table, xy, half, .2), .17)
        self.assertAlmostEqual(support_below(frame, self.table, xy, half, .15), .12)

    def test_endpoint_obscured_by_nearer_depth_or_frame_limit(self):
        front = self.frame.depth.copy()
        front[:40] = .4
        self.assertIn("top", boundary_missing(replace(self.frame, depth=front), self.mask, None))
        mask = self.mask.copy()
        mask[40:200, :160] = True
        self.assertIn("width", boundary_missing(self.frame, mask, None))
        self.assertEqual(boundary_missing(replace(self.frame, depth_source="sensor"), self.mask, None),
                         ("top", "bottom", "width"))

    def test_unknown_width_has_no_certified_grasp(self):
        partial = self.mask.copy()
        partial[:, 160:] = False
        g = estimate(self.item, self.frame, partial, None, None)
        self.assertIn("width", g.missing)
        self.assertIn("grasp", g.missing)
        self.assertFalse(g.grasp_bands)

    def test_wall_changes_give_distinct_local_grips_and_enclose_the_points(self):
        z = np.linspace(-.079, .079, 80)
        cloud = rings(z, np.where(z < 0, .03, .016))
        item = dict(self.item, wall_height=.08, cloud=cloud + self.center)
        g = estimate(item, self.frame, self.mask, None, self.table)
        np.testing.assert_allclose(g.grasp_bands, [(-.08, 0., .06), (0., .08, .032)], atol=1e-9)
        for section in g.sections:
            points = cloud[(cloud[:, 2] >= section.z_min) & (cloud[:, 2] < section.z_max)]
            self.assertTrue(section.observed)
            self.assertLessEqual(np.linalg.norm(points[:, :2], axis=1).max(), section.outer_radius + 1e-9)

    def test_flat_patch_cannot_become_a_round_grasp(self):
        item = measure(self.frame, self.mask, .9)
        self.assertEqual(item["shape"], "box")
        g = estimate(item, self.frame, self.mask, None, self.table)
        self.assertEqual(g.shape, "surface")
        self.assertIn("width", g.missing)

    def test_returns_behind_a_partial_mask_do_not_become_its_outer_wall(self):
        background = self.item["cloud"][::20] + [.18, 0., 0.]
        contaminated = dict(self.item, cloud=np.vstack((self.item["cloud"], background)))
        g = estimate(contaminated, self.frame, self.mask, None, None)
        self.assertLessEqual(g.size[0], .060001)
        self.assertLess(np.max(supported_points(contaminated)[:, 0]), .64)

    def test_box_and_irregular_parts_contain_their_support(self):
        rot = Rotation.from_euler("z", 32, degrees=True).as_matrix()
        corner = np.array(list(product((-1., 1.), repeat=3)))
        side = np.linspace(-.04, .04, 31)
        uv = np.array(list(product(side, side)))
        for regular in (True, False):
            if regular:
                local = corner * [.03, .045, .06]
            else:
                local = np.c_[uv, np.sin(uv[:, 0] * 95) * .02 + np.cos(uv[:, 1] * 110) * .015]
            points = local @ rot.T
            item = dict(self.item, shape="box", cloud=points + self.center, size=tuple(np.ptp(points, axis=0)))
            g = estimate(item, self.frame, self.mask, None, None)
            self.assertEqual(g.shape, "box" if regular else "surface")
            self.assertEqual(len(g.parts) == 1, regular)
            inside = np.zeros(len(points), bool)
            for part in g.parts:
                p = (points - part.center) @ part.rotation
                inside |= (abs(p) <= np.asarray(part.size) / 2 + 1e-9).all(1)
            self.assertTrue(inside.all())
            if regular:
                np.testing.assert_allclose(sorted(g.parts[0].size), [.06, .09, .12], atol=1e-7)


class LocalGeometry(unittest.TestCase):
    def test_tilted_compound_minimum_includes_offsets_and_each_parts_rotation(self):
        rot = Rotation.from_euler("xyz", [30, 55, -32], degrees=True).as_matrix()
        small = Rotation.from_euler("z", -40, degrees=True).as_matrix()
        box = Primitive("box", (.05, .01, -.02), (.08, .03, .05), tuple(map(tuple, small)))
        ball = Primitive("sphere", (-.08, 0., .02), (.06,) * 3)
        g = ObjectGeometry("surface", (.22, .13, .12), (box, ball))
        corners = np.array(list(product((-1., 1.), repeat=3))) * np.asarray(box.size) / 2
        vertices = (box.center + corners @ small.T) @ rot.T
        bottom = min(vertices[:, 2].min(), rot[2] @ ball.center - .03)
        self.assertAlmostEqual(g.lowest_z((0., 0., .3), rot), .3 + bottom)
        sphere = replace(g, parts=(ball,))
        self.assertAlmostEqual(sphere.lowest_z((0., 0., .3), rot), .3 + rot[2] @ ball.center - .03)

    def test_current_binding_precedes_model_and_legacy_dimensions(self):
        g = geometry_from_item({"shape": "cylinder", "size": (.06, .06, .08), "wall_profile": (.02, .03)})
        world = SimpleNamespace(held={"left": ("O1", np.eye(4), g.size)}, models={}, held_shapes={})
        self.assertEqual(len(held_geometry(world, "left").parts), 1)
        world.models["O1"] = SimpleNamespace(geometry=g)
        self.assertIs(held_geometry(world, "left"), g)
        current = replace(g, revision=2)
        world.held["left"] = SimpleNamespace(geometry=current)
        self.assertIs(held_geometry(world, "left"), current)
