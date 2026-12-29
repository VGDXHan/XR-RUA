"""Physical-scene primitives with the 12:53 right-hand witness and synthetic raw depth."""

import unittest
from dataclasses import replace
from unittest.mock import Mock

import numpy as np
from scipy.spatial import cKDTree

from tests.test_scene import Synthetic
from x1_rua.l0 import aperture
from x1_rua.l0.geometry import (
    PLAN_MARGIN,
    World,
    arm_boxes,
    box_gap,
    check_path,
    fixed_box,
    mesh_separation,
)
from x1_rua.l0.grasp import Grasp, approach_path
from x1_rua.l0.planner import Planner
from x1_rua.l0.routing import _bounds
from x1_rua.l1.motion_log import record_witnesses
from x1_rua.l1.occupancy import DynamicOccupancy
from x1_rua.l1.tracking import SceneFrame, Tracker, observe
from x1_rua.l1.views import render, wireframe


class SolidSceneTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner()
        self.row = np.zeros(14)
        self.table = fixed_box("table", [.73, 0., .074], [.7, 1., .08])
        self.empty = cKDTree(np.empty((0, 3)))

    def test_mount_may_touch_only_the_target(self):
        # P4 candidate 1. The camera did not archive the entire scene.
        self.row[:6] = [-.00134182, .00325966, -.0017252, .03452396, .00247955, -.00553131]
        self.row[7:13] = [-.00172615, .00210953, -.01207924, .01621246, -.00896454, -.01087189]
        d = .090292369
        position = (.743438274, -.271940756, .159123464)
        pre = [.601629528, -.360677093, .218978552]
        g = Grasp(position, (.81480103, .50985895, -.27594045), (-.53045397, .84771374, 0.),
                  d, tuple(np.subtract(pre, position)))
        obj = replace(fixed_box("O2", [.75516135, -.26460508, position[2]], [d, d, .068]), cylinder=True)
        world = World(self.table, (obj,), self.empty, {}, refine_mesh=True)
        frame = SceneFrame(50, 0, 0, self.row, None, None, {"O2": {"shape": "cylinder"}}, world)
        route = approach_path(self.plan, frame, "right", "O2", g, lambda: False)
        self.assertIsNotNone(route.rows, route.reason)
        q = route.rows[-1]
        self.row[13] = aperture.planned_ratio(route.opening)
        mount = next(b for b in arm_boxes(self.plan.kin, "right", q, self.row[13])
                     if b.name == "right.left.mount")
        gaps = box_gap(mount, obj)
        self.assertLess(gaps[0], PLAN_MARGIN)
        mesh_separation(mount, obj, gaps)
        self.assertGreater(gaps[0], .011)
        touch = mount.center[0] + mount.axes[0] @ mount.support[0]
        blocked = replace(world, objects=(replace(obj, center=touch[None]),))
        self.assertNotIn(".mount", check_path(self.plan.kin, blocked, self.row, {"right": q[None]}, target="O2").reason)
        self.assertFalse(check_path(self.plan.kin, blocked, self.row, {"right": q[None]}).ok)

    def test_live_target_and_background_are_only_solids(self):
        camera = Synthetic()
        camera.visible = False
        head = camera.frame("head")
        head.depth[149:152, 200:203] = .60  # its centre is 1.5 mm outside the fitted cylinder
        head.depth[130:155, 240:265] = .60  # separate, supported surface
        head.depth[120, 100] = .45  # isolated return
        mask = np.zeros_like(head.depth, bool)
        mask[150, 201] = True
        item = {"visible": True, "center": (.68, .23, .2), "size": (.06, .06, .12),
                "label": "cup", "shape": "cylinder"}
        occupancy = DynamicOccupancy()
        for n in range(3):
            tracker = Tracker("cup")
            tracker.fit = Mock(return_value=item)
            f = observe(self.plan.kin, replace(head, stamp=n), self.row, {"O2": tracker}, {},
                        lambda *_: [(mask, .98)], None, n, occupancy=occupancy)
        self.assertEqual(occupancy.counts["absorbed"], {"O2": 1})
        self.assertEqual(len(f.world.objects), 1)
        self.assertTrue(f.world.objects[0].cylinder)
        self.assertFalse(f.world.edge_returns)
        self.assertEqual(f.world.collision_cloud().n, 0)
        self.assertTrue(f.world.fixtures)
        scene = Mock()
        record_witnesses(scene, f, "P4", 1, ())
        event = scene.robot.emit.call_args
        self.assertEqual(event.args[0], "plan_geometry")
        self.assertEqual(event.kwargs["targets"]["O2"]["kind"], "cylinder")
        self.assertEqual(len(event.kwargs["fixtures"]), len(f.world.fixtures))
        self.assertNotIn("cloud", event.kwargs)
        self.assertTrue(all(box.center[0, 0] > .76 for box in f.world.fixtures))
        self.assertGreater(len(wireframe(f.world.objects[0])[0]), 8)
        no_points = replace(f, xyz=None, colors=None)
        for view in ("XY", "YZ", "ISO"):
            np.testing.assert_array_equal(render(f, self.plan.kin, view), render(no_points, self.plan.kin, view))

    def test_solid_blocks_planning_and_routing_even_with_empty_cloud(self):
        q = self.row[:6]
        pos = self.plan.fk("left", q)[:3, 3]
        fixture = fixed_box("background", pos, [.12, .12, .12])
        plain = World(self.table, (), self.empty, {})
        scene = replace(plain, fixtures=(fixture,))
        args = self.plan.kin, "left", self.row
        self.assertTrue(check_path(self.plan.kin, plain, self.row, {"left": q[None]}).ok)
        hit = check_path(self.plan.kin, scene, self.row, {"left": q[None]})
        self.assertFalse(hit.ok)
        self.assertEqual(hit.pair[1], fixture.name)
        for split in (False, True):
            lo, hi = _bounds(*args, scene, pos, 0., split=split)
            self.assertTrue(((lo <= pos) & (pos <= hi)).all(1).any())

    def test_disconnected_geometry_does_not_seal_the_gap(self):
        from x1_rua.l1.occupancy import VOXEL

        frame = Synthetic().frame("head")
        patches = np.repeat([[x, y, .005] for x in (.015, .065) for y in (.015, .025, .035)], 40, axis=0)
        static = DynamicOccupancy().update_frame(patches, frame, (), ())
        self.assertEqual(len(static), 6)
        for box in static:
            self.assertFalse(box.contains(np.array([[.04, .02, 0]]), VOXEL / 2)[0])
