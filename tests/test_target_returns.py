"""Real scene path, synthetic masks and the 12:02 recorded collision witness. No SDK."""
import unittest
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tests.test_rua import FakeDevice
from tests.test_scene import Synthetic
from x1_rua import native
from x1_rua.agent.context import ContextBuilder
from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import (
    PLAN_MARGIN,
    Check,
    arm_boxes,
    cloud_gaps,
    fixed_box,
)
from x1_rua.l0.grasp_optimizer import grasp_routes
from x1_rua.l0.planner import Planner
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import MAX_AGE, Scene
from x1_rua.l1.tracking import Tracker, observe
from x1_rua.tasks.cocktail import Cocktail


class TargetReturnsTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner()
        self.row = np.zeros(14)
        self.center = np.array([.709360533, .307020982, .221761629])
        self.d = .071205558
        self.point = np.array([.711707938, .344146144, .247417851])
        # The run did not archive raw depth or a matching mask. Put the measured
        # XYZ at (3,3) in a test frame and explicitly vary pixel ownership.
        pose = np.diag([1., -1., -1., 1.])
        pose[:3, 3] = self.point + [0, 0, .5]
        k = np.array([[1500., 0, 3], [0, 1500., 3], [0, 0, 1.]])
        depth = np.zeros((36, 36), np.float32)
        depth[3, 3] = .5
        self.frame = Frame(np.zeros((*depth.shape, 3), np.uint8), 1, k, pose, depth, monotonic())
        self.mask = depth > 0
        self.item = {"label": "cup", "visible": True, "shape": "cylinder",
                     "center": tuple(self.center), "size": (self.d, self.d, .192)}
        self.tracker = Tracker("cup")
        self.tracker.fit = Mock(return_value=self.item)

    def capture(self, **kwargs):
        return observe(self.plan.kin, self.frame, self.row, {"O1": self.tracker}, {},
                       lambda *_: [(self.mask, .97)], None, 1, **kwargs)

    def test_only_matching_pads_may_touch_the_edge(self):
        f = self.capture()
        self.assertNotIn("mask", f.items["O1"])
        self.assertEqual(f.world.obstacles.n, 0)
        np.testing.assert_allclose(f.world.edge_returns["O1"], [self.point])
        self.assertEqual(f.world.collision_cloud("O1").n, 0)
        self.assertEqual(f.world.collision_cloud("O2").n, 1)
        self.assertEqual(f.world.collision_cloud().n, 1)
        # Isolate the returned point from the fitted body for part-specific checks.
        table = fixed_box("table", [.7, 0, 0], [.7, 1., .08])
        world = replace(f.world, objects=(), table=table)
        for name, target, ok in (("left.left.pad", "O1", True), ("left.left.pad", "O2", False),
                                 ("left.left.pad", None, False), ("left.left.mount", "O1", True), ("left.left.mount", "O2", False),
                                 ("left.palm", "O1", False)):
            b = replace(fixed_box(name, self.point, [.005]*3), link=7)
            with self.subTest(name=name, target=target):
                result = Check(*native.robot().check_boxes(world.native, [b], [], ["left"], {"left": target}))
                self.assertEqual(result.ok, ok)
        self.assertEqual(replace(world, held={"left": ("O1", np.eye(4), self.item["size"])}).collision_cloud().n, 0)

    def test_same_voxel_neighbour_and_outlying_depth_survive(self):
        # The unmasked point is one millimetre away in the same 5 mm cell.
        self.frame.depth[3, 6] = .5
        self.frame.depth[3, 9] = .25
        self.mask[3, 9] = True
        f = self.capture()
        cloud = f.world.collision_cloud("O1").data
        self.assertEqual(len(cloud), 2)
        np.testing.assert_allclose(cloud[cloud[:, 2].argmin()], self.point + [.001, 0, 0])
        self.assertEqual(len(f.world.edge_returns["O1"]), 1)
        self.assertEqual(len(f.xyz), 3)
        self.assertEqual(f.world.collision_cloud().n, 3)

    def test_corner_shortcut_and_ambiguous_masks_do_not_hide_points(self):
        self.tracker.fit.return_value = dict(self.item, center=tuple(self.point - [.033, .033, 0]))
        self.assertEqual(self.capture().world.obstacles.n, 1)
        self.tracker.fit.return_value = self.item
        peer = Tracker("cup")
        peer.fit = Mock(return_value=self.item)
        f = observe(self.plan.kin, self.frame, self.row, {"O1": self.tracker, "O2": peer},
                    {}, lambda *_: [(self.mask, .97)], None, 2)
        self.assertEqual(f.world.obstacles.n, 1)
        self.assertFalse(f.world.edge_returns)

    def test_current_flow_mask_only_and_no_reuse_after_lost_track(self):
        self.capture()
        other = np.roll(self.mask, 1, axis=1)
        with patch.object(self.tracker, "_propagate", return_value=other):
            self.assertEqual(self.capture().world.obstacles.n, 1)
        with patch.object(self.tracker, "_propagate", return_value=None):
            f = self.capture()
            self.assertFalse(f.items["O1"]["visible"])
            self.assertEqual(f.world.obstacles.n, 1)
            self.assertFalse(f.world.edge_returns)

    def test_unmasked_archived_point_is_rechecked_against_the_finger_hull(self):
        # P3 candidate 4. Reproduce the old diagonal projection and check the
        # stronger separating plane, even when this point has no pixel owner.
        q = self.plan.solve("left", self.row[:6], self.center, np.eye(3))
        # Preserve the historical physical gap even if command calibration changes.
        b = next(b for b in arm_boxes(self.plan.kin, "left", q, 0., gap_m=.0812506667)
                 if b.name == "left.left.pad")
        tree = cKDTree([self.point])
        self.assertAlmostEqual(cloud_gaps(replace(b, planes=None), tree.data, True)[0], .0035, places=5)
        self.assertGreater(cloud_gaps(b, tree.data, True)[0], .010)
        on_mesh = b.center[0] + b.axes[0] @ b.surface[b.surface[:, 0].argmax()]
        self.assertLess(cloud_gaps(b, [on_mesh], True)[0], PLAN_MARGIN)

    def test_surface_tolerance_is_geometric_and_can_be_disabled(self):
        for offset, expected in ((.00599, 0), (.00601, 1)):
            center = self.point - [self.d / 2 + offset, 0, 0]
            self.tracker.fit.return_value = dict(self.item, center=tuple(center))
            self.assertEqual(self.capture().world.obstacles.n, expected)
            self.assertEqual(self.capture(mask_margin=0.).world.obstacles.n, 1)

    def test_archived_witness_ownership_changes_lift_preview(self):
        # Approximate arm seeds, table and vessel height. The second point is
        # the P3 J5 witness. Only the first point's pixel ownership changes.
        for i, arm, xyz, angles in (
            (0, "left", [.484, .270, .172], [0, 2, 0]),
            (7, "right", [.483, -.266, .183], [-1, 0, -1]),
        ):
            rot = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            self.row[i:i + 6] = self.plan.solve(arm, np.zeros(6), xyz, rot)
        self.item["size"] = (self.d, self.d, .19215)
        for owned in (False, True):
            self.tracker = Tracker("cup")
            self.tracker.fit = Mock(return_value=self.item)
            self.mask[3, 3] = owned
            self.mask[4, 4] = True
            f = self.capture()
            cup = fixed_box("O2", [.76, -.267, .157], [.092, .092, .069])
            pts = np.vstack((f.world.obstacles.data, [.519994395, .267073552, .170525537]))
            world = replace(f.world, table=fixed_box("table", [.73, 0, .08], [.7, 1, .08]),
                            objects=(*f.world.objects, cup), obstacles=cKDTree(pts))
            routes = grasp_routes(self.plan, replace(f, world=world), "left", "O1", lambda: False)
            self.assertIsNotNone(routes[0].rows)
            self.assertEqual(routes[0].lift_clear, owned)
            self.assertEqual(world.collision_cloud().n, 2)
            self.assertEqual(world.collision_cloud("O1").n, 1 if owned else 2)


class LateSceneTests(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.cam = self.device.cameras = Synthetic()
        self.segment = Mock(side_effect=self.cam.segment)
        self.robot = Robot(self.device, "test", Event(), self.segment, Mock(), Mock())
        self.addCleanup(self.robot.close_scene)
        self.robot.emit = Mock()
        with patch.object(Scene, "workers", return_value=()):
            self.robot.scene()
        self.scene = self.robot.live_scene
        self.tracker = Tracker("cup")
        self.scene.trackers = {"O1": self.tracker}

    def capture(self, head, seq):
        frame = self.scene.observe(self.robot.plan.kin, head, self.device.state(),
                                   self.scene.trackers, {}, self.segment, lambda f: f.depth, seq)
        self.scene.frame = frame
        return frame

    def test_late_segmentation_attempts_flow_on_new_frame_without_refreshing_old_timestamp(self):
        head = replace(self.cam.frame("head"), received=monotonic() - 2 * MAX_AGE)
        old = self.capture(head, 1)
        self.assertEqual(old.received, head.received)
        with self.assertRaisesRegex(ValueError, "过期"):
            self.scene.fresh()
        self.assertTrue(self.robot.emit.call_args.kwargs["late"])
        self.assertIn("completion", self.robot.emit.call_args.kwargs["timing_ms"])
        with patch.object(self.tracker, "_propagate", return_value=self.tracker.mask):
            fresh = self.capture(self.cam.frame("head"), 2)
        self.assertIs(self.scene.fresh(), fresh)
        self.segment.assert_called_once()
        with patch.object(self.tracker, "_propagate", return_value=self.tracker.mask):
            self.capture(self.cam.frame("head"), 3)
        self.segment.assert_called_once()

    def test_stale_fallback_does_not_queue_duplicate_segmentation(self):
        self.cam.decision_frame = lambda state, names: ({"head": self.cam.frame("head")}, state())
        builder = ContextBuilder(self.robot, Cocktail("test", self.robot), "test", {})
        request = builder.build(None, turn=3, variables={}, selected=("head",))
        self.assertIsNone(request.scene_frame)
        self.assertIn("备用画面", request.block)
        self.assertIn("head", request.state_views)
        self.segment.assert_not_called()
        self.assertFalse(self.device.calls)
