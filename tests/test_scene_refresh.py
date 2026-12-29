"""Offline tests of SAM handoff, reacquisition, and the 12:37 collision witnesses."""

import unittest
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tests.test_rua import FakeDevice
from tests.test_scene import Synthetic
from x1_rua.agent.context import ContextBuilder
from x1_rua.l0.geometry import (
    PLAN_MARGIN,
    World,
    arm_boxes,
    cloud_gaps,
    fixed_box,
    mesh_separation,
)
from x1_rua.l0.grasp_optimizer import Cylinder, grasp_routes
from x1_rua.l0.planner import Planner
from x1_rua.l1.motion_log import ray_occlusion, record_witnesses
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import MAX_AGE
from x1_rua.l1.segment_worker import SegmentWorker
from x1_rua.l1.tracking import SceneFrame, Tracker, observe
from x1_rua.tasks.cocktail import Cocktail


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.cam = Synthetic()
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.device.cameras = self.cam
        self.segment = Mock(side_effect=self.cam.segment)
        self.robot = Robot(self.device, "test", Event(), self.segment, Mock(), Mock())
        self.addCleanup(self.robot.close_scene)

    def test_first_decision_supplies_one_seed_per_target_and_no_timer_refresh(self):
        self.cam.decision_frame = lambda state, names=None: ({"head": self.cam.frame("head")}, state())
        builder = ContextBuilder(self.robot, Cocktail("test", self.robot), "test", {})
        builder.build(None, turn=1, variables={}, selected=("head",))
        self.assertEqual(self.segment.call_count, 2)
        generation = self.robot.scene()
        scene = self.robot.live_scene
        keys = [scene.rpc(generation, "track", label=s) for s in ("雪克壶", "透明塑料杯")]
        for key in keys:
            self.assertTrue(scene.rpc(generation, "snapshot", key, wait=3)["visible"])
        first = scene.frame.received
        with scene.cv:
            self.assertTrue(scene.cv.wait_for(lambda: scene.frame.received > first + .9, timeout=4))
        self.assertEqual(self.segment.call_count, 2)
        self.assertFalse(self.device.calls)

    def test_slow_sam_does_not_hold_capture_and_old_image_cannot_bind_a_moved_object(self):
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def slow(*args):
            entered.set()
            release.wait(4)
            return self.cam.segment(*args)

        self.segment.side_effect = slow
        generation = self.robot.scene()
        scene = self.robot.live_scene
        key = scene.rpc(generation, "track", label="cup")
        self.assertTrue(entered.wait(2))
        with scene.cv:
            self.assertTrue(scene.cv.wait_for(lambda: scene.frame and
                            scene.frame.items.get(key, {}).get("segment_pending"), timeout=2))
            self.assertTrue(scene.frame.items[key]["segment_pending"])
            seq = scene.frame.seq
        self.cam.x = 75
        with scene.cv:
            self.assertTrue(scene.cv.wait_for(lambda: scene.frame.seq >= seq + 3, timeout=2))
            self.assertFalse(scene.fresh().items[key]["visible"])
        self.segment.assert_called_once()
        release.set()
        result = scene.rpc(generation, "snapshot", key, wait=4)
        self.assertTrue(result["visible"])
        self.assertGreater(result["center"][0], .75)
        self.assertEqual(self.segment.call_count, 2)
        self.assertFalse(self.device.calls)

    def test_stalled_fit_keeps_raw_voxels_live_and_cannot_hide_a_move(self):
        gen = self.robot.scene()
        scene = self.robot.live_scene
        key = scene.rpc(gen, "track", label="cup")
        self.assertTrue(scene.rpc(gen, "snapshot", key, wait=3)["visible"])
        tracker = scene.trackers[key]
        fit = tracker.fit
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def stall(*args):
            entered.set()
            release.wait(5)
            return fit(*args)

        with patch.object(tracker, "fit", side_effect=stall):
            self.assertTrue(entered.wait(2))
            before = scene.frame
            self.cam.x = 75
            with scene.cv:
                self.assertTrue(scene.cv.wait_for(
                    lambda: scene.frame.received > before.received + MAX_AGE + .1, timeout=3))
                raw = scene.fresh()
                self.assertGreater(raw.seq, before.seq + 1)
                self.assertTrue(raw.items[key]["target_pending"])
                self.assertFalse(raw.items[key]["visible"])
                self.assertTrue(raw.world.fixtures)
                self.assertEqual(raw.world.obstacles.n, 0)
                self.assertLess(monotonic() - raw.received, MAX_AGE)
            release.set()
        self.assertFalse(self.device.calls)

    def test_tracking_moves_with_image_and_reacquires_on_occlusion(self):
        worker = SegmentWorker(Event())
        self.addCleanup(worker.close)
        tracker = Tracker("cup")
        head = self.cam.frame("head")
        pixels = head.rgb[:, :, 0] > 0
        head.rgb[pixels] = np.random.default_rng(12).integers(90, 255, (pixels.sum(), 3))
        frames = [head, replace(head, rgb=np.roll(head.rgb, 5, axis=1), depth=np.roll(head.depth, 5, axis=1))]
        seg = Mock(return_value=[(pixels, .99)])

        def capture(seq, f):
            return observe(self.robot.plan.kin, replace(f, received=seq), self.device.state(),
                           {"o": tracker}, {}, seg, None, seq, segment_worker=worker)

        capture(1, head)
        worker.future.result(timeout=2)
        self.assertTrue(capture(2, head).items["o"]["visible"])
        self.assertTrue(capture(6, frames[1]).items["o"]["visible"])
        np.testing.assert_array_equal(tracker.mask, np.roll(pixels, 5, axis=1))
        seg.assert_called_once()
        missing = replace(head, rgb=np.zeros_like(head.rgb))
        seg.return_value = []
        self.assertTrue(capture(7, missing).items["o"]["segment_pending"])
        worker.future.result(timeout=2)
        lost = capture(8, missing).items["o"]
        self.assertFalse(lost["visible"])
        self.assertNotIn("center", lost)

    def test_stopped_track_and_late_detection_do_not_leak_to_new_track(self):
        worker = SegmentWorker(Event())
        self.addCleanup(worker.close)
        head = self.cam.frame("head")
        old, new = Tracker("cup"), Tracker("cup")
        worker.begin({"o": old}, {})
        worker.request(old, "cup")
        worker.finish(head, cv2.cvtColor(head.rgb, cv2.COLOR_RGB2GRAY), 1, self.segment)
        worker.future.result(timeout=2)
        worker.begin({"o": new}, {})
        self.assertFalse(worker.ready)


class HullTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner()
        self.row = np.zeros(14)
        for i, arm, xyz, angles in (
            (0, "left", [.484, .269, .172], [0, 2, 0]),
            (7, "right", [.483, -.266, .182], [-1, 0, -1]),
        ):
            rot = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            self.row[i:i + 6] = self.plan.solve(arm, np.zeros(6), xyz, rot)

    def test_archived_left_j3_and_actual_surface_contact(self):
        goal = [.709771844, .307209092, .222473100]
        rot = Rotation.from_euler("z", np.arctan2(.159222522, .987242720)).as_matrix()
        q = self.plan.solve("left", self.row[:6], goal, rot)
        boxes = arm_boxes(self.plan.kin, "left", np.tile(q, (130, 1)), .5)
        p = np.array([.35661656, .22227245, .23449401])
        link = boxes[3]
        self.assertTrue((cloud_gaps(replace(link, planes=None), [p], True) < PLAN_MARGIN).all())
        self.assertTrue((cloud_gaps(link, [p], True) > .01).all())
        for box in boxes:
            if box.link <= 6:
                self.assertIsNotNone(box.planes)
                self.assertLessEqual((box.support @ box.planes[:, :3].T + box.planes[:, 3]).max(), 1e-10)
                point = box.center[0] + box.axes[0] @ box.support[0]
                hit = cloud_gaps(box, [point], True)
                self.assertTrue((hit < PLAN_MARGIN).all(), box.name)

    def test_cylinder_projection_keeps_a_touching_obstacle(self):
        boxes = arm_boxes(self.plan.kin, "right", np.tile(self.row[7:13], (69, 1)), .6)
        palm = next(b for b in boxes if b.name == "right.palm")
        point = palm.center[0] + palm.axes[0] @ palm.support[0]
        obj = replace(fixed_box("cup", point, [.05, .05, .12]), cylinder=True)
        for a, b in ((palm, obj), (obj, palm)):
            gaps = np.full(69, -np.inf)
            mesh_separation(a, b, gaps)
            self.assertTrue((gaps < PLAN_MARGIN).all())

    def test_archived_cloud_kept_for_both_hands_and_wide_body_uses_pad_faces(self):
        # 12:37 P3/P4: last snapshot lacked a full cloud. Keep every recorded
        # point, including the two near the shaker and all three near the right arm.
        points = np.array([
            [.35661656, .22227245, .23449401], [.51957321, -.28300701, .17715220],
            [.52388677, .26565026, .17090750], [.52452258, -.29179167, .18440717],
            [.53565111, -.29122203, .18474780], [.66965609, .30451467, .22128845],
            [.67311028, .30285108, .23167276],
        ])
        items, objects = {}, []
        for key, center, d, h in (
            ("O1", (.709771844, .307209092, .222473100), .070776967, .192),
            ("O2", (.758571412, -.266449309, .157583677), .090631152, .068),
        ):
            items[key] = {"center": center, "size": (d, d, h), "shape": "cylinder", "visible": True}
            objects.append(replace(fixed_box(key, center, items[key]["size"]), cylinder=True))
        world = World(fixed_box("table", [.73, 0, .074], [.7, 1., .08]), tuple(objects),
                      cKDTree(points), {}, refine_mesh=True)
        frame = SceneFrame(29, 0, 0, self.row, points, None, items, world)
        self.assertEqual(Cylinder.observed(items["O1"]).contact_offset, 0)
        self.assertGreater(Cylinder.observed(items["O2"]).contact_offset, .006)
        for arm, key in (("left", "O1"), ("right", "O2")):
            routes = grasp_routes(self.plan, frame, arm, key, lambda: False)
            self.assertIsNotNone(routes[0].rows, routes[0].reason)
            self.assertGreaterEqual(routes[0].clearance, PLAN_MARGIN)
            if arm == "right":
                self.assertTrue(routes[0].lift_clear)
                grasp = routes[0].grasp
                delta = np.subtract(grasp.position, items[key]["center"])
                self.assertAlmostEqual(delta @ grasp.closing, 0.)
                self.assertAlmostEqual(grasp.width, items[key]["size"][0])
        self.assertEqual(world.obstacles.n, 7)

    def test_ray_witness_is_diagnostic_only(self):
        boxes = arm_boxes(self.plan.kin, "right", self.row[7:13], 0)
        origin = np.array([.202, 0., .511])
        point = (.51957321, -.28300701, .17715220)
        hit = ray_occlusion(boxes, origin, point)
        self.assertEqual(hit["link"], "right.right.pad")
        self.assertGreater(hit["behind_mm"], 10)
        self.assertIsNone(ray_occlusion(boxes, origin, (.52452258, -.29179167, .18440717)))
        frame = Mock(row=self.row, depth_origin=origin, seq=29)
        frame.world.edge_returns = {}
        scene = Mock()
        scene.robot.plan = self.plan
        route = Mock()
        route.collision.point = point
        route.collision.pair = ("right.J3", "环境点云")
        record_witnesses(scene, frame, "P4", 1, [route, route])
        samples = scene.robot.emit.call_args.kwargs["samples"]
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["occlusion"], hit)
        self.assertEqual(route.collision.point, point)
