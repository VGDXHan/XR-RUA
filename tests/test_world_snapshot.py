"""Offline observations and planner inputs, no hardware or model processes."""
from dataclasses import replace
from threading import Condition, Event, Thread
from time import monotonic
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from tests.test_object_fusion import H, Z, render
from x1_rua.l0.geometry import fixed_box
from x1_rua.l1.object_fusion import ObjectFusion
from x1_rua.l1.occupancy import assign_surface
from x1_rua.l1.scene import Relations, Release
from x1_rua.l1.segment_worker import SegmentWorker
from x1_rua.l1.tracking import SceneFrame, Tracker
from x1_rua.station.scene import FindQueue, StationScene


class WorldSnapshotTests(TestCase):
    def setUp(self):
        self.rgbd, self.mask = render([.7, 0., Z], 1.)
        self.partial = self.mask.copy()
        self.partial[170:] = False  # less than half the original silhouette
        self.table = fixed_box("table", [.7, 0., Z-H/2-.04], [1., 1., .08])
        self.fusion = ObjectFusion()
        self.tracker = Tracker("容器", query="container")
        self.robot = np.zeros_like(self.mask)
        self.frame = self.exposure(1)
        self.tracker.start(self.partial, .9, self.rgbd.rgb[:, :, 0],
                           self.fusion.sample(self.frame, "容器", self.partial, .9))
        self.first = self.observe(self.tracker, 2)

    def exposure(self, seq):
        source = replace(self.rgbd, stamp=seq*.1)
        return SceneFrame(seq, monotonic(), source.stamp, np.zeros(14), None, None, {},
                          SimpleNamespace(table=self.table), exposure=source, raw=source,
                          robot_mask=self.robot, relations=Relations(0, {}, {}, {}, {}, {}))

    def observe(self, tracker, seq):
        frame = self.exposure(seq)
        points = frame.raw.points(tracker.mask)
        projection = (points, None, None, [], np.ones(len(points), bool), self.table, None, None, self.robot)
        items = {"O1": {"label": "容器", "visible": True}}
        result, _ = self.fusion(frame.raw, {"O1": tracker}, {}, items, projection, seq=seq)
        tracker.measurement = None
        return replace(frame, items=result, models={"O1": result["O1"]["model"]})

    def test_cut_mask_is_not_height_and_fresh_same_id_completes_it(self):
        first = self.first.models["O1"]
        self.assertIn("bottom", first.geometry.missing)
        self.assertIsNone(first.public()["size"])
        self.assertIsNotNone(first.public()["top"])
        same = self.observe(self.tracker, 3).models["O1"]
        self.assertEqual(first.revision, same.revision)
        match = StationScene.match_observation(self.first, "O1", [(self.mask, .9)])
        self.tracker.start(match[0], match[1], self.rgbd.rgb[:, :, 0], match[2])
        model = self.observe(self.tracker, 4).models["O1"]
        self.assertGreater(model.revision, first.revision)
        np.testing.assert_allclose(first.pose.transform, model.pose.transform, atol=.001)
        self.assertAlmostEqual(model.public()["size"][2], H, delta=.003)
        self.assertAlmostEqual(model.public()["bottom"][2], Z-H/2, delta=.003)
        self.assertEqual(model.pose.velocity, (0., 0., 0.))
        self.assertIsNone(first.public()["size"])
        self.tracker.start(self.partial, .9, self.rgbd.rgb[:, :, 0],
                           self.fusion.sample(self.exposure(5), "容器", self.partial, .9))
        hidden = self.observe(self.tracker, 6)
        self.assertEqual(hidden.models["O1"].geometry, model.geometry)
        self.assertFalse(hidden.items["O1"]["measurement_accepted"])

    def test_async_refresh_uses_next_exposure_no_cached_lookup_or_retry(self):
        scene = StationScene.__new__(StationScene)
        scene.frame, scene.cv = self.first, Condition()
        scene.aliases, scene.redirects, scene.tilts = {}, {}, {}
        scene.revision = scene.relation_version = 0
        scene.closing = lambda: False
        scene.trackers = {"O1": self.tracker}
        scene.current = Mock(side_effect=lambda after=0: scene.frame)
        vision = SimpleNamespace(segment=Mock(return_value=[(self.mask, .95)]))
        scene.robot = SimpleNamespace(vision=vision, cancel=Event(), identify=None)
        scene.finds = FindQueue(scene)
        self.addCleanup(scene.finds.worker.shutdown)

        def publish():
            with scene.cv:
                if scene.cv.wait_for(lambda: scene.revision == 1, 2):
                    scene.frame = self.observe(scene.trackers["O1"], 3)
                    scene.cv.notify_all()
        capture = Thread(target=publish)
        capture.start()
        regular = scene.find("容器", wait=False)
        request = scene.find("容器", wait=False, refresh=True)
        self.assertNotEqual(request, regular)
        out = scene.finds.result(request["find_ticket"])
        capture.join()
        self.assertTrue(out["refreshed"], out)
        self.assertEqual(out["id"], "O1")
        self.assertEqual(vision.segment.call_count, 1)
        self.assertTrue(any(call.args and call.args[0] > 0 for call in scene.current.call_args_list))
        vision.segment.return_value = []
        failed = scene.find("O1", refresh=True)
        self.assertTrue(failed["found"])
        self.assertFalse(failed["refreshed"])
        self.assertTrue(failed["refresh_reason"])
        self.assertEqual(out["geometry_version"], failed["geometry_version"])
        self.assertEqual(vision.segment.call_count, 2)

    def test_foreground_and_ambiguity_survive_point_assignment(self):
        model = self.first.models["O1"]
        local = model.measured_surface[0]
        pt = local + model.pose.transform[:3, 3]
        u, v = np.rint(self.rgbd.project(pt)).astype(int)
        index = v*self.mask.shape[1] + u
        xyz = np.array([pt, pt-[.02, 0., 0.]])
        for keys, expected in [(("O1",), [False, True]), (("O1", "O2"), [True, True])]:
            keep = np.ones(2, bool)
            assign_surface(self.rgbd, dict.fromkeys(keys, model), dict.fromkeys(keys, self.tracker),
                           self.robot, xyz, np.array([index, index]), keep, {})
            self.assertEqual(keep.tolist(), expected)

    def test_refresh_segments_during_capture_and_never_reuses_a_different_exposure(self):
        scene = StationScene.__new__(StationScene)
        scene.cv, scene.frame = Condition(), self.first
        scene.aliases, scene.redirects = {}, {}
        scene.trackers = {"O1": self.tracker}
        scene.inputs = SimpleNamespace(sam=SegmentWorker(Event()))
        self.addCleanup(scene.inputs.sam.close)
        scene.finds = FindQueue(scene)
        self.addCleanup(scene.finds.worker.shutdown)
        raw = replace(self.rgbd, stamp=2., received=monotonic())
        segment = Mock(return_value=[])
        scene.robot = SimpleNamespace(vision=SimpleNamespace(segment=segment), cancel=Event())
        scene.tracked_object = Mock(return_value={"found": True})
        device = SimpleNamespace(state=Mock(), cameras=Mock())
        device.cameras.decision_frame.return_value = ({"head": raw}, np.zeros(14))

        def publish(after):
            raw.received = after
            scene.capture_frames(device)
            # Publication is deliberately blocked until the SAM task has completed.
            scene.finds.refreshing[1].segmentation[2].result(timeout=1)
            return replace(self.first, stamp=raw.stamp, raw=raw, received=after)

        scene.current = publish
        scene.match_observation = Mock(return_value=None)
        result = scene.find("O1", refresh=True)
        self.assertFalse(result["refreshed"])
        self.assertEqual(segment.call_count, 1)
        self.assertIs(segment.call_args.args[0], raw.rgb)
        scene.match_observation.assert_called_once()
        scene.current = lambda after: replace(publish(after), stamp=3.)
        scene.match_observation.reset_mock()
        result = scene.find("O1", refresh=True)
        self.assertFalse(result["refreshed"])
        self.assertIn("曝光", result["refresh_reason"])
        scene.match_observation.assert_not_called()
        self.assertEqual(segment.call_count, 2)
        scene.current = lambda after: replace(publish(after), received=after - 1.)
        result = scene.find("O1", refresh=True)
        self.assertFalse(result["refreshed"])
        self.assertIn("已过期", result["refresh_reason"])
        scene.match_observation.assert_not_called()
        self.assertEqual(segment.call_count, 3)

    def test_released_identity_reacquires_at_the_hand_not_old_pixels(self):
        pose = np.eye(4)
        pose[:3, 3] = [.7, .16, Z]
        event = Release("O1", "left", 1, 2, .2, pose, self.first.models["O1"].geometry)
        tracker = self.tracker.after_release(event)
        moved, mask = render(pose[:3, 3], .3)
        item = tracker.update(moved, moved.rgb[:, :, 0], lambda *_: [(self.mask, .99), (mask, .8)], .3)
        self.assertTrue(item["visible"])
        np.testing.assert_array_equal(tracker.mask, mask)
        self.assertLess(abs(item["center"][1] - .16), .003)

    def test_two_held_targets_do_not_claim_the_entire_material_mask(self):
        model = self.first.models["O1"]
        model = replace(model, pose=replace(model.pose, source="attached"))
        other = model.pose.transform.copy()
        other[1, 3] -= .3
        neighbour = replace(model, id="O2", pose=replace(model.pose, transform=other))
        xyz = (model.measured_surface[:1] + model.pose.transform[:3, 3])
        u, v = np.rint(self.rgbd.project(xyz[0])).astype(int)
        pixel = np.array([v*self.mask.shape[1] + u])
        free = np.ones(1, bool)
        assign_surface(self.rgbd, {"O1": model, "O2": neighbour}, dict.fromkeys(("O1", "O2"), self.tracker),
                       self.mask, xyz, pixel, free, {})
        self.assertFalse(free[0])

    def test_visible_and_held_targets_require_support_on_the_same_ray(self):
        match = StationScene.match_observation(self.first, "O1", [(self.mask, .9)])
        self.tracker.start(match[0], match[1], self.rgbd.rgb[:, :, 0], match[2])
        item = self.observe(self.tracker, 4).models["O1"]
        held = replace(item, pose=replace(item.pose, source="attached"))
        # The surface at the middle pixel is 666 mm away. Its local origin predates refinement.
        xyz = np.array([[x, 0., Z] for x in (.646, .682, .70)])
        pixels = np.full(len(xyz), 180 * self.mask.shape[1] + 320)

        def remaining(models, mask=self.mask, frame=self.rgbd):
            keep = np.ones(len(xyz), bool)
            assign_surface(frame, models, dict.fromkeys(models, self.tracker), mask, xyz, pixels, keep, {})
            return keep.tolist()

        self.assertEqual(remaining({"O1": held}), [True, False, True])
        self.assertTrue(all(remaining({"O1": held, "O2": held})))
        self.assertTrue(all(remaining({"O1": held}, self.robot)))
        self.assertEqual(remaining({"O1": item}), [True, False, True])
        self.assertTrue(all(remaining({"O1": item}, self.robot)))
        self.assertTrue(all(remaining({"O1": item}, frame=replace(self.rgbd, depth_source="sensor"))))
        self.assertTrue(all(remaining({"O1": replace(held, pose=replace(held.pose, source="released"))})))
        partial = replace(held, geometry=replace(held.geometry, missing=("top",)))
        self.assertTrue(all(remaining({"O1": partial})))
        foreign = np.ones(len(xyz), bool)
        assign_surface(self.rgbd, {"O1": held}, {"O1": self.tracker, "other": self.tracker},
                       self.mask, xyz, pixels, foreign, {})
        self.assertTrue(foreign.all())
        self.assertTrue(all(remaining({"O1": held}, frame=replace(self.rgbd, depth=np.zeros_like(self.rgbd.depth)))))
        self.assertTrue(all(remaining({"O1": replace(held, measured_surface=held.measured_surface + .1)})))
        small = replace(item.geometry.parts[0], size=(.02, .02, H))
        narrow = replace(held, geometry=replace(item.geometry, parts=(small,)))
        self.assertTrue(all(remaining({"O1": narrow})))

    def test_edge_padding_only_claims_the_rear_return_in_the_material_outline(self):
        match = StationScene.match_observation(self.first, "O1", [(self.mask, .9)])
        self.tracker.start(match[0], match[1], self.rgbd.rgb[:, :, 0], match[2])
        model = self.observe(self.tracker, 4).models["O1"]
        # Grazing ray through the last visible pixel of the cylinder.
        u = np.flatnonzero(self.mask[180])[-1]
        ray = self.rgbd.ray((u, 180))
        surface = self.rgbd.pose[:3, 3] + self.rgbd.depth[180, u] * ray
        xyz = surface + np.array([-.02, .022, .030])[:, None] * ray
        local = xyz - model.center
        self.assertFalse(model.geometry.parts[0].contains(local, 0).any())
        pixels = np.full(3, 180 * self.mask.shape[1] + u)
        for source in ("depth", "attached"):
            current = replace(model, pose=replace(model.pose, source=source))
            keep = np.ones(3, bool)
            assign_surface(self.rgbd, {"O1": current}, {"O1": self.tracker}, self.mask, xyz, pixels, keep, {})
            self.assertEqual(keep.tolist(), [True, False, True])

    def test_segmented_cells_cover_missing_surface_samples_but_not_a_foreground_patch(self):
        match = StationScene.match_observation(self.first, "O1", [(self.mask, .9)])
        self.tracker.start(match[0], match[1], self.rgbd.rgb[:, :, 0], match[2])
        model = self.observe(self.tracker, 4).models["O1"]
        # Drop the top strip of the sparse cloud. The full image still shows it.
        measured = model.measured_surface
        lower = measured[:, 2] - model.center_offset[2] < H / 2 - .025
        model = replace(model, measured_surface=measured[lower])
        pixels = np.flatnonzero(self.mask)
        y, x = np.where(self.mask)
        patch = (abs(x - 320) < 6) & (abs(y - 180) < 6)
        depth = self.rgbd.depth.copy()
        depth.ravel()[pixels[patch]] -= .012
        frame = replace(self.rgbd, depth=depth)
        xyz = frame.points(self.mask)
        top = xyz[:, 2] > Z + H / 2 - .01
        for source in ("depth", "attached"):
            item = replace(model, pose=replace(model.pose, source=source))
            free = np.ones(len(xyz), bool)
            assign_surface(frame, {"O1": item}, {"O1": self.tracker}, self.mask, xyz, pixels, free, {})
            self.assertFalse(free[top].any())
            self.assertTrue(free[patch].all())

    def test_lifted_parts_follow_current_pose_when_the_old_view_is_hidden(self):
        match = StationScene.match_observation(self.first, "O1", [(self.mask, .9)])
        self.tracker.start(match[0], match[1], self.rgbd.rgb[:, :, 0], match[2])
        model = self.observe(self.tracker, 4).models["O1"]
        # Keep only the surface opposite the camera at pickup. The old hand
        # masks overlap the other object's new position after the lift.
        old = model.measured_surface.copy()
        old[:, 0] *= -1
        models, tracks, masks = {}, {}, {}
        depth = np.full_like(self.rgbd.depth, 1.1)
        for key, offset in (("O1", [0., -.09, .08]), ("O2", [0., .09, .02])):
            pose = model.pose.transform.copy()
            pose[:3, 3] += offset
            item = replace(model, id=key, measured_surface=old,
                           pose=replace(model.pose, transform=pose, source="attached"))
            models[key] = item
            image, masks[key] = render(item.center, 2.)
            depth = np.minimum(depth, image.depth)
        tracks["O1"] = SimpleNamespace(mask=masks["O2"])
        tracks["O2"] = SimpleNamespace(mask=masks["O1"])
        visible = masks["O1"] | masks["O2"]
        frame = replace(self.rgbd, depth=depth)
        pixels = np.flatnonzero(visible)
        points = frame.points(visible)
        for outline in (visible, masks["O1"], self.robot):
            free = np.ones(len(points), bool)
            assign_surface(frame, models, tracks, outline, points, pixels, free, {})
            self.assertFalse(free.any())

        # A closer, separate layer covering both objects still stays in the map.
        ahead = replace(frame, depth=depth - .02)
        for outline in (visible, self.robot):
            free = np.ones(len(points), bool)
            assign_surface(ahead, models, tracks, outline, ahead.points(visible), pixels, free, {})
            self.assertTrue(free.all())

    def test_delayed_flow_does_not_fill_open_boundaries(self):
        self.tracker.mask = self.mask
        self.tracker.mask_source_seq = 3
        same = self.observe(self.tracker, 5).models["O1"]
        self.assertEqual(same.revision, self.first.models["O1"].revision)
        self.assertIn("bottom", same.geometry.missing)

    def test_refresh_rejects_ambiguous_candidates(self):
        self.assertIsNone(StationScene.match_observation(self.first, "O1", [(self.mask, .9), (self.partial, .7)]))
