"""No robot connection. Test calibrated finger geometry and multi-stage submissions."""

import unittest
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

from rua_harness.kernel.host import CallFailed
from scipy.spatial import cKDTree

from tests.test_rua import FakeDevice
from tests.test_scene import Synthetic
from x1_rua.demo import example
from x1_rua.l0 import aperture
from x1_rua.l0.geometry import arm_boxes, fixed_box
from x1_rua.l0.grasp import approach_path, candidates
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import Job, Scene


class OpeningTests(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.device.initial[[6, 13]] = 0.003
        self.device.cameras = Synthetic()
        self.robot = Robot(self.device, "offline", Event(), self.device.cameras.segment, Mock(), Mock())
        self.addCleanup(self.robot.close_scene)

    def test_shared_calibration_and_finger_faces(self):
        self.assertEqual(aperture.command_for(.0615), .375)
        self.assertEqual(aperture.command_for(.08), .5)
        self.assertEqual(aperture.command_for(.095), .625)
        self.assertEqual(aperture.command_for(.11), .75)
        self.assertEqual(aperture.available(1.), .11)
        self.assertAlmostEqual(aperture.width(.375, command=True), .0615)
        self.assertAlmostEqual(aperture.width(.625, command=True), .095)
        self.assertEqual(aperture.width(0), 0)
        self.assertIsNone(aperture.measured_width(0))
        self.assertIsNone(aperture.measured_width(1))
        for command, ratio, actual in aperture.POINTS:
            self.device.initial[[6, 13]] = ratio
            self.assertAlmostEqual(aperture.width(command, command=True), actual)
            self.assertAlmostEqual(aperture.planned_ratio(command), ratio)
            for arm in ("left", "right"):
                status = self.robot.state()[arm]
                self.assertAlmostEqual(status.width_m, actual)
                self.assertEqual(self.robot.grip_result(arm, command, 1, status).width_m, status.width_m)
                boxes = arm_boxes(self.robot.plan.kin, arm, status.joints, ratio)
                left, right = [box for box in boxes if box.name.endswith(".pad")]
                gap = (left.center[0] - right.center[0]) @ left.axes[0, :, 1] - left.half[1] - right.half[1]
                self.assertAlmostEqual(gap, status.width_m)

    def test_both_segments_round_trip_without_skipping_a_command_tick(self):
        for tick in range(250, 751):
            command = tick / 1000
            gap = aperture.width(command, command=True)
            self.assertEqual(aperture.command_for(gap), command)
            self.assertAlmostEqual(aperture.measured_width(aperture.planned_ratio(command)), gap)
        self.assertEqual(aperture.command_for(.109, extra=.002), .75)

    def test_right_cup_p4_opening_with_latest_shared_calibration(self):
        # 12:17, O2. This only tests aperture, independently of reachability.
        required = .08979059890206761 + aperture.GRASP_MARGIN
        command = aperture.command_for(required, extra=.002)
        self.assertEqual(command, .665)
        self.assertAlmostEqual(aperture.width(command, command=True), .0998)
        self.device.initial[13] = aperture.planned_ratio(command)
        self.assertAlmostEqual(self.robot.state()["right"].width_m, .0998)
        self.assertFalse(self.device.calls)

    def test_live_capture_confirms_opening_before_approach(self):
        gen = self.robot.scene()
        scene = self.robot.live_scene
        obj = scene.rpc(gen, "track", label="cup")
        key = scene.rpc(gen, "plan", obj, arm="left", approach=(1, 0, 0))
        plan = scene.rpc(gen, "snapshot", key, wait=4)
        self.assertTrue(plan["feasible"], plan)
        self.assertFalse(self.device.calls)
        result = scene.execute(key, plan["version"])
        self.assertFalse(result["closed"])
        self.assertEqual(result["opening"], plan["candidates"][0]["opening"])
        (paths, grips), (approach, final) = self.device.calls
        self.assertFalse(paths)
        self.assertEqual(grips, {"left": result["opening"]})
        self.assertEqual(set(approach), {"left"})
        self.assertFalse(final)
        with self.assertRaisesRegex(ValueError, "失效"):
            scene.execute(key, plan["version"])

    def test_archived_pose_still_requires_collision_clearance(self):
        # 10:46 session, recorded left joints and fitted vessel. Synthetic table,
        # no background cloud. Never interpret this as a replay of the whole scene.
        frame, _, _, _ = example()
        frame.row[:7] = (-.00134182, .00325966, -.0017252, .03414249, .01926422, -.00591278, .00311658)
        item = dict(frame.items["O1"], center=(.711327, .308655, .222535), size=(.071987, .071987, .191905))
        obj = fixed_box("O1", item["center"], item["size"])
        frame = replace(frame, items={"O1": item}, world=replace(frame.world, objects=(obj,)))
        grasp = candidates(item)[0]
        route = approach_path(self.robot.plan, frame, "left", "O1", grasp, lambda: False)
        self.assertIsNotNone(route.rows, route.reason)
        self.assertEqual(route.opening, .517)
        palm = next(b for b in arm_boxes(self.robot.plan.kin, "left", frame.row[:6], frame.row[6])
                    if b.name == "left.palm")
        obstacle = fixed_box("fixture", palm.center[0], (.01, .01, .01))
        blocked = replace(frame, world=replace(frame.world, objects=(obj, obstacle)))
        route = approach_path(self.robot.plan, blocked, "left", "O1", grasp, lambda: False)
        self.assertIsNone(route.rows)
        self.assertIn("fixture", route.reason)
        job = Job("O1", "left", {}, 1, blocked, (route,), route.reason)
        self.assertEqual(job.result()["candidates"][0]["collision_point_m"], route.collision.point)
        self.assertFalse(self.device.calls)

    def test_preexisting_width_is_preserved(self):
        frame, _, _, _ = example()
        frame.row[6] = .70
        grasp = candidates(frame.items["O1"])[0]
        route = approach_path(self.robot.plan, frame, "left", "O1", grasp, lambda: False)
        self.assertIsNotNone(route.rows, route.reason)
        self.assertIsNone(route.opening)
        self.assertIsNone(route.open_at)
        self.assertEqual(frame.row[6], .70)

    def fixture(self, *, obstacle=False):
        frame, _, _, _ = example()
        item = dict(frame.items["O2"], center=(0.68, -0.25, 0.205), size=(0.066, 0.066, 0.22))
        obj = fixed_box("O2", item["center"], item["size"])
        world = replace(frame.world, objects=(frame.world.objects[0], obj))
        if obstacle:
            pose = self.robot.pose("left", self.device.state())
            point = pose[:3, 3] + pose[:3, :3] @ [0, .074, 0]
            world = replace(world, obstacles=cKDTree([point]))
        frame = replace(frame, row=self.device.state(), world=world, items=frame.items | {"O2": item})
        with patch.object(Scene, "workers", return_value=()):
            self.robot.scene()
        scene = self.robot.live_scene
        scene.trackers = dict.fromkeys(frame.items)
        for arm, key in (("left", "O1"), ("right", "O2")):
            grasp = candidates(frame.items[key])[0]
            route = approach_path(self.robot.plan, frame, arm, key, grasp, lambda: False)
            self.assertIsNotNone(route.rows, route.reason)
            scene.jobs[arm] = Job(key, arm, {}, 1, frame, (route,), "")

        def refresh():
            scene.frame = replace(frame, received=monotonic(), row=self.device.state())

        scene.await_observation = Mock(side_effect=refresh)
        refresh()
        return scene

    def test_pair_trial_and_pregrasp_opening(self):
        scene = self.fixture(obstacle=True)
        self.assertGreater(scene.jobs["left"].routes[0].open_at, 0)
        self.assertEqual(scene.jobs["right"].routes[0].open_at, 0)
        args = (("left", 1), ("right", 1))
        trial = scene.execute_pair(*args)
        self.assertTrue(trial["feasible"], trial)
        self.assertFalse(self.device.calls)
        result = scene.execute_pair(*args, dry_run=False)
        pre, opened, approach = self.device.calls
        self.assertEqual(set(pre[0]), {"left"})
        self.assertFalse(pre[1])
        self.assertEqual(opened, ({}, trial["openings"]))
        self.assertEqual(set(opened[1]), {"left", "right"})
        self.assertFalse(approach[1])
        self.assertEqual(len(approach[0]["left"]), len(approach[0]["right"]))
        for side in result:
            self.assertFalse(result[side]["closed"])
            self.assertLess(result[side]["err_mm"], 8)

    def test_wide_target_refused_and_sim_stroke_preserved(self):
        scene = self.fixture()
        frame = scene.frame
        grasp = replace(scene.jobs["left"].routes[0].grasp, width=.103)
        route = approach_path(self.robot.plan, frame, "left", "O1", grasp, lambda: False)
        self.assertIsNone(route.rows)
        self.assertIn("111.0 mm", route.reason)
        self.assertIn("110 mm", route.reason)
        sim = replace(frame, world=replace(frame.world, stroke=0.0975))
        route = approach_path(self.robot.plan, sim, "left", "O1", replace(grasp, width=.066), lambda: False)
        self.assertIsNone(route.rows)
        self.assertIn("实测开度不足", route.reason)
        self.assertFalse(self.device.calls)

    def test_stalled_opening_does_not_move_arm(self):
        scene = self.fixture()
        self.device.execute = Mock(return_value=38)
        with self.assertRaisesRegex(CallFailed, "实测开度不足") as err:
            scene.execute("left", 1)
        self.assertEqual(err.exception.kind, "Blocked")
        self.device.execute.assert_called_once()
        self.assertEqual(self.device.execute.call_args.args[0], {})
        self.assertFalse(scene.contact)
        self.assertTrue(scene.jobs["left"].consumed)

    def test_contact_or_possible_payload_blocks_automatic_release(self):
        scene = self.fixture()
        scene.contact["left"] = "O1"
        with self.assertRaisesRegex(ValueError, "空爪"):
            scene.execute("left", 1)
        scene.contact.clear()
        with (
            patch.object(self.robot, "state", return_value={"left": Mock(holding=True)}),
            self.assertRaisesRegex(ValueError, "空爪"),
        ):
            scene.execute("left", 1)
        self.assertFalse(self.device.calls)
