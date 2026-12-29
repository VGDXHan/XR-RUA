"""Synthetic RGB-D, collision fixtures and live service lifecycle."""

import time
import unittest
from dataclasses import replace
from threading import Event
from unittest.mock import Mock

import numpy as np
from scipy.spatial import cKDTree

from tests.kernel_fixture import run
from tests.test_rua import FakeDevice, Responses
from x1_rua.demo import example
from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import check_path, fixed_box
from x1_rua.l0.grasp import approach_path, candidates
from x1_rua.l1.robot import Robot
from x1_rua.l1.tracking import Tracker, observe


class Synthetic:
    def __init__(self):
        self.x = 0
        self.visible = True

    def frame(self, cam, geometry=True):
        depth = np.full((300, 360), 0.71, np.float32)
        rgb = np.zeros((*depth.shape, 3), np.uint8)
        if self.visible:
            roi = np.s_[130:170, 160 + self.x : 200 + self.x]
            rgb[roi] = 255
            depth[roi] = np.linspace(0.57, 0.62, 40)[:, None]
        k = np.array([[400.0, 0, 180], [0, 400.0, 150], [0, 0, 1.0]])
        pose = np.diag([1.0, -1, -1, 1])
        pose[:3, 3] = [0.68, 0.23, 0.8]
        return Frame(rgb, time.monotonic(), k, pose, depth, received=time.monotonic())

    def segment(self, rgb, text=None, points=None, labels=None, box=None):
        return [(rgb[:, :, 0] > 0, 0.98)] if self.visible else []

    def close(self):
        pass


class SceneTests(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.device.cameras = Synthetic()
        self.device.initial[[6, 13]] = 1.0
        self.addCleanup(self.device.close)
        self.robot = Robot(self.device, "test", Event(), self.device.cameras.segment, Mock(), Mock())
        self.addCleanup(self.robot.close_scene)
        self.kin = self.robot.plan.kin

    def test_grasp_axes_and_pregrasp(self):
        frame, routes, arm, _ = example()
        route = routes[0]
        self.assertIsNotNone(route.rows, route.reason)
        g = route.grasp
        np.testing.assert_allclose(g.rotation.T @ g.rotation, np.eye(3))
        self.assertAlmostEqual(np.linalg.det(g.rotation), 1.0)
        np.testing.assert_allclose(np.subtract(g.position, g.pregrasp), np.multiply(g.approach, 0.105))
        np.testing.assert_allclose(self.robot.plan.fk(arm, route.rows[-1])[:3, 3], g.position, atol=0.004)
        with self.assertRaises(ValueError):
            candidates(frame.items["O1"], approach=[1, 0, 0], closing=[1, 0, 0])
        with self.assertRaises(ValueError):
            candidates(frame.items["O1"], approach=[0, 0, 0])
        self.assertFalse(self.device.calls)

    def test_obstacle_cloud_other_arm_and_table(self):
        f, routes, arm, _ = example()
        rows = routes[0].rows
        check = lambda world: check_path(self.kin, world, f.row, {arm: rows}, target="O1")
        self.assertTrue(check(f.world).ok)
        # Missing table evidence is rejected by grasp planning before MoveIt sees the path.
        from x1_rua.l0.grasp_optimizer import grasp_routes

        unknown = replace(f, world=replace(f.world, table=None))
        with self.assertRaisesRegex(ValueError, "未识别桌面"):
            grasp_routes(self.robot.plan, unknown, arm, "O1", lambda: False)
        point = self.robot.plan.fk(arm, rows[len(rows) // 2])[:3, 3]
        point[0] -= 0.065
        self.assertFalse(check(replace(f.world, obstacles=cKDTree([point]))).ok)
        tall = fixed_box("table", [0.7, 0, 0.2], [0.60, 1.0, 0.10])
        self.assertFalse(check(replace(f.world, table=tall)).ok)
        right = self.robot.plan.fk("right", f.row[7:13])
        held = np.eye(4)
        held[:3, 3] = right[:3, :3].T @ (point - right[:3, 3]) + [0.135, 0, 0]
        self.assertFalse(check(replace(f.world, held={"right": ("cup", held, (0.09, 0.09, 0.18))})).ok)

    def test_tracker_and_completion_leave_raw_depth_intact(self):
        cam = self.device.cameras
        frame = cam.frame("head")
        old = frame.depth.copy()
        track = {"T": Tracker("box")}
        f = observe(
            self.kin, frame, self.device.state(), track, {}, cam.segment, lambda f: f.depth + 0.1, 1
        )
        np.testing.assert_array_equal(old, frame.depth)
        self.assertTrue(f.items["T"]["visible"])
        self.assertAlmostEqual(f.world.table.center[0, 2] + 0.04, -0.01, places=4)
        cam.visible = False
        new = observe(self.kin, cam.frame("head"), self.device.state(), track, {}, cam.segment, None, 2)
        self.assertFalse(new.items["T"]["visible"])

    def test_background_plan_rejects_a_moved_target_and_releases_threads(self):
        gen = self.robot.scene()
        scene = self.robot.live_scene
        self.assertEqual(gen, self.robot.scene())
        obj = scene.rpc(gen, "track", label="box")
        plan = scene.rpc(gen, "plan", obj, arm="left", approach=(1, 0, 0))
        result = scene.rpc(gen, "snapshot", plan, wait=4)
        self.assertTrue(result["feasible"], result)
        self.device.cameras.x += 20
        deadline = time.monotonic() + 3.0
        while scene.jobs[plan].version == result["version"] and time.monotonic() < deadline:
            time.sleep(0.03)
        self.assertGreater(scene.jobs[plan].version, result["version"])
        with self.assertRaisesRegex(ValueError, "失效"):
            scene.execute(plan, result["version"])
        self.assertEqual(self.device.calls, [])
        scene.rpc(gen, "stop", obj)
        self.assertFalse(scene.jobs)
        self.robot.close_scene()
        self.assertFalse(any(t.is_alive() for t in scene.threads))
        self.assertNotEqual(gen, self.robot.scene())
        with self.assertRaisesRegex(ValueError, "关闭"):
            self.robot.scene(gen, "snapshot")

    def test_sandbox_approach_once_no_auto_close(self):
        engine = Responses(
            "s=robot.scene()\no=s.track('box')\np=s.plan_grasp(o,'left',approach=(1,0,0))\n"
            "v=p.snapshot(wait=3)['version']\nprint(p.execute(v))",
            "p.execute(v)",
            "s.close()",
        )
        engine.segment = self.device.cameras.segment
        run(self.device, "test", Event(), engine, Mock(), Mock(), max_turns=3)
        self.assertEqual(len(self.device.calls), 1, engine.observation(1)[0])
        self.assertFalse(self.device.calls[0][1])
        self.assertIn("失效", engine.observation(2)[0])

    def test_sandbox_must_disambiguate_the_cup_before_planning(self):
        def segment(rgb, *_args):
            selected = rgb[:, :, 0] > 0
            return [(np.roll(selected, 70, axis=1), 0.98), (selected, 0.81)]

        engine = Responses(
            "s=robot.scene()\no=s.track('cup')\nprint(o.snapshot(wait=3))\n"
            "p=s.plan_grasp(o,'right')\nprint(p.snapshot(wait=3))",
            "o.stop()\nc=s.track('cup',at=(180,150))\nprint(c.snapshot(wait=3))",
            "s.track('cup',at=(250,150))",
            "s.close()",
        )
        engine.segment = segment
        run(self.device, "test", Event(), engine, Mock(), Mock(), max_turns=4)
        self.assertIn("2 个候选", engine.observation(1)[0])
        self.assertIn("'feasible': False", engine.observation(1)[0])
        self.assertIn("'score': 0.81", engine.observation(2)[0])
        self.assertIn("同名对象已在跟踪", engine.observation(3)[0])
        self.assertFalse(self.device.calls)

    def test_detour_moves_around_obstacle_between_endpoints(self):
        frame, routes, _, _ = example()
        world = replace(frame.world, obstacles=cKDTree([[0.453, 0.306, 0.214]]))
        rows = routes[0].rows
        self.assertTrue(check_path(self.kin, world, frame.row, {"left": rows[[0, -1]]}, target="O1").ok)
        self.assertFalse(check_path(self.kin, world, frame.row, {"left": rows}, target="O1").ok)
        route = approach_path(
            self.robot.plan, replace(frame, world=world), "left", "O1", routes[0].grasp, lambda: False
        )
        self.assertIsNotNone(route.rows, route.reason)
        self.assertEqual(route.via, "astar")
        self.assertTrue(check_path(self.kin, world, frame.row, {"left": route.rows}, target="O1").ok)

    def test_grasp_pair_checked_and_dispatched_as_one(self):
        from x1_rua.l1.scene import Job, Scene

        frame, routes, _, _ = example()
        item = dict(frame.items["O2"], center=(0.68, -0.25, 0.205), size=(0.066, 0.066, 0.22))
        obj = fixed_box("O2", item["center"], item["size"])
        f = replace(
            frame,
            items={"O1": frame.items["O1"], "O2": item},
            world=replace(frame.world, objects=(frame.world.objects[0], obj)),
        )
        r = approach_path(self.robot.plan, f, "right", "O2", candidates(item)[0], lambda: False)
        with (
            unittest.mock.patch.object(Scene, "capture", lambda self: None),
            unittest.mock.patch.object(Scene, "plan", lambda self: None),
        ):
            self.robot.scene()
        scene = self.robot.live_scene
        scene.frame = replace(f, received=time.monotonic())
        scene.trackers = {"O1": None, "O2": None}
        scene.jobs = {
            "A": Job("O1", "left", {}, 1, f, (routes[0],), ""),
            "B": Job("O2", "right", {}, 1, f, (r,), ""),
        }
        self.assertTrue(scene.execute_pair(("A", 1), ("B", 1))["feasible"])
        self.assertFalse(self.device.calls)
        with self.assertRaises(ValueError):
            scene.execute_pair(("B", 1), ("A", 1), dry_run=False)
        self.assertFalse(self.device.calls)
        result = scene.execute_pair(("A", 1), ("B", 1), dry_run=False)
        self.assertEqual(len(self.device.calls), 1)
        paths, grips = self.device.calls[0]
        self.assertEqual(len(paths["left"]), len(paths["right"]))
        self.assertFalse(grips)
        self.assertLess(result["right"]["err_mm"], 8)

    def test_attachment_distance_limit_is_largest_dimension(self):
        from x1_rua.l1.scene import Scene

        with unittest.mock.patch.object(Scene, "workers", return_value=()):
            scene = Scene(self.robot, 1)
        self.device.initial[13] = 0.36
        self.robot.goals["right"] = 0.0
        tcp = self.robot.state().right.at
        item = dict(visible=True, shape="box", size=(.07, .07, .125))
        scene.trackers = {"O1": None}
        scene.frame = Mock(received=time.monotonic(), items={"O1": item}, world=Mock(held={}))
        item["center"] = np.add(tcp, [.126, 0, 0])
        with self.assertRaisesRegex(ValueError, "请重新确认持物位置"):
            scene.attachment("attach", "O1", "right")
        item["center"] = np.add(tcp, [.125, 0, 0])
        scene.attachment("attach", "O1", "right")
        self.assertEqual(scene.held["right"][0], "O1")

    def test_held_object_follows_flange_and_detach_requires_release(self):
        from x1_rua.l1.scene import Scene
        from x1_rua.l1.tracking import robot_boxes

        frame, routes, _, _ = example()
        with (
            unittest.mock.patch.object(Scene, "capture", lambda self: None),
            unittest.mock.patch.object(Scene, "plan", lambda self: None),
        ):
            gen = self.robot.scene()
        s = self.robot.live_scene
        s.trackers = {"O1": None, "O2": None}
        self.device.initial[:6] = routes[0].rows[-1]
        self.robot.goals["left"] = 0.0
        self.device.initial[6] = 0.68
        s.frame = replace(frame, received=time.monotonic(), row=self.device.state())
        s.rpc(gen, "attach", "O1", arm="left")

        def object_position():
            return next(
                b.center[0] for b in robot_boxes(self.kin, self.device.state(), s.held) if b.name == "O1"
            )

        # The left hand's fixed arc keeps a round body ahead of the pad centre.
        shift = object_position() - frame.items["O1"]["center"]
        np.testing.assert_allclose(shift[1:], 0, atol=1e-7)
        self.assertTrue(0 <= shift[0] <= 0.03, shift)
        self.device.initial[0] += 0.2
        self.assertGreater(np.linalg.norm(object_position() - frame.items["O1"]["center"]), 0.03)
        with self.assertRaises(ValueError):
            s.rpc(gen, "detach", "O1", arm="left")
        self.device.initial[6] = 1.0
        self.robot.goals["left"] = 1.0
        s.rpc(gen, "detach", "O1", arm="left")
        self.assertFalse(s.held)
