"""Exercise the hardware RPCs with synthetic feedback and the MoveIt node, plan only. Never start an SDK or MuJoCo."""
import importlib.util
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tests.test_rua import FakeDevice
from x1_rua.agent.tools import Effect
from x1_rua.l0 import aperture
from x1_rua.l0.geometry import MARGIN, World, arm_boxes, check_path, fixed_box
from x1_rua.l0.grasp import approach_path, candidates
from x1_rua.l0.grasp_optimizer import grasp_routes
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import Job, Scene
from x1_rua.l1.tracking import SceneFrame
from x1_rua.tasks.cocktail import Cocktail
from x1_rua.tasks.cocktail.poses import FLANGE_TCP, Attachment, pose


@unittest.skipUnless(importlib.util.find_spec("x1_rua_interfaces"), "requires native/rua_ros.sh")
class StationTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from x1_rua.ros2.runtime import session

        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(session(stack.enter_context(tempfile.TemporaryDirectory())))

    def setUp(self):
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.robot = Robot(self.device, "test", Event(), Mock(), Mock(), Mock())
        self.addCleanup(self.robot.close_scene)
        self.plan = self.robot.plan
        with patch.object(Scene, "workers", return_value=()):
            self.robot.scene()
        self.scene = self.robot.live_scene
        self.table = fixed_box("table", [.73, 0, .05], [.7, 1, .08])

    def archived(self):
        # 11:39 P3. Three recorded cloud witnesses, estimated height and rounded home poses.
        row = self.device.initial
        row[:] = 0
        for i, arm, xyz, angles in (
            (0, "left", [.484, .270, .172], [0, 2, 0]),
            (7, "right", [.483, -.266, .183], [-1, 0, -1]),
        ):
            rot = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
            row[i:i+6] = self.plan.solve(arm, np.zeros(6), xyz, rot)
        pts = np.array([[.728462229, .362030836, .254968746],
                        [.361863511, .222207494, .267764644], [.377265253, .193889314, .258408294]])
        d = .072924360
        item = {"center": (.725348029, .316477403, .218386635),
                "size": (d, d, .193), "shape": "cylinder", "visible": True}
        obj = replace(fixed_box("O1", item["center"], item["size"]), cylinder=True)
        world = World(self.table, (obj,), cKDTree(pts), {}, refine_mesh=True)
        return SceneFrame(9, monotonic(), 0., row.copy(), pts, None, {"O1": item}, world)

    def test_archived_live_search_and_true_finger_contact(self):
        f = self.archived()
        g = candidates(f.items["O1"])[0]
        coarse = replace(f, world=replace(f.world, refine_mesh=False))
        near = approach_path(self.plan, coarse, "left", "O1", g, lambda: False)
        self.assertIsNotNone(near.rows, near.reason)  # 3.97 mm from the cloud is close, not a collision
        self.assertAlmostEqual(near.clearance, .00397038, delta=2e-6)
        routes = grasp_routes(self.plan, f, "left", "O1", lambda: False)
        usable = [r for r in routes if r.rows is not None]
        self.assertGreaterEqual(len(usable), 2)
        self.assertTrue(usable[0].lift_clear)
        self.assertFalse(f.world.held)
        self.assertTrue(any(abs(r.grasp.position[2] - g.position[2]) > .005 for r in usable))
        self.assertTrue(all(r.grasp.closing[2] == 0 and r.opening == .525 for r in usable))
        route = next(r for r in usable if r.grasp.position == g.position and r.grasp.approach == g.approach)
        self.assertGreaterEqual(route.clearance, MARGIN)
        self.assertEqual(f.row[6], 0.)
        row = f.row.copy()
        row[6] = aperture.planned_ratio(route.opening)
        self.assertAlmostEqual(aperture.width(row[6]), aperture.width(route.opening, command=True))
        q = route.rows[-1]
        finger = next(b for b in arm_boxes(self.plan.kin, "left", q, row[6]) if b.name == "left.left.pad")
        pt = finger.center[0] + finger.axes[0] @ finger.surface[finger.surface[:, 0].argmax()]
        blocked = replace(f.world, obstacles=cKDTree([pt]))
        check = check_path(self.plan.kin, blocked, row, {"left": q[None]}, target="O1")
        self.assertFalse(check.ok)
        self.assertEqual(check.pair, ("left.left.pad", "环境点云"))
        self.assertFalse(self.device.calls)

    def test_continuous_search_without_mesh_refinement_and_explicit_overrides(self):
        f = self.archived()
        f = replace(f, world=replace(f.world, refine_mesh=False))
        args = self.plan, f, "left", "O1", lambda: False
        alternative = grasp_routes(*args)[0]
        self.assertIsNotNone(alternative.rows, alternative.reason)
        self.assertNotAlmostEqual(alternative.grasp.position[2], f.items["O1"]["center"][2])
        manual, = grasp_routes(*args, approach=(1, 0, 0), height=.215)
        self.assertEqual(manual.grasp.position[2], .215)
        vertical, = grasp_routes(*args, approach=(0, 1, 0), closing=(0, 0, 1))
        self.assertIn("201.0 mm", vertical.reason)
        self.assertIsNone(vertical.rows)
        with self.assertRaises(InterruptedError):
            grasp_routes(self.plan, f, "left", "O1", lambda: True)
        self.assertFalse(self.device.calls)

    def test_unmeasured_width_stays_blocked(self):
        f = self.archived()
        item = dict(f.items["O1"], size=(.10254, .10254, .068))
        result, = grasp_routes(self.plan, replace(f, items={"O1": item}), "left", "O1", lambda: False)
        self.assertIsNone(result.rows)
        self.assertIn("110.5 mm", result.reason)
        self.assertIn("110 mm", result.reason)
        self.assertFalse(self.device.calls)

    def test_measured_attachment_snapshot_preserves_placement_and_axis(self):
        from tests.test_scene import Synthetic
        from x1_rua.l1.tracking import Tracker, observe

        self.held_task()
        s = self.scene
        s.held = {}
        s.trackers = {"O1": Tracker("cup")}
        item = {"visible": True, "shape": "cylinder", "center": (.60, .11, .395), "size": (.07, .07, .19)}
        s.frame = replace(s.frame, items={"O1": item}, world=replace(s.frame.world, held={}))
        s.attachment("attach", "O1", "left")
        cam = Synthetic()
        s.frame = observe(self.plan.kin, cam.frame("head"), self.device.state(), s.trackers, s.held,
                          cam.segment, None, 6)
        self.assertTrue(s.frame.world.refine_mesh)
        with s.cv:
            result = s.snapshot("O1")
        np.testing.assert_allclose(result["axis"], [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(result["top"][1:], [.11, .49], atol=1e-6)  # the claw decides how deep it sits
        np.testing.assert_allclose(result["pickup"][:3], [.58, .11, .4], atol=1e-6)
        self.assertFalse(self.device.calls)

    def test_pair_rechecks_and_pins_the_trial_indices(self):
        f = self.archived()
        item = dict(f.items["O1"], center=(.68, -.25, .205), size=(.066, .066, .22))
        o2 = fixed_box("O2", item["center"], item["size"])
        f = replace(f, items=f.items | {"O2": item},
                    world=replace(f.world, objects=(*f.world.objects, o2)))
        s = self.scene
        for arm, key in (("left", "O1"), ("right", "O2")):
            g = candidates(f.items[key])[0]
            route = approach_path(self.plan, f, arm, key, g, lambda: False)
            self.assertIsNotNone(route.rows, route.reason)
            # First candidate was feasible before the measured width grew.
            too_small = replace(route, opening=.25)
            s.jobs[arm] = Job(key, arm, {}, 1, f, (too_small, route), "")
        s.frame = replace(f, received=monotonic())
        s.trackers = dict.fromkeys(f.items)
        args = ("left", 1), ("right", 1)
        trial = s.execute_pair(*args)
        self.assertEqual(trial["indices"], (1, 1))
        self.assertFalse(self.device.calls)
        with patch.object(s, "_approach", return_value={}) as run:
            s.execute_pair(*args, dry_run=False)
        chosen, stages = run.call_args.args
        self.assertEqual(stages[1], trial["openings"])
        for job in chosen:
            self.assertIs(job.routes[0], s.jobs[job.arm].routes[1])
            self.assertTrue(s.jobs[job.arm].consumed)
        self.assertFalse(self.device.calls)

    def held_task(self):
        t = Cocktail("test", self.robot)
        t.setup(MockKernel(), self.robot)
        row = self.device.initial
        for i, arm, xyz in ((0, "left", [.58, .11, .40]), (7, "right", [.58, -.11, .235])):
            row[i:i+6] = self.plan.solve(arm, row[i:i+6], xyz, np.eye(3))
            row[i+6] = .50
            self.robot.goals[arm] = .25
        # As far from the palm as the claw and the camera housing keep them.
        held = {"left": ("O1", FLANGE_TCP @ pose([.02, 0, -.005]), (.07, .07, .19)),
                "right": ("O2", FLANGE_TCP @ pose([.02, 0, 0]), (.065, .065, .108))}
        world = World(self.table, (), cKDTree(np.empty((0, 3))), held, refine_mesh=True)
        items = {key: {"attached": arm, "visible": False} for arm, (key, *_) in held.items()}
        s = self.scene
        s.trackers = dict.fromkeys(items)
        s.held = held
        s.frame = SceneFrame(5, monotonic(), 0, row.copy(), None, None, items, world)
        return t

    def test_retarget_and_check_full_stroke_before_entry(self):
        task = self.held_task()
        row = self.device.state()
        target, path = task.shake._scene_entry(self.scene, row)
        np.testing.assert_allclose(path[-1], target)
        self.assertIsNot(task.shake.recipe, task.shake.recording)
        row[:6] = target
        stroke = task.shake.plan(row).rows
        np.testing.assert_allclose(stroke[-1, :6], target)
        self.assertTrue(check_path(self.plan.kin, self.scene.frame.world, row, {"left": stroke[:, :6]}).ok)
        self.assertFalse(self.device.calls)

    def test_held_pivot_trial_tilt_and_return(self):
        task = self.held_task()
        with self.assertRaisesRegex(ValueError, "完成摇酒"):
            task.tilt(20)
        task.shake.completed = True
        api = self.robot.api
        self.assertEqual(api.resolve("task.tilt", (60,), {}).effect, Effect.TRIAL)
        self.assertEqual(api.resolve("task.tilt", (60,), {"dry_run": False}).effect, Effect.MOTION)
        trial = task.tilt(60)
        self.assertTrue(trial["dry_run"])
        self.assertLess(trial["shaker_top"][1], .11)
        self.assertFalse(self.device.calls)
        state = self.device.state()
        tool = Attachment.measured(self.scene.held["left"], self.robot.pose("left", state))
        moved = task.tilt(60, dry_run=False)
        self.assertAlmostEqual(moved["tilt_deg"], 60, places=3)
        paths, grips = self.device.calls[0]
        self.assertEqual(set(paths), {"left"})
        self.assertFalse(grips)
        for q in paths["left"]:
            center = tool.body_at(self.plan.fk("left", q))[:3, 3]
            np.testing.assert_allclose(center, tool.origin[:3, 3], atol=.001)
        self.scene.frame = replace(self.scene.frame, received=monotonic(), row=self.device.state())
        self.assertLess(task.tilt(0, dry_run=False)["tilt_deg"], .01)

    def test_blocked_tilt_never_submits(self):
        task = self.held_task()
        task.shake.completed = True
        f = self.scene.frame
        point = self.robot.pose("left", f.row)[:3, 3]
        self.scene.frame = replace(f, world=replace(f.world, obstacles=cKDTree([point])))
        with self.assertRaisesRegex(ValueError, "环境点云"):
            task.tilt(60, dry_run=False)
        self.assertFalse(self.device.calls)


class MockKernel:
    @staticmethod
    def run(code):
        return Mock(error=None, stopped=False, restarted=False)
