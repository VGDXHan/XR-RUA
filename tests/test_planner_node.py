"""The MoveIt planner node on a made-up table with two vessels. Plan only, no device and no simulator."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from threading import Event, Timer
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from x1_rua.l0.device import Paused
from x1_rua.l0.geometry import World, fixed_box
from x1_rua.l0.motion import GraspCollision, planner
from x1_rua.l1.object_geometry import ObjectGeometry, Primitive, geometry_from_item
from x1_rua.l1.object_model import model_of
from x1_rua.ros2.planning import HELD_EASE, scene_message
from x1_rua.ros2.runtime import session
from x1_rua.station.grasp_preview import _snapshot, load
from x1_rua.station.grasp_preview import plan as preview
from x1_rua.station.planning import StationPlanner

from .test_motion import ROW, TABLE, vessel, voxels

FREE = np.array([0.5, 0.9, -1.3, 0.4, 0, 0])  # the left arm up in front of the robot


def frame():
    shaker, cup = vessel("O1", (0.75, 0.27), 0.034, 0.20), vessel("O2", (0.76, -0.12), 0.036, 0.10)
    post = voxels((0.95, 0.05, 0.225), (0.05, 0.05, 0.2))
    world = World(TABLE, (shaker[0], cup[0]), cKDTree(np.empty((0, 3))), {}, True, 0.0975, fixtures=tuple(post))
    return SimpleNamespace(row=ROW, world=world, items={"O1": shaker[1], "O2": cup[1]})


class PlannerNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = ExitStack()
        cls.stack.enter_context(session(cls.stack.enter_context(tempfile.TemporaryDirectory(dir="logs"))))
        cls.frame = frame()

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def grasps(self, arm):
        goal = StationPlanner.goal(self.frame, {"left": "O1", "right": "O2"}[arm], arm)
        found = planner().plan(ROW, self.frame.world, {arm: goal}, cancelled=lambda: False)
        return [tuple(v for k, v in g.items() if k != "seconds") for g in found.grasps[arm]]

    def test_pitched_hand_keeps_clearance_to_the_outer_rim(self):
        f = frame()
        pitch = np.radians(15)
        for radius in (.035, .040, .042):
            box, item = vessel("O2", (.73, -.227), radius, .12)
            item["size"] = (.07, .07, .12)  # same gripping width, different rims
            f.items["O2"] = item
            f.world = replace(f.world, objects=(box,), stroke=None)
            goal = StationPlanner.goal(f, "O2", "right", pitch=15)
            result = planner().plan(ROW, f.world, {"right": goal}, cancelled=lambda: False)
            # Right housing front x=97 mm, top z=47 mm. TCP at (135, 0, -15) mm.
            for g in result.grasps["right"]:
                reach = .175 - g["line"] - .097
                above = item["center"][2] + .06 - g["height"]
                z = min(.062, (above - reach * np.sin(pitch)) / np.cos(pitch))
                gap = reach * np.cos(pitch) - z * np.sin(pitch) - radius
                self.assertGreaterEqual(gap + 1e-9, radius / 2)

    def test_compound_target_uses_the_measured_band_and_the_widest_rim(self):
        f = frame()
        box, item = vessel("O2", (.73, -.227), .042, .15)
        geometry = geometry_from_item(dict(item, wall_profile=(.034, .035, .035, .042)))
        item["geometry"] = replace(geometry, grasp_bands=((-0.07, .035, .068),))
        f.items["O2"] = item
        f.world = replace(f.world, objects=(box,), stroke=None, models={"O2": SimpleNamespace(geometry=item["geometry"])})
        goal = StationPlanner.goal(f, "O2", "right", pitch=0)
        result = planner().plan(ROW, f.world, {"right": goal}, cancelled=lambda: False)
        for g in result.grasps["right"]:
            self.assertAlmostEqual(g["width"], .068)
            self.assertLessEqual(g["height"], item["center"][2] + .035)
            self.assertGreaterEqual(.175 - g["line"] - .097 + 1e-9, 1.5 * .042)

    def test_box_grasps_follow_the_measured_faces(self):
        f = frame()
        rot = Rotation.from_euler("z", 24., degrees=True).as_matrix()
        block = Primitive("box", (0., 0., 0.), (.06, .045, .15), tuple(map(tuple, rot)))
        geometry = ObjectGeometry("box", (.08, .08, .15), (block,))
        item = {"shape": "box", "center": (.73, -.227, .19), "size": geometry.size, "geometry": geometry, "visible": True}
        f.items["O2"] = item
        f.world = replace(f.world, objects=(fixed_box("O2", item["center"], geometry.size),),
                          models={"O2": SimpleNamespace(geometry=geometry)})
        goal = StationPlanner.goal(f, "O2", "right")
        result = planner().plan(ROW, f.world, {"right": goal}, cancelled=lambda: False)
        for g in result.grasps["right"]:
            self.assertAlmostEqual(np.sin(4 * np.radians(g["yaw"] - 24)), 0.)
            self.assertIn(round(g["width"], 3), (.06, .045))

    def test_preview_roundtrip_preserves_the_same_planning_geometry(self):
        f = frame()
        item = dict(f.items["O2"], label="object")
        geometry = geometry_from_item(dict(item, wall_profile=(.031, .028, .036)))
        model = model_of("O2", None, dict(item, geometry=geometry), 2, .5, np.eye(3), np.zeros((2, 3)))
        f.world = replace(f.world, models={"O2": model})
        f.xyz = f.colors = np.empty((0, 3))
        with tempfile.TemporaryDirectory(dir="logs") as tmp:
            folder = Path(tmp)
            _snapshot(folder, f)
            (folder / "report.json").write_text(json.dumps({"items": {"O2": item}, "seq": 2, "stamp": .5}))
            np.save(folder / "preview.npy", ROW[None])
            restored, _, info = load(folder)
        self.assertNotIn("geometry", info["items"]["O2"])
        self.assertIs(restored.items["O2"]["geometry"], restored.world.models["O2"].geometry)
        self.assertEqual(restored.world.models["O2"].geometry, geometry)
        self.assertEqual(scene_message(ROW, restored.world), scene_message(ROW, f.world))

    def test_tight_approach_keeps_the_neighbour_and_the_insertion_margin(self):
        # Approximate the 2026-12-28 arm start and three measured bodies. The raw octree was not saved.
        row = np.array([.00134, .03586, -.06308, .07763, -.00095, .00286, 1.,
                        -.00058, .03509, -.06232, .06809, -.02308, -.00668, 0.])
        center, size = (.793063, .202896, .189431), (.057, .057, .148853)
        table = fixed_box("table", [.716, 0, .075], [.70, 1.48, .08])
        bodies = (fixed_box("O1", center, size), fixed_box("O2", [.732, -.123, .167], [.099, .099, .089]),
                  fixed_box("O3", [.666, .249, .210], [.049, .049, .191]))
        world = World(table, tuple(replace(b, cylinder=True) for b in bodies), cKDTree(np.empty((0, 3))), {},
                      refine_mesh=True, body_joints={"lift_joint": .304})
        item = {"visible": True, "center": center, "size": size, "shape": "cylinder"}
        frame = SimpleNamespace(seq=1, row=row, world=world, items={"O1": item})
        goal = StationPlanner.goal(frame, "O1", "left")
        with self.assertRaises(GraspCollision):
            planner().plan(row, world, {"left": goal}, cancelled=lambda: False)
        report, trajectory = preview(frame, {"left": "O1"}, planner(), Event())
        info = report["arms"]["left"]
        self.assertIn("grasps", info)
        self.assertTrue(report["environment"]["passed"], report["environment"])
        self.assertAlmostEqual(info["modeled_gap_mm"], 77, delta=.2)
        self.assertLess(trajectory[info["arrival"], 6], row[6])
        self.assertEqual(row[6], 1.)

    def test_unreachable_grasps_are_not_reported_as_a_width_conflict(self):
        f = self.frame
        goal = StationPlanner.goal(f, "O1", "left")
        far = replace(goal, grasp=replace(goal.grasp, center=(2., .2, .2)))
        with self.assertRaisesRegex(ValueError, "够不着") as caught:
            planner().plan(f.row, f.world, {"left": far}, cancelled=lambda: False)
        self.assertNotIsInstance(caught.exception, GraspCollision)

    def test_the_grasps_depend_neither_on_the_run_nor_on_the_other_hand(self):
        alone = {arm: self.grasps(arm) for arm in ("left", "right")}
        for _ in range(3):
            with ThreadPoolExecutor(2) as pool:
                together = dict(zip(alone, pool.map(self.grasps, alone), strict=True))
            for arm, ranked in alone.items():
                self.assertGreater(len(ranked), 1)
                self.assertEqual(sorted(together[arm]), sorted(ranked))

    def test_an_arm_can_be_planned_for_right_after_its_search_was_stopped(self):
        goal = StationPlanner.goal(self.frame, "O1", "left")
        for after in (0.02, 0.05, 0.1):
            stop = Event()
            Timer(after, stop.set).start()
            with self.assertRaises(Paused):
                planner().plan(ROW, self.frame.world, {"left": goal}, cancelled=stop.is_set)
            self.assertGreater(len(self.grasps("left")), 1)

    def test_the_first_contact_of_a_path_is_reported(self):
        way = FREE + np.linspace(0, 1, 60)[:, None] * [0, 0.9, 0.4, 0.4, 0, 0]
        check = planner().check_path(self.frame.world, ROW, {"left": way})
        self.assertTrue(check.reason)
        self.assertGreater(check.sample, 0)
        before = planner().check_path(self.frame.world, ROW, {"left": way[: check.sample]})
        self.assertEqual(before.reason, "")
        again = planner().check_path(self.frame.world, ROW, {"left": way[: check.sample + 1]})
        self.assertEqual((again.sample, again.pair), (check.sample, check.pair))

    def test_the_clearance_is_the_smallest_of_all_samples(self):
        way = FREE + np.linspace(0, 1, 30)[:, None] * [0.2, 0.3, 0.1, 0.1, 0, 0]
        whole = planner().check_path(self.frame.world, ROW, {"left": way})
        single = [planner().check_path(self.frame.world, ROW, {"left": q[None]}).clearance for q in way]
        self.assertAlmostEqual(whole.clearance, min(single), places=9)

    def test_one_profile_moves_between_world_and_flange_without_changing_its_local_shapes(self):
        radii = (.05, .035, .04, .05)
        held = {"right": ("C", np.eye(4), (.10, .10, .10))}
        geometry = geometry_from_item({"shape": "cylinder", "size": held["right"][2], "wall_profile": radii})
        world = replace(self.frame.world, objects=(fixed_box("C", [.5, .2, .3], geometry.size),),
                        models={"C": SimpleNamespace(geometry=geometry)})
        table, loose = scene_message(ROW, world).world.collision_objects
        world = replace(world, held=held)
        with patch.object(planner(), "_check") as check:
            planner().check_path(world, ROW, {"left": FREE[None]}, measure_between=True)
        scene = check.call_args.args[0].scene
        self.assertEqual(scene.world.collision_objects, [table])
        body, = scene.robot_state.attached_collision_objects
        self.assertEqual(body.object.primitives, loose.primitives)
        self.assertEqual(body.object.primitive_poses, loose.primitive_poses)
        self.assertEqual(body.object.id, "C")
        np.testing.assert_allclose([list(p.dimensions) for p in body.object.primitives], [[.025, r] for r in radii])
        np.testing.assert_allclose([p.position.z for p in body.object.primitive_poses], [-.0375, -.0125, .0125, .0375])

    def test_between_arms_uses_full_vessels_without_changing_table_contact_allowance(self):
        held = {"left": ("A", np.eye(4), (.08, .08, .21)), "right": ("B", np.eye(4), (.10, .10, .09))}
        world = replace(self.frame.world, held=held)
        for measure, ease in ((True, 0.), (False, HELD_EASE)):
            with patch.object(planner(), "_check") as check:
                planner().check_path(world, ROW, {"left": FREE[None]}, measure_between=measure)
            scene = check.call_args.args[0].scene
            self.assertEqual(len(scene.world.collision_objects), 3)
            sizes = {b.object.id: list(b.object.primitives[0].dimensions)
                     for b in scene.robot_state.attached_collision_objects}
            for key, _, (width, _, height) in held.values():
                np.testing.assert_allclose(sizes[key], [height - 2 * ease, width / 2 - ease])


if __name__ == "__main__":
    unittest.main()
