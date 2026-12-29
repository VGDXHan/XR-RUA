"""Exercise a physical obstacle through the station's live depth and motion interfaces."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from x1_rua.l0.grasp import candidates


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires ./sim.sh --setup")
class StationRoutingTests(unittest.TestCase):
    def station(self, stack, **options):
        import tempfile

        from x1_rua.agent.tools import Effect
        from x1_rua.config import ROOT
        from x1_rua.ros2.runtime import station_graph
        from x1_rua.sim import CocktailEnv
        from x1_rua.sim.realtime import Realtime
        from x1_rua.sim.rua import SimCameras
        from x1_rua.station.motion import Motion
        from x1_rua.station.pour import Pour
        from x1_rua.station.shake import Replay

        directory = stack.enter_context(tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp"))
        env = stack.enter_context(
            CocktailEnv(start_joints=(0, 0.05, -0.10, 0.05, 0, 0), log=lambda *_: None, **options)
        )
        robot = env.robot
        cam = env.cameras = SimCameras(env)
        stack.callback(cam.close)
        robot.graph = stack.enter_context(station_graph(env, directory, env.clock.is_set, env.log))
        robot.vision.cameras = env.cameras
        robot.vision.segment = robot.graph.sam3
        stack.enter_context(Realtime(env))
        stack.callback(robot.close_scene)
        env.queues = Motion(robot)
        stack.callback(env.end)
        for name, handler in (
            ("grasp", env.queues.grasp),
            ("pour", Pour(env.queues)), ("shake", Replay(env.queues)),
        ):
            robot.api.register(name, handler, Effect.MOTION)
        robot.graph.bind(robot)
        return env

    def test_observed_block_rejects_straight_and_auto_lifts_over_it(self):
        from contextlib import ExitStack

        from x1_rua.l0.geometry import check_path
        from x1_rua.sim import scene

        build_bar = scene._bar

        def bar_with_block(world):
            build_bar(world)
            scene.geom(
                world,
                "box",
                (0.58, 0.27, 0.165),
                (0.04, 0.015, 0.04),
                scene.TEAL,
                scene.DESK,
                31,
                name="block",
            )

        with patch.object(scene, "_bar", bar_with_block), ExitStack() as stack:
            env = self.station(stack)
            robot, motion = env.robot, env.queues
            for xyz in ((0.50, 0.14, 0.26), (0.56, 0.14, 0.20)):
                motion.goto("left", xyz, pitch=0, yaw=0, roll=0)
            frame = motion.scene.current()
            self.assertTrue(frame.world.fixtures)
            target = np.array([0.56, 0.40, 0.20])
            straight = robot.plan.cartesian("left", frame.row[:6], target, np.eye(3), "line")
            blocked = check_path(robot.plan.kin, frame.world, frame.row, {"left": straight})
            self.assertIn("障碍", blocked.reason)
            command = env.command.copy()
            with patch.object(robot.plan, "avoid", side_effect=AssertionError("legacy planner")):
                relative = motion.goto("left", by=[0, 0.26, 0], dry_run=True)
                self.assertFalse(relative["feasible"])
                trial = motion.goto("left", target, dry_run=True)
                self.assertTrue(trial["feasible"], trial)
                np.testing.assert_array_equal(env.command, command)
                with patch.object(env, "execute", wraps=env.execute) as execute:
                    result = motion.goto("left", target)
                    execute.assert_called_once()
                    rows = execute.call_args.args[0]["left"]
            self.assertFalse(motion.stats[-1]["direct"])
            self.assertTrue(check_path(robot.plan.kin, frame.world, frame.row, {"left": rows}).ok)
            self.assertTrue(result["reached"], result)
            self.assertLess(result["err_mm"], 4)
            self.assertFalse(env.collisions)

    def test_offset_vessels_require_detours_only_with_barriers(self):
        from contextlib import ExitStack

        for layout in ("dual", "offset"):
            with self.subTest(layout=layout), ExitStack() as stack:
                env = self.station(stack, layout=layout)
                scene = env.queues.scene
                grasps, tokens = {}, {}
                for arm, label in (("left", "雪克壶"), ("right", "透明塑料杯")):
                    key = scene.find(label)["id"]
                    grasp = candidates(scene.current().items[key], approach=(1, 0, 0), arm=arm)[0]
                    self.assertIsNotNone(grasp)
                    tokens[arm], grasps[arm] = key, grasp
                    trial = env.queues.goto(arm, key=key, dry_run=True)
                    self.assertTrue(trial["feasible"], trial)
                # inspect the approach itself, not an unrelated leg of the full preview
                frame = scene.current()
                blocked = []
                for arm, g in grasps.items():
                    i = 0 if arm == "left" else 7
                    endpoint = np.asarray(g.position)
                    rows = env.robot.plan.cartesian(arm, frame.row[i : i + 6], endpoint, g.rotation, "line")
                    from x1_rua.l0.geometry import check_path

                    check = check_path(
                        env.robot.plan.kin,
                        frame.world,
                        frame.row,
                        {arm: rows},
                        target=tokens[arm],
                    )
                    blocked.append(not check.ok)
                self.assertEqual(any(blocked), layout == "dual")
                self.assertFalse(env.collisions)

    def test_initial_recovers_after_new_depth_observation(self):
        from contextlib import ExitStack
        from dataclasses import replace

        from x1_rua.l0.geometry import arm_boxes, fixed_box

        with ExitStack() as stack:
            env = self.station(stack)
            motion = env.queues
            scene = motion.scene
            motion.goto("left", [0.58, 0.49, 0.35], pitch=0, yaw=0, roll=0)
            observe, execute = scene.observe, env.execute
            starts = []
            revealed = []
            visible = False

            def late_observation(*args, **kwargs):
                nonlocal visible
                frame = observe(*args, **kwargs)
                # Reveal it after measured progress, not during the initial stationary sample.
                active = scene.motion
                if revealed and active and active["step"] >= 7:
                    visible = True
                if not visible:
                    return frame
                return replace(frame, world=replace(frame.world, fixtures=(*frame.world.fixtures, *revealed)))

            def track(paths, *args, **kwargs):
                q = paths["left"]
                starts.append(q[0].copy())
                if not revealed:
                    # Inject a fixture directly into the detected sweep, independent of which
                    # route the planner happened to find. Physical injection is covered by dynamic.py.
                    pad = next(
                        b
                        for b in arm_boxes(
                            env.robot.plan.kin, "left", q[len(q) // 2], 1.0, stroke=env.stroke
                        )
                        if b.name == "left.right.pad"
                    )
                    revealed.append(fixed_box("late", pad.center[0], [0.012] * 3))
                return execute(paths, *args, **kwargs)

            with patch.object(scene, "observe", late_observation), patch.object(env, "execute", track):
                result = motion.goto("left", initial=True)
            self.assertTrue(result["reached"])
            self.assertEqual(len(starts), 2)
            self.assertGreater(np.max(abs(starts[1] - starts[0])), 1e-5)
            self.assertFalse(env.collisions)
            np.testing.assert_allclose(env.state()[:6], env.robot.initial[:6], atol=0.01)

    def test_finger_boxes_match_physics(self):
        from x1_rua.l0.geometry import arm_boxes
        from x1_rua.sim import CocktailEnv

        env = self.enterContext(CocktailEnv())
        row = env.state()
        for i, arm in enumerate(("left", "right")):
            q = row[7 * i : 7 * i + 6]
            boxes = {b.name: b for b in arm_boxes(env.robot.plan.kin, arm, q, row[7 * i + 6], stroke=env.stroke)}
            for finger in ("left", "right"):
                for part in ("mount", "pad"):
                    box = boxes[f"{arm}.{finger}.{part}"]
                    geom = env.data.geom(f"{arm}_arm_gripper_{finger}_{part}")
                    mesh = env.model.mesh(env.model.geom(geom.id).dataid[0])
                    vertices = env.model.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]]
                    local = (vertices @ geom.xmat.reshape(3, 3).T + geom.xpos - box.center[0]) @ box.axes[0]
                    np.testing.assert_allclose(local.min(0), -box.half, atol=2e-4)
                    np.testing.assert_allclose(local.max(0), box.half, atol=2e-4)

    def test_random_layout_is_reproducible_and_retains_its_seed(self):
        from x1_rua.sim import CocktailEnv
        from x1_rua.sim.layouts import recorded_layout, resolve_layout

        layout = resolve_layout("random-512")
        self.assertNotEqual(layout, resolve_layout("random-513"))
        self.assertEqual(layout, resolve_layout(recorded_layout({"layout": "random-512"}, None)))
        with CocktailEnv(layout="random-512") as env:
            for i in range(len(layout.extra)):
                self.assertIn(f"extra_barrier_{i}", env.barriers.values())
            self.assertFalse(env.collisions)
        for name in ("random", "random--3", "random-nan", "random-1000000000"):
            with self.assertRaises(ValueError):
                resolve_layout(name)

    def test_archived_and_selected_layouts(self):
        from pathlib import Path

        from x1_rua.sim import CocktailEnv
        from x1_rua.sim.layouts import (
            _REPLAY_LAYOUTS,
            LAYOUTS,
            recorded_layout,
            resolve_layout,
        )

        for folder, expected in (("barrier-14", "single"), ("dual-barrier-03", "tall")):
            self.assertEqual(recorded_layout({"obstacles": True}, Path(folder)), expected)
        self.assertEqual(recorded_layout({}, Path("old")), "default")
        self.assertTrue(LAYOUTS.keys().isdisjoint(_REPLAY_LAYOUTS))
        for name in _REPLAY_LAYOUTS:
            with self.assertRaises(ValueError):
                resolve_layout(name)
        for name, layout in (LAYOUTS | _REPLAY_LAYOUTS).items():
            style = "boxes" if name in _REPLAY_LAYOUTS else "barware-v1"
            with self.subTest(layout=name), CocktailEnv(layout=name, obstacle_style=style) as env:
                self.assertEqual(recorded_layout({"layout": name}, Path("new")), name)
                for body in ("cup", "shaker"):
                    np.testing.assert_allclose(
                        env.data.body(body).xpos[:2] * 1000, getattr(layout, body), atol=0.1
                    )
                if env.obstacle_style == "barware-v1":
                    import mujoco

                    for slot, box in [
                        ("barrier", layout.left),
                        ("cup_barrier", layout.right),
                        *((f"extra_barrier_{i}", box) for i, box in enumerate(layout.extra)),
                    ]:
                        if box:
                            self.assertIn(slot, env.barriers.values())
                    for geom_id in env.barriers:
                        self.assertIn(
                            int(env.model.geom_type[geom_id]),
                            (int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_CYLINDER)),
                        )
                    continue
                self.assertEqual(
                    len(env.barriers), bool(layout.left) + bool(layout.right) + len(layout.extra)
                )
                for i, box in enumerate(layout.extra):
                    geom = env.model.geom(f"extra_barrier_{i}")
                    self.assertIn(geom.id, env.barriers)
                    np.testing.assert_allclose(geom.pos[:2] * 1000, box[:2])
                    np.testing.assert_allclose(geom.size * 2000, box[2:])
                if layout.right:
                    np.testing.assert_allclose(env.model.geom("cup_barrier").size * 2000, layout.right[2:])
