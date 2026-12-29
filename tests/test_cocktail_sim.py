"""Offline MuJoCo tests. Run with ./sim.sh --test in the isolated sim environment."""

import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires ./sim.sh --setup")
class CocktailSimTests(unittest.TestCase):
    def env(self, **kwargs):
        from x1_rua.sim import CocktailEnv

        return self.enterContext(CocktailEnv(log=lambda _: None, **kwargs))

    def test_sim_shake_translates_each_tcp_pose_without_changing_the_recording(self):
        from x1_rua import skills
        from x1_rua.sim.shake import shifted_recipe, standard_recipe
        from x1_rua.tasks.cocktail.shake import JOINT_INSET_RAD, _canonical_keyframes

        env = self.env(shake_forward_mm=0)
        planner = env.robot.plan
        bounds = planner.kin.limits("left", JOINT_INSET_RAD)
        recording = skills.recording("摇酒")
        original = standard_recipe(recording, planner.kin)
        self.assertEqual(original, env.task.shake.recipe)
        self.assertLess(len(original["joints"]), len(recording["joints"]))
        self.assertEqual(original["joints"], recording["joints"][: len(original["joints"])])
        self.assertEqual(standard_recipe(original, planner.kin), original)
        before = _canonical_keyframes(original, *bounds)
        np.testing.assert_allclose(env.task.shake.plan().start_left, before[0])
        for mm in (25, 50, 400):
            recipe = shifted_recipe(original, planner.kin, mm)
            after = _canonical_keyframes(recipe, *bounds)
            for q, shifted in zip(before, after, strict=True):
                expected = planner.fk("left", q)
                expected[0, 3] += mm / 1000
                np.testing.assert_allclose(planner.fk("left", shifted), expected, atol=1e-4, rtol=0)
        self.assertEqual(recording, skills.recording("摇酒"))
        for invalid in (-1, np.nan, np.inf, 2000):
            with self.assertRaises(ValueError):
                shifted_recipe(original, planner.kin, invalid)

    def test_grasp_shake_pour_release(self):
        from scipy.signal import find_peaks

        from x1_rua.sim.demo import run_demo
        from x1_rua.sim.scene import DROPS

        env = self.env()
        trace = run_demo(env)
        report = trace.report(env)
        self.assertTrue(report["success"], report)
        self.assertEqual(report["in_cup"], DROPS)
        self.assertTrue(report["held_during_shake"])
        self.assertEqual(report["shake_forward_mm"], 400)
        self.assertGreater(report["shake_x_range_m"][0], 0.57)
        self.assertGreater(report["shake_both_moving_s"], 3.0)
        self.assertLess(report["shake_cup_max_tilt_deg"], 1.0)
        self.assertLess(report["shake_cup_end_error_mm"], 5.0)
        self.assertEqual(report["shake_cycles"], 3)
        self.assertEqual(report["shake_target_cycles"], 3)
        self.assertGreater(report["shake_min_margin_rad"][1], 0.09)
        self.assertGreater(report["shake_z_range_m"], 0.2)
        self.assertEqual(report["collisions"], {})
        self.assertTrue(report["returned"])
        a = trace.arrays()
        shaking = slice(trace.markers["shake"], trace.markers["align"])
        heights = a["shaker"][shaking, 2]
        self.assertEqual(len(find_peaks(heights, prominence=0.06)[0]), 3)
        self.assertGreater(np.linalg.norm(a["cup"][shaking][-1] - a["cup"][shaking][0]), 0.20)
        self.assertTrue(a["holding"][trace.markers["prepare"] : trace.markers["release"]].all())
        self.assertFalse(a["released"][: trace.markers["pour"]].any())
        self.assertFalse(env.held("left") or env.held("right"))
        self.assertEqual(env.model.neq, 0)
        env.reset()
        self.assertEqual(env.in_cup(), 0)
        self.assertFalse(env.task.shake.completed)
        self.assertEqual(env.tick, 0)

    def test_completion_requires_pour_support_and_still_hands(self):
        from unittest.mock import patch

        env = self.env()
        env.clock.wait(0.5)
        with patch.object(env, "in_cup", return_value=21) as count:
            self.assertFalse(env.completion()["poured"])
            count.return_value = 22
            self.assertTrue(all(env.completion().values()), env.completion())
            action = env.command.copy()
            action[0] += 0.05
            env.step(action)
            self.assertFalse(env.completion()["hands_stopped"])
            env.clock.wait(1)
            self.assertTrue(env.completion()["hands_stopped"])
            env.data.joint(env.model.body("cup").jntadr[0]).qpos[2] += 0.002
            env.step()
            self.assertFalse(env.completion()["on_table"])

    def test_missing_shaker_cannot_trigger_shake(self):
        from x1_rua.sim.demo import run_demo

        env = self.env(shaker_xy=(0.694, 0.462))
        trace = run_demo(env)
        self.assertFalse(trace.report(env)["success"])
        self.assertNotIn("shake", trace.markers)
        self.assertFalse(env.held("left"))
        self.assertEqual(env.dispensed, 0)

    def test_misaligned_pour_misses(self):
        from x1_rua.sim.demo import run_demo
        from x1_rua.sim.scene import DROPS

        env = self.env()
        report = run_demo(env, pour_offset=0.08).report(env)
        self.assertTrue(report["held_during_shake"])
        self.assertEqual(report["dispensed"], DROPS)
        self.assertEqual(report["in_cup"], 0)
        self.assertFalse(report["success"])

    def test_step_and_urdf_frames(self):
        import mujoco

        from x1_rua.config import HZ

        env = self.env()
        a = np.array([0.2, 0.6, -0.9, 0.3, 0.1, 0.5, 0.9, -0.1, 0.7, -1.1, 0.4, -0.2, -0.3, 0.8])
        t = env.data.time
        obs = env.step(a)
        self.assertAlmostEqual(env.data.time - t, 1 / HZ)
        self.assertEqual(obs.shape, (14,))
        self.assertFalse(np.allclose(obs, a))
        mujoco.mj_forward(env.model, env.data)
        for i, side in enumerate(("left", "right")):
            predicted = env.robot.plan.fk(side, obs[7 * i : 7 * i + 6])
            actual = env.data.site(side + "_tcp")
            np.testing.assert_allclose(actual.xpos, predicted[:3, 3], atol=1e-8)
            np.testing.assert_allclose(actual.xmat.reshape(3, 3), predicted[:3, :3], atol=1e-8)
        for invalid in (np.zeros(7), np.full(14, np.nan), np.full(14, 2), np.r_[-3, np.zeros(13)]):
            with self.assertRaises(ValueError):
                env.step(invalid)
        self.assertEqual(env.tick, 1)

    def test_replica_state_read_does_not_wait_for_live_physics(self):
        from concurrent.futures import ThreadPoolExecutor

        env = self.env()
        replica = self.enterContext(env.render_copy())
        expected = env.state()
        self.assertIsNot(replica.lock, env.lock)
        with ThreadPoolExecutor(max_workers=1) as worker, env.lock:
            snapshot = worker.submit(replica.state).result(timeout=1)
        np.testing.assert_array_equal(snapshot, expected)
        env.step()
        self.assertEqual(replica.tick, 0)
        env.snapshot(replica)
        self.assertEqual(replica.tick, env.tick)
        np.testing.assert_array_equal(replica.state(), env.state())

    def test_body_ids_only_map_geometry_pixels(self):
        from unittest.mock import patch

        import mujoco

        env = self.env()
        geom = env.model.geom("shaker_shell").id
        pixels = np.array(
            [[[geom, int(mujoco.mjtObj.mjOBJ_GEOM)], [geom, int(mujoco.mjtObj.mjOBJ_SITE)], [-1, -1]]],
            dtype=np.int32,
        )
        with patch.object(env, "render", return_value=pixels):
            ids = env.body_ids("head", 3, 1)
        np.testing.assert_array_equal(ids, [[env.model.body("shaker").id, -1, -1]])

    def test_camera_geometry(self):
        env = self.env()
        f = env.frame("head")
        self.assertEqual(f.rgb.shape, (360, 640, 3))
        self.assertEqual(f.depth.shape, (360, 640))
        for name in ("cup", "shaker"):
            x, y = f.project(env.data.body(name).xpos)
            self.assertTrue(0 < f.depth[int(y), int(x)] < 1.2)
        for name in ("left_wrist", "right_wrist"):
            f = env.frame(name)
            self.assertIsNone(f.depth)
            self.assertGreater(f.rgb.std(), 5)

    def test_opening_the_fingers_drops_the_shaker(self):
        env = self.env()
        r = env.robot
        r.goto("left", (0.694, 0.298, 0.217), pitch=0, yaw=0, roll=0)
        r.gripper("left", 0.4)
        r.goto("left", (0.694, 0.298, 0.28), pitch=0, yaw=0, roll=0)
        self.assertTrue(env.held("left"))
        z = env.data.body("shaker").xpos[2]
        r.gripper("left", 1)
        self.assertGreater(z - env.data.body("shaker").xpos[2], 0.045)
        self.assertFalse(env.held("left"))
        self.assertFalse(env.dispensed)

    def test_unintended_robot_contact_is_counted(self):
        env = self.env()
        move = env.robot.goto("left", (0.74, 0.298, 0.217), pitch=0, yaw=0, roll=0)
        self.assertIn(("left_arm_gripper_base_link", "shaker"), env.collisions)
        self.assertLessEqual(env.tick, move.steps + 16)

    def model_run(self, env, *cells, limit=None):
        """Only the model transport is mocked. Exercise the real worker and RPCs."""
        import json
        import tempfile
        from pathlib import Path

        import httpx

        from tests.test_duplex import response
        from x1_rua.model import MODEL, GLMModel
        from x1_rua.sim.rua import run_glm

        requests = []

        def post(request):
            body = json.loads(request.content)
            self.assertEqual(body["model"], MODEL)
            system, user = body["messages"]
            self.assertIn("MuJoCo", system["content"])
            text = "".join(b.get("text", "") for b in user["content"])
            requests.append(text)
            return response(cells[len(requests) - 1])

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        policy = GLMModel("test-key", transport=httpx.MockTransport(post))
        trace = run_glm(env, directory, max_turns=limit or len(cells), policy=policy)
        return trace, requests

    def test_model_cannot_declare_success_without_motion(self):
        env = self.env()
        trace, _ = self.model_run(env, "print('COCKTAIL_DONE')")
        report = trace.report(env)
        self.assertFalse(report["success"] or report["returned"])
        self.assertGreater(report["duration_s"], 0)
        self.assertAlmostEqual(report["duration_s"], report["wall_seconds"], delta=0.1)
        self.assertFalse(env.task.finished)
        self.assertEqual(env.robot.steps, 0)
        self.assertEqual(env.tick, len(trace.frames))
        self.assertFalse(env.open_spout)

    def test_late_clock_yields_outside_lock_without_skipping_frames(self):
        from threading import Lock
        from unittest.mock import Mock, patch

        from x1_rua.config import HZ
        from x1_rua.sim.realtime import Realtime

        env = Mock(lock=Lock())
        env.clock.is_set.return_value = False
        timer = Realtime(env)
        timer.started = 0
        events = []
        env._advance.side_effect = lambda: events.append(("step", env.lock.locked()))
        # Two overdue ticks. The next wait must use the original third deadline.
        with patch("x1_rua.sim.realtime.time") as clock, patch.object(timer.done, "wait") as wait:
            clock.monotonic.return_value = 2.5 / HZ
            clock.sleep.side_effect = lambda t: events.append((t, env.lock.locked()))
            wait.return_value = True
            timer._run()
        self.assertIsNone(timer.error)
        self.assertEqual(events, [(0, False), ("step", True)] * 2)
        wait.assert_called_once()
        self.assertAlmostEqual(wait.call_args.args[0], 0.5 / HZ)

    def test_clock_keeps_stepping_while_model_is_waiting(self):
        import tempfile
        import time
        from pathlib import Path
        from unittest.mock import Mock

        from tests.test_rua import tool_reply
        from x1_rua.config import HZ
        from x1_rua.sim.rua import run_glm

        env = self.env()
        ticks = []

        def infer(*args, **kwargs):
            for _ in range(3):
                ticks.append(env.tick)
                time.sleep(0.12)
            return tool_reply("python", {"code": "pass"})

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        trace = run_glm(env, directory, max_turns=1, policy=Mock(generate=infer))
        report = trace.report(env)
        self.assertTrue(np.all(np.diff(ticks) > 0), ticks)
        self.assertGreater(env.tick, ticks[-1])
        self.assertEqual(env.robot.steps, 0)
        self.assertAlmostEqual(env.tick / HZ, report["wall_seconds"], delta=0.1)
        self.assertIsNone(env.realtime)
        self.assertFalse(trace.timer.thread.is_alive())

    def test_clock_holds_targets_but_does_not_freeze_a_falling_object(self):
        from x1_rua.sim.realtime import Realtime

        env = self.env()
        env.data.joint(env.model.body("shaker").jntadr[0]).qpos[2] += 0.10
        target = env.command.copy()
        with Realtime(env) as timer:
            timer.wait(15)
            with env.lock:
                self.assertLess(env.data.body("shaker").xpos[2], 0.24)
                np.testing.assert_array_equal(env.command, target)

    def test_streamed_segment_and_background_tracker_share_no_image_state(self):
        from concurrent.futures import ThreadPoolExecutor

        from x1_rua.sim.rua import SimCameras

        env = self.env()
        cameras = SimCameras(env)
        self.addCleanup(cameras.close)
        with ThreadPoolExecutor(max_workers=1) as pool:
            rgb = cameras.frame("head").rgb
            other = pool.submit(cameras.frame, "left_wrist").result()
            masks = cameras.segment(rgb, "雪克壶", None, None, None)
            self.assertEqual(len(masks), 1)
            self.assertGreater(masks[0][0].sum(), 10)
            with self.assertRaises(ValueError):
                cameras.segment(other.rgb, "雪克壶", None, None, None)

    def test_motion_draft_honors_camera_choice(self):
        import tempfile
        from pathlib import Path

        import httpx

        from tests.test_rua import tool_reply
        from x1_rua.model import GLMModel
        from x1_rua.sim.rua import run_glm
        from x1_rua.sim.workbench import collect

        env = self.env()
        folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        replies = iter(
            [
                {
                    "code": "g = robot.gripper('left',1)\nassert g.opening>.9",
                    "views": ["right_wrist", "ISO"],
                },
                {"code": "print(2)"},
            ]
        )

        def serve(request):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"finish_reason": "tool_calls", "message": tool_reply("python", next(replies))}
                    ]
                },
            )

        trace = run_glm(
            env, folder, policy=GLMModel("mock", transport=httpx.MockTransport(serve)), max_turns=2
        )
        self.assertEqual(trace.metrics["lookahead_used"], 1)
        first, second = collect(folder)["rounds"]
        self.assertEqual(first["ahead"]["images"], second["images"])
        self.assertEqual([i["label"] for i in second["images"]], ["右腕", "等轴测 ISO"])
        self.assertIn("[In flight]", second["input"])

    def test_state_six_images_share_one_mujoco_snapshot(self):
        from unittest.mock import patch

        from x1_rua.sim.rua import SimCameras

        env = self.env()
        cameras = SimCameras(env)
        self.addCleanup(cameras.close)
        with patch.object(env, "snapshot", wraps=env.snapshot) as snapshot:
            frames, row = cameras.decision_frame(env.state)
        snapshot.assert_called_once()
        self.assertEqual(tuple(frames), ("head", "left_wrist", "right_wrist"))
        self.assertEqual(len({v.stamp for v in frames.values()}), 1)
        np.testing.assert_array_equal(row, env.state())
        self.assertIsNotNone(frames["head"].depth)
        self.assertEqual(len(cameras.segment(frames["head"].rgb, "杯", None, None, None)), 1)
