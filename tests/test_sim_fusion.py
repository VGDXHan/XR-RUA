"""Synthetic camera observations for the station handoff and memory guard."""

import importlib.util
import unittest
from unittest.mock import Mock, patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires simulation environment")
class FusionTests(unittest.TestCase):
    def view(self, name, *, center=None, depth=0.25, stamp=10.0, received=10.0):
        from x1_rua.l0.camera import Frame
        from x1_rua.sim.fusion import View
        from x1_rua.sim.scene import CUP_R, TABLE_Z

        camera = np.eye(4)
        camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
        camera[:3, 3] = [0.65, 0.0, 0.65]
        frame = Frame(
            np.zeros((32, 32, 3), np.uint8),
            stamp,
            np.array([[100.0, 0, 16], [0, 100.0, 16], [0, 0, 1.0]]),
            camera,
            np.full((32, 32), depth),
            received,
        )
        ids = np.zeros((32, 32), np.int32)
        if center is not None:
            ids[5:15, 5:15] = 1
            theta = np.linspace(-1.2, 1.2, 100)
            frame.points = Mock(
                return_value=np.column_stack(
                    (
                        center + CUP_R * np.cos(theta),
                        CUP_R * np.sin(theta),
                        TABLE_Z + np.linspace(0.015, 0.09, 100),
                    )
                )
            )
        return View(name, frame, ids)

    def locate(self, *views, previous=None, now=10.05, placed=True):
        from x1_rua.sim.fusion import locate

        return locate({v.name: v for v in views}, 1, "透明塑料杯", previous, placed=placed, now=now)

    def test_wrist_handoff_and_head_reacquisition(self):
        head = self.view("head")
        right = self.view("right_wrist", center=0.65)
        fix = self.locate(head, right)
        self.assertEqual(fix["source"], "right_wrist")
        self.assertFalse(fix["mask"].any())
        self.assertAlmostEqual(fix["center"][0], 0.65, places=5)
        again = self.locate(self.view("head", center=0.65), right)
        self.assertEqual(set(again["sources"]), {"head", "right_wrist"})
        self.assertTrue(again["mask"].any())
        self.assertIsNone(self.locate(head, right, now=11.0))

    def test_snapshot_mismatch_and_conflict(self):
        from x1_rua.sim.fusion import calibrated_views

        head = self.view("head", center=0.65)
        old = self.view("left_wrist", center=0.65, stamp=9.0)
        views = calibrated_views({v.name: (v.frame, v.ids) for v in (head, old)}, head.frame)
        self.assertEqual(set(views), {"head"})
        disagree = self.view("right_wrist", center=0.675)
        self.assertIsNone(self.locate(head, disagree))
        fix = self.locate(head, disagree, self.view("left_wrist", center=0.651))
        self.assertNotIn("right_wrist", fix["sources"])

    def test_occlusion_memory_is_bounded_and_cannot_authorize_grasp(self):
        from x1_rua.sim.fusion import MEMORY_SECONDS

        first = self.locate(self.view("head", center=0.65, received=9.8), now=9.85)
        blocked = self.view("head")
        self.assertIsNone(self.locate(blocked, previous=first))
        fix = self.locate(self.view("head", center=0.65), previous=first)
        self.assertIsNone(self.locate(self.view("head", depth=0.9), previous=fix))
        self.assertIsNone(self.locate(blocked, previous=fix, placed=False))
        memory = self.locate(blocked, previous=fix)
        self.assertFalse(memory["visible"])
        self.assertEqual(memory["source"], "memory")
        self.assertIsNone(self.locate(blocked, previous=memory, now=10.0 + MEMORY_SECONDS + 0.01))

    def test_common_camera_snapshot_has_no_segmentation_ids_or_wrist_depth(self):
        from x1_rua.sim import CocktailEnv
        from x1_rua.sim.rua import SimCameras

        env = self.enterContext(CocktailEnv())
        cameras = SimCameras(env)
        self.addCleanup(cameras.close)
        with (
            patch.object(env, "snapshot", wraps=env.snapshot) as snapshot,
            patch.object(
                cameras.camera, "body_ids", side_effect=AssertionError("ground truth reached perception")
            ),
        ):
            frames, _ = cameras.decision_frame(env.state, tracking=True)
        snapshot.assert_called_once()
        self.assertEqual(set(frames), {"head", "left_wrist", "right_wrist"})
        for name, frame in frames.items():
            self.assertEqual(frame.received, frames["head"].received)
            self.assertEqual(frame.stamp, frames["head"].stamp)
            self.assertEqual(frame.depth is not None, name == "head")
