"""Depth topics over local DDS with a fake model. No device and no GPU."""

import importlib.util
import unittest
from contextlib import ExitStack
from dataclasses import replace
from threading import Event, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from tests.test_scene import Synthetic


@unittest.skipUnless(importlib.util.find_spec("x1_rua_interfaces"), "requires native/rua_ros.sh")
class DepthTopicTests(unittest.TestCase):
    def setUp(self):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor

        from x1_rua.ros2.depth_client import DepthClient
        from x1_rua.ros2.depth_node import DepthNode

        stack = ExitStack()
        self.addCleanup(stack.close)
        context = rclpy.Context()
        rclpy.init(context=context, args=[])
        stack.callback(context.try_shutdown)
        options = dict(namespace="/test_" + uuid4().hex[:8], context=context)
        self.model = lambda frame: frame.depth + 0.1
        self.server = DepthNode(lambda frame: self.model(frame), **options)
        node = rclpy.create_node("camera_side", **options)
        process = SimpleNamespace(poll=lambda: None, terminate=lambda: None, wait=lambda *_: 0)
        with patch("x1_rua.ros2.depth_client.subprocess.Popen", return_value=process):
            self.client = DepthClient(node, None)
        executor = MultiThreadedExecutor(num_threads=2, context=context)
        executor.add_node(node)
        executor.add_node(self.server.node)
        thread = Thread(target=executor.spin, daemon=True)
        thread.start()
        stack.callback(thread.join, 2)
        stack.callback(executor.shutdown)
        self.client.ready(lambda: False)
        self.frame = replace(Synthetic().frame("head"), depth_source="sensor", received=1.0)

    def test_exposure_round_trip_keeps_pixels_geometry_and_joints(self):
        from x1_rua.ros2.messages import exposure, frame_of

        msg = exposure(self.frame, np.arange(14.0), 7)
        got = frame_of(msg)
        for name in ("rgb", "k", "pose"):
            np.testing.assert_array_equal(getattr(got, name), getattr(self.frame, name))
        np.testing.assert_array_equal(got.depth, self.frame.depth.astype(np.float32))
        np.testing.assert_array_equal(msg.joints, np.arange(14.0))
        self.assertEqual((got.received, got.depth_source, msg.seq), (1.0, "sensor", 7))
        with self.assertRaises(ValueError):
            exposure(replace(self.frame, depth_source="lingbot"), np.zeros(14), 1)

    def test_latest_depth_keeps_its_own_images_and_joints(self):
        """The model is busy with the first exposure while three newer ones arrive."""
        gate = Event()

        def slow(frame):
            gate.wait(2)
            return frame.depth + 0.1

        self.model = slow
        for i in range(4):
            frame = replace(self.frame, depth=self.frame.depth + i * 0.1, stamp=float(i))
            self.client.publish({"head": frame}, np.full(14, i))
            sleep(0.05)
        self.assertIsNone(self.client.latest(0.01))
        gate.set()
        seen = []
        while item := self.client.latest(0.5):
            frames, row, dense, _ = item
            np.testing.assert_allclose(dense, frames["head"].depth + 0.1, atol=1e-5)
            self.assertEqual(row[0], frames["head"].stamp)
            seen.append(row[0])
        self.assertEqual(seen[-1], 3)
        self.assertNotIn(1, seen)
        self.assertEqual(self.client.sent, {})

    def test_lost_exposure_needs_no_retry(self):
        with patch.object(self.client.publisher, "publish"):
            self.client.publish({"head": self.frame}, np.zeros(14))
        start = monotonic()
        self.client.idle(0.1)
        self.assertLess(monotonic() - start, 0.5)
        self.client.publish({"head": self.frame}, np.ones(14))
        self.client.idle(1)
        self.assertEqual(self.client.latest(0)[1][0], 1)

    def test_model_error_is_reported_and_never_returns_sensor_depth(self):
        def fail(frame):
            raise ValueError("no inference")

        self.model = fail
        self.client.publish({"head": self.frame}, np.zeros(14))
        with self.assertRaisesRegex(ValueError, "no inference"):
            self.client.latest(1)

    def test_dead_node_is_reported(self):
        self.client.proc.poll = lambda: 1
        with self.assertRaisesRegex(RuntimeError, "已退出"):
            self.client.latest(0.01)


if __name__ == "__main__":
    unittest.main()
