"""Offline service and fail-closed camera tests. No device subscriptions."""

import importlib.util
import mmap
import time
import unittest
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from tests.test_scene import Synthetic


@unittest.skipUnless(importlib.util.find_spec("x1_rua_interfaces"), "requires native/rua_ros.sh")
class PipelineTests(unittest.TestCase):
    def test_idle_scene_uses_the_world_model_before_any_task(self):
        from contextlib import ExitStack
        from functools import partial

        from x1_rua.l0.planner import Planner
        from x1_rua.l1.tracking import project_scene
        from x1_rua.physical import PhysicalState
        from x1_rua.ros2.processors import ObjectFusion, WorldModel, track

        sensor = Synthetic()
        row = np.tile([0, 0.05, -0.10, 0.05, 0, 0, 1.0], 2)

        def capture(state, *, after):
            raw = sensor.frame("head")
            head = replace(raw, depth_source="lingbot", sensor_depth=raw.depth.copy())
            head.inference_ms = 0
            return {"head": head}, row

        graph = SimpleNamespace(
            pointcloud=partial(project_scene, Planner().kin), tracker=track, world_model=WorldModel(),
            object_fusion=ObjectFusion(), sam3=lambda rgb: np.zeros(rgb.shape[:2], bool),
        )
        device = SimpleNamespace(
            graph=graph, cameras=SimpleNamespace(frame=sensor.frame, decision_frame=capture), state=Mock(),
        )
        physical = PhysicalState(device)
        with ExitStack() as stack:
            physical.observe(stack)
            stack.callback(physical.close)
            frame = physical.scene.current()
            self.assertTrue(frame.world.fixtures)
            self.assertFalse(frame.items)
            self.assertIsNone(physical.watch)
            deadline = time.monotonic() + 2
            while physical.display.live is None and time.monotonic() < deadline:
                time.sleep(0.01)
            shown = physical.display.live
            self.assertEqual(shown.source, "scene")
            self.assertTrue(shown.scene.world.fixtures)
            self.assertEqual(shown.stamp, shown.scene.raw.stamp)
            np.testing.assert_array_equal(shown.scene.row, row)

    def test_shared_slot_rejects_wrong_version_or_length_and_detaches(self):
        from x1_rua.ros2.local import CAPACITY, read, write

        with mmap.mmap(-1, CAPACITY) as slot:
            size = write(slot, 11, np.arange(2048))
            result = read(slot, 11, size)
            with self.assertRaises(ValueError):
                read(slot, 12, size)
            with self.assertRaises(ValueError):
                read(slot, 11, size + 1)
            write(slot, 12, np.zeros(2048))
            np.testing.assert_equal(result, np.arange(2048))

    def test_stalled_network_never_relabels_or_reuses_sensor_buffer(self):
        from x1_rua.ros2.pipeline import Stream

        camera = Synthetic()
        active = Event()
        active.set()
        sequence = []

        def capture(state):
            frame = replace(camera.frame("head"), depth_source="sensor")
            sequence.append(frame)
            return {"head": frame}, state()

        device = SimpleNamespace(cameras=SimpleNamespace(decision_frame=capture), state=lambda: np.zeros(14))
        gate = Event()
        graph = Mock(active=active)

        sent = []
        graph.lingbot_depth.publish = lambda frames, row: sent.append((frames, row))

        def latest(timeout):
            if not sent:
                time.sleep(0.005)
                return None
            if len(sequence) == 1:
                frames, row = sent.pop()
                return frames, row, frames["head"].depth + 0.1, 1.0
            if not gate.wait(2):
                raise RuntimeError("stalled")
            raise ValueError("no inference")

        graph.lingbot_depth.latest = latest
        stream = Stream(device, graph)
        try:
            head = stream.frame("head")
            self.assertEqual(head.depth_source, "lingbot")
            self.assertEqual(head.received, sequence[0].received)
            self.assertAlmostEqual(head.depth[0, 0], 0.81)
            self.assertIs(stream.seen()[0], head)
            stream.sensor.rates = lambda: {"head": 30.0}
            self.assertEqual(stream.rates(), {"head": 30.0})
            stream.invalidate()
            with self.assertRaises(ValueError):
                stream.frame("head")
            gate.set()
            with stream.cv:
                self.assertTrue(stream.cv.wait_for(lambda: bool(stream.error), timeout=1))
                self.assertIsNone(stream.last)
            self.assertIsNone(stream.seen())
            graph.publish_camera.assert_called_once()
        finally:
            gate.set()
            stream.close()

    def test_stale_prediction_rejected_before_projection(self):
        from x1_rua.ros2.pipeline import SceneInputs

        graph = Mock()
        stage = SceneInputs(graph, Event(), Synthetic().frame("head").rgb)
        self.addCleanup(stage.close)
        for source, age in (("lingbot", 1.0), ("sensor", 0.0)):
            head = replace(Synthetic().frame("head"), received=time.monotonic() - age, depth_source=source)
            with self.assertRaises(ValueError):
                stage.observe(Mock(), head, np.zeros(14), {}, {}, 1)
        graph.pointcloud.assert_not_called()
        graph.world_model.assert_not_called()

    def test_station_task_cannot_replace_sdk_session(self):
        from x1_rua.l0.device import X1
        from x1_rua.station.task import StationTask

        device = object.__new__(X1)
        sdk = device.robot = object()
        task = StationTask("test", SimpleNamespace(device=device, graph=object()))
        self.assertIs(device.robot, sdk)
        self.assertIs(device.task, task)

    def test_stroke_search_stops_when_the_grip_changes_but_not_on_age_alone(self):
        from x1_rua.l0.device import Paused
        from x1_rua.l0.geometry import World
        from x1_rua.l0.kinematics import DEFAULT_TCP_OFFSET
        from x1_rua.l1.tracking import SceneFrame
        from x1_rua.station.shake import StationShake

        item = {"center": (0.6, 0.3, 0.4), "size": (0.07, 0.07, 0.2), "attached": "left", "visible": True}
        table = SimpleNamespace(center=np.zeros((1, 3)), half=np.array([1, 1, 0.1]))
        world = World(table, (), None, {"left": ("A", np.eye(4), item["size"])})
        frame = SceneFrame(1, time.monotonic() - 5, 0, np.zeros(14), None, None, {"A": item}, world)
        scene = SimpleNamespace(
            frame=replace(frame, seq=2), closing=lambda: False, current=lambda: frame, inputs=object(),
            pickup_items={"left": item},
        )
        robot = Mock(live_scene=scene, goals={})
        tcp = robot.pose.return_value = np.eye(4)
        tcp[:3, 3] = item["center"] + DEFAULT_TCP_OFFSET
        shake = StationShake(SimpleNamespace(robot=robot, abort=Event()), {"joints": []})

        def planning(*args, cancelled, timeout):
            self.assertFalse(cancelled())
            scene.frame = replace(scene.frame, world=SimpleNamespace(held={}))
            self.assertTrue(cancelled())
            raise Paused()

        shake.robot.graph.shake_planner.side_effect = planning
        with self.assertRaisesRegex(ValueError, "持物或手臂状态改变"):
            shake._place()
        item["center"] = (0.6, 0.3, 0.21)
        tcp[:3, 3] = item["center"] + DEFAULT_TCP_OFFSET
        with self.assertRaisesRegex(ValueError, "先提起来"):
            shake._place()
