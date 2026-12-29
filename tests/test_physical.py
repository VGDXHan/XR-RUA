"""Connection-scoped state with in-memory feedback. No ROS, SDK, simulator or network."""

import os
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from x1_rua.l0.device import X1
from x1_rua.l0.geometry import World
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.object_model import model_of
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import Attachment, Scene
from x1_rua.l1.tracking import SceneFrame
from x1_rua.physical import PhysicalState
from x1_rua.station.motion import Motion
from x1_rua.station.scene import StationScene


class PhysicalTests(unittest.TestCase):
    def setUp(self):
        self.idle = Event()

        def capture(scene):
            scene.inputs = SimpleNamespace(close=lambda: None)
            Scene.capture(scene)

        def capture_frames(scene, device):
            if scene.finds is None:
                self.idle.set()
            scene.stop.wait(0.01)
            head = SimpleNamespace(stamp=monotonic(), received=monotonic())
            return {"head": head}, device.state(), head

        def observe(scene, kin, head, row, tracks, held, segment, completion, seq, *, relations):
            return SceneFrame(seq, head.received, head.stamp, row, None, None, {}, World(None, (), None, held))

        self.enterContext(patch.object(StationScene, "capture", capture))
        self.enterContext(patch.object(StationScene, "capture_frames", capture_frames))
        self.enterContext(patch.object(StationScene, "observe", observe))
        self.row = np.zeros(14)
        self.row[6] = 0.4
        self.effort = -0.25
        d = self.device = object.__new__(X1)
        d.feedback, d.cameras = Mock(), Mock()
        d.graph = SimpleNamespace(planner=object())
        d.lock = d.robot = None
        d.state = lambda: self.row.copy()
        d.gripper_frames = lambda arm: [
            SimpleNamespace(received=monotonic() + dt, position=self.row[6] * 1.53, effort=self.effort)
            for dt in (-0.1, -0.05, 0.0)
        ]
        d.state_with_grippers = lambda: (d.state(), {"left": d.gripper_frames("left")})
        d.activate, d.send_tick = Mock(), Mock()
        self.physical = d.physical = PhysicalState(d)
        self.addCleanup(d.close)
        self.notices = []
        self.physical.notify = self.notices.append
        self.model = SimpleNamespace(answer=Mock(return_value="请现场确认。"))

    def start(self):
        robot = Robot(self.device, "测试", Event(), None, Mock(), Mock())
        self.device.bind_station(robot, object())
        robot.identify = SimpleNamespace(model=self.model)
        self.device.queues = Motion(robot)
        return robot

    def hold(self):
        robot = self.start()
        scene = robot.live_scene
        scene.trackers["O1"] = SimpleNamespace(label="杯子", on_selection=robot.emit)
        scene.homes["O1"], scene.last_homes["O1"] = (0.7, 0.1, 0.2), (0.75, 0.2, 0.2)
        scene.pickup_items["left"] = {"center": scene.last_homes["O1"]}
        geometry = geometry_from_item(dict(shape="cylinder", size=(0.07, 0.07, 0.15)))
        scene.held["left"] = Attachment("O1", np.eye(4), geometry, 1, monotonic())
        scene.relation_version = 1
        self.physical.targets["left"] = 0.2
        robot.felt.add("left")
        return robot

    def end(self, robot):
        self.device.end()
        self.physical.detach(robot)

    def test_restore_tracks_before_task_without_control_then_keeps_current_scene(self):
        import tempfile
        from pathlib import Path

        from x1_rua.conversation import Conversation
        from x1_rua.l0.camera import Frame
        from x1_rua.restore import restore_session
        from x1_rua.session_state import Snapshot

        rgb = np.zeros((72, 128, 3), np.uint8)
        mask = np.zeros(rgb.shape[:2], bool)
        mask[20:50, 65:90] = True
        rgb[mask] = 255

        def frames(scene, device):
            scene.stop.wait(.01)
            head = Frame(rgb, monotonic())
            return {"head": head}, device.state(), head

        def observe(scene, kin, head, row, tracks, held, segment, completion, seq, *, relations):
            scene.display_tracks = tracks
            items = {key: dict(label=tr.label, visible=True, depth_source="lingbot",
                               center=(.62, .05, .22), size=(.06, .06, .1)) for key, tr in tracks.items()}
            return SceneFrame(seq, monotonic(), head.stamp, row, None, None, items, World(None, (), None, held), raw=head)

        self.enterContext(patch.object(StationScene, "capture_frames", frames))
        self.enterContext(patch.object(StationScene, "observe", observe))
        self.device.graph.sam3 = Mock(return_value=[(mask, .85)])
        self.device.begin = Mock(side_effect=AssertionError("no SDK session on restore"))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        saved = Conversation(root)
        saved.start_task(root, "找杯子")
        saved.record(1, {}, {}, Snapshot({"cameras": {"head": {"stamp": 1}}},
                     {"O8": dict(label="杯子", query="cup", last_seen=1)},
                     {"head": rgb}, {"O8": np.roll(mask, -50, axis=1)}))
        saved.end_task("有杯子", "task")
        saved.close()
        chat = Conversation(root, saved.id)
        self.addCleanup(chat.close)
        self.model.answer.return_value = '{"O8":[1]}'
        text = restore_session(chat, self.device, self.model, Event(), self.notices.append)
        self.assertIn("已恢复 1", text)
        self.device.begin.assert_not_called()
        self.device.send_tick.assert_not_called()
        self.device.activate.assert_not_called()
        original = self.physical.scene
        next_robot = self.start()
        try:
            self.assertIs(next_robot.live_scene, original)
            self.assertEqual(chat.ids.public("O1"), "O8")
            self.assertEqual(original.current().items["O1"]["center"], (.62, .05, .22))
            chat.checkpoint(self.physical)
        finally:
            self.end(next_robot)

    def test_connection_observes_without_control_and_first_task_owns_its_epoch(self):
        display_frame = Event()

        def capture_frames(scene, device):
            scene.stop.wait(0.01)
            head = SimpleNamespace(stamp=monotonic(), rgb=np.zeros((8, 10, 3), np.uint8))
            return {"head": head}, device.state(), head

        def observe(scene, kin, head, row, tracks, held, segment, completion, seq, *, relations):
            world = World(None, (), None, {})
            return SceneFrame(seq, monotonic(), head.stamp, row, np.empty((0, 3)), np.empty((0, 3)), {}, world)

        self.enterContext(patch.object(StationScene, "capture_frames", capture_frames))
        self.enterContext(patch.object(StationScene, "observe", observe))
        state = self.physical
        self.device._station = ExitStack()
        state.observe(self.device._station)
        idle, display = state.scene, state.display
        callback = display.callback

        def receive(packet):
            callback(packet)
            if packet:
                display_frame.set()

        display.callback = receive
        self.assertTrue(display_frame.wait(2))
        self.assertIsNone(state.watch)
        self.assertIsNone(state.initial)
        self.assertIsNone(idle.finds)
        self.assertIsNone(self.device.queues)
        self.assertEqual(display.live.scene.world.fixtures, ())
        self.row[0] = 0.3
        robot = self.start()
        self.assertFalse(idle.threads[0].is_alive())
        self.assertIsNot(state.scene, idle)
        home = np.tile(X1.home_joints, (2, 1))
        np.testing.assert_equal(state.initial.reshape(2, 7)[:, :6], home)
        np.testing.assert_equal(robot.initial.reshape(2, 7)[:, :6], home)
        self.assertEqual(robot.state().left.joints[0], 0.3)
        self.end(robot)
        display_frame.clear()
        self.assertTrue(display_frame.wait(2))
        self.assertIs(state.scene.robot.perception, display)
        self.device.close()
        self.assertFalse(display.worker.is_alive())
        self.device.activate.assert_not_called()
        self.device.send_tick.assert_not_called()

    def test_cancel_preserves_tracking_and_hold_but_releases_task_workers(self):
        robot = self.hold()
        scene, first = robot.live_scene, robot.initial.copy()
        body, tracker, finds = scene.held["left"], scene.trackers["O1"], scene.finds
        robot.coordinator.sent["left"] = np.ones(6)
        robot.cancel.set()
        self.end(robot)
        self.assertIsNone(robot.live_scene)
        self.assertIsNone(self.device.queues)
        self.assertIsNone(self.device.task)
        self.assertIsNone(tracker.on_selection)
        self.assertFalse(robot.coordinator.thread.is_alive())
        self.assertTrue(self.idle.wait(1))
        self.assertIsNone(scene.finds)
        self.assertTrue(self.physical.watch.thread.is_alive())

        self.row[0] = 0.5
        next_robot = self.start()
        self.assertIs(next_robot.live_scene, scene)
        self.assertIsNot(scene.finds, finds)
        self.assertIs(scene.trackers["O1"], tracker)
        self.assertIs(scene.held["left"], body)
        self.assertEqual(scene.homes["O1"], (0.7, 0.1, 0.2))
        self.assertEqual(scene.pickup_items["left"]["center"], scene.last_homes["O1"])
        np.testing.assert_equal(next_robot.initial, first)
        np.testing.assert_equal(next_robot.coordinator.sent["left"], np.ones(6))
        self.assertEqual(next_robot.state().left.joints[0], 0.5)
        self.assertEqual(next_robot.goals["left"], 0.2)
        self.assertTrue(next_robot.state().left.holding)
        self.end(next_robot)
        self.device.activate.assert_not_called()
        self.device.send_tick.assert_not_called()

    def test_local_alert_precedes_background_analysis_and_does_not_start_a_task(self):
        robot = self.hold()
        self.end(robot)
        frame = SimpleNamespace(raw=SimpleNamespace(rgb=np.zeros((4, 5, 3), np.uint8)))
        self.physical.scene.fresh = lambda: frame
        started, resume, delivered = Event(), Event(), Event()

        def respond(messages, cancel, *, timeout):
            started.set()
            resume.wait(2)
            return "无法确定是否掉落。"

        def notify(line):
            self.notices.append(line)
            if line.startswith("持物分析"):
                delivered.set()

        self.physical.notify = notify
        self.model.answer.side_effect = respond
        self.effort = -0.01
        self.assertTrue(started.wait(2))
        self.assertEqual(len(self.notices), 1)
        self.assertIn("持物告警 · left 杯子", self.notices[0])
        self.assertEqual(self.physical.alerts(), self.notices)
        messages, cancel = self.model.answer.call_args.args
        self.assertIs(cancel, self.physical.closed)
        self.assertEqual(messages[1]["content"][1]["type"], "image_url")
        resume.set()
        self.assertTrue(delivered.wait(1))
        self.assertIn("无法确定是否掉落。", self.notices[-1])
        self.assertIsNone(self.device.queues)
        self.device.activate.assert_not_called()
        self.device.send_tick.assert_not_called()

    def test_bind_reaches_the_shared_world_without_sending_a_command(self):
        def observe(scene, kin, head, row, tracks, held, segment, completion, seq, *, relations):
            state = scene.robot.state().left
            items = {key: {"label": "球", "visible": not held, "shape": "sphere",
                           "size": (state.width_m,) * 3, "center": state.at,
                           "attached": "left" if held else None, "depth_source": "lingbot"}
                     for key in tracks}
            return SceneFrame(seq, head.received, head.stamp, row, None, None, items, World(None, (), None, held))

        self.enterContext(patch.object(StationScene, "observe", observe))
        self.effort = -.4
        robot = self.start()
        self.addCleanup(self.end, robot)
        scene = robot.live_scene
        with scene.cv:
            scene.trackers["O1"] = SimpleNamespace(label="球", query="ball", on_selection=None)
        result = self.device.queues.bind("left", "O1")
        self.assertEqual(result["attached"], "O1")
        self.assertEqual(scene.current().world.held["left"][0], "O1")
        self.assertEqual(scene.tracked_object("O1")["attached"], "left")
        self.assertIsNone(scene.tracked_object("O1")["last_pickup_center"])
        self.device.activate.assert_not_called()
        self.device.send_tick.assert_not_called()

    def test_release_during_capture_discards_the_old_frame_even_when_both_hands_end_empty(self):
        ready, resume = Event(), Event()
        seen = []

        def observe(scene, kin, head, row, tracks, held, segment, completion, seq, *, relations):
            if seq == 1:
                ready.set()
                resume.wait(2)
            return SceneFrame(seq, head.received, head.stamp, row, None, None, {}, World(None, (), None, held))

        self.enterContext(patch.object(StationScene, "observe", observe))
        self.enterContext(patch.object(StationScene, "on_frame", lambda _, frame: seen.append(frame.seq)))
        robot = self.start()
        self.addCleanup(self.end, robot)
        scene = robot.live_scene
        self.assertTrue(ready.wait(2))
        with scene.cv:
            geometry = geometry_from_item(dict(shape="box", size=(.05, .05, .1)))
            scene.held["left"] = Attachment("O1", np.eye(4), geometry, 1, monotonic())
            scene.relation_version = 1
            scene.release("left", None)
        resume.set()
        frame = scene.current()
        self.assertNotIn(1, seen)
        self.assertEqual(frame.relations.version, 2)
        self.assertFalse(frame.world.held)
        self.assertIsNone(frame.relations.releases["O1"].pose)

    def test_binding_follows_measured_wrist_and_requires_release_in_next_task(self):
        robot = self.start()
        self.effort = -0.4
        scene = robot.live_scene
        item = {"label": "杯子", "shape": "cylinder", "visible": True,
                "size": (0.07, 0.07, 0.15), "center": robot.state().left.at}
        with scene.cv:
            scene.trackers["O1"] = SimpleNamespace(label="杯子", on_selection=None)
            scene.frame = SimpleNamespace(items={"O1": item}, world=SimpleNamespace(held={}),
                                          received=monotonic(), stamp=monotonic())
            scene.rpc(scene.generation, "attach", "O1", arm="left")
        first = scene.held_bodies(self.row)["O1"]["center"]
        self.end(robot)

        self.row[0] += 0.2
        self.effort = -0.25
        next_robot = self.start()
        self.assertTrue(next_robot.state().left.holding)
        center = scene.held_bodies(self.row)["O1"]["center"]
        self.assertGreater(np.linalg.norm(np.subtract(center, first)), 0.03)
        with self.assertRaisesRegex(ValueError, "确认已放稳并松爪"):
            scene.rpc(scene.generation, "detach", "O1", arm="left")
        self.row[6] = 1.0
        scene.rpc(scene.generation, "detach", "O1", arm="left")
        self.assertFalse(scene.held)
        np.testing.assert_allclose(scene.homes["O1"], first)
        np.testing.assert_allclose(scene.released["O1"][1], center)
        event = scene.relation_snapshot().releases["O1"]
        self.assertEqual((event.binding_id, event.version), (1, 2))
        np.testing.assert_allclose(event.pose[:3, 3], center)
        self.end(next_robot)

    def test_refinement_changes_local_geometry_without_rebinding_either_arm(self):
        robot = self.hold()
        self.addCleanup(self.end, robot)
        scene = robot.live_scene
        with scene.cv:
            left = scene.held["left"]
            right = replace(left, key="O2", binding_id=2)
            scene.held["right"] = right
            scene.relation_version = 2
            before = scene.relation_snapshot()
            kin = robot.plan.kin
            flange = kin.fk_and_jacobian("left", self.row[:6], tcp_offset=None)[0]
            shift = (0., 0., -.03)
            center = flange[:3, 3] + flange[:3, :3] @ shift
            geometry = replace(geometry_from_item(dict(shape="cylinder", size=(.07, .07, .21))), revision=2)
            item = dict(center=center, center_offset=shift, label="杯子", geometry=geometry, source="attached",
                        size=(.06, .06, .21), rim_radius=.035)
            model = model_of("O1", scene.trackers["O1"], item, 4, 3., flange[:3, :3], np.empty((0, 3)))
            models = {"O1": model, "O2": SimpleNamespace(geometry=right.geometry)}
            refined = before.refined(models, kin, self.row)
            self.assertIs(refined.refined(models, kin, self.row), refined)
            self.assertEqual(refined.version, 3)
            self.assertEqual(before.held["left"].geometry_revision, 1)
            self.assertIs(before.held["right"], refined.held["right"])
            self.assertEqual(refined.held["left"].binding_id, left.binding_id)
            self.assertEqual(refined.held["left"].bound_stamp, left.bound_stamp)
            self.assertEqual(refined.held["left"].size, geometry.size)
            np.testing.assert_allclose(refined.held["left"].local[:3, 3], shift, atol=1e-9)
            np.testing.assert_array_equal(left.local, np.eye(4))
            self.physical.warnings["left"] = (left, "待确认")
            scene._accept_refinements(SimpleNamespace(relations=refined, items={"O1": item}))
            self.assertEqual(self.physical.alerts(), ["待确认"])
            self.assertEqual(scene.homes, before.homes)
            self.assertEqual(scene.pickup_items["left"]["center"], before.last_homes["O1"])
            self.assertEqual(scene.pickup_items["left"]["size"], item["size"])
            self.assertEqual(scene.pickup_items["left"]["rim_radius"], .035)
            self.assertEqual(scene.relation_version, 3)
            self.assertIs(scene.held["left"].geometry, geometry)
            scene.held.pop("right")

    def test_release_forgets_only_the_confirmed_binding_and_home_rebases_the_start(self):
        robot = self.hold()
        self.end(robot)
        scene = self.physical.scene
        geometry = geometry_from_item(dict(shape="box", size=(0.1, 0.1, 0.2)))
        scene.held["right"] = Attachment("O2", np.eye(4), geometry, 2, monotonic())
        scene.relation_version = 2
        self.physical.released({"left"})
        self.assertEqual(set(scene.held), {"right"})
        self.assertFalse(scene.pickup_items)
        self.assertFalse(scene.released)
        manual = scene.relation_snapshot().releases["O1"]
        self.assertIsNone(manual.pose)
        self.assertEqual((manual.version, manual.binding_id), (3, 1))
        self.assertIn("O1", scene.homes)
        self.row[0] = 0.02
        self.physical.home()
        self.assertFalse(scene.held)
        self.assertFalse(self.physical.targets)
        self.assertFalse(self.physical.felt)
        np.testing.assert_equal(self.physical.initial.reshape(2, 7)[:, :6], np.tile(X1.home_joints, (2, 1)))

    def test_control_session_releases_sdk_and_lock_but_retains_last_gripper_command(self):
        robot = self.hold()
        self.end(robot)
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_RUNTIME_DIR=directory))
        self.device.begin(Event())
        self.assertEqual(self.device.gripper_targets, {"left": 0.2})
        sdk = self.device.robot = Mock()
        self.device.gripper_targets["left"] = 1.0
        self.device.end()
        self.assertEqual(self.physical.targets, {"left": 1.0})
        self.assertIsNone(self.device.gripper_targets)
        self.assertIsNone(self.device.lock)
        self.assertIsNone(self.device.robot)
        sdk.close.assert_called_once()
        self.device.cameras.invalidate.assert_called_once()

    def test_explicit_spout_observation_stays_with_grasp_across_tasks(self):
        robot = self.hold()
        robot.live_scene.pickup_items["left"].update(spout=(90.0, ""), spout_feature="strainer")
        self.end(robot)
        next_robot = self.start()
        self.assertAlmostEqual(self.device.queues.spout("O1"), np.pi / 2)
        self.model.answer.assert_not_called()
        self.end(next_robot)

    def test_disconnect_cancels_analysis_without_reissuing_commands(self):
        robot = self.hold()
        self.end(robot)
        started, ended = Event(), Event()

        def respond(messages, cancel, *, timeout):
            started.set()
            cancel.wait(2)
            ended.set()

        self.model.answer.side_effect = respond
        self.device.gripper_frames = Mock(side_effect=RuntimeError("反馈过期"))
        self.assertTrue(started.wait(1))
        self.device.close()
        self.assertTrue(ended.wait(1))
        self.assertEqual(len(self.notices), 1)
        self.assertIn("反馈过期", self.notices[0])
        self.assertFalse(self.physical.watch.thread.is_alive())
        self.assertFalse(self.physical.scene.threads[0].is_alive())
        fresh = PhysicalState(self.device)
        self.assertIsNone(fresh.scene)
        self.assertIsNone(fresh.initial)
        self.assertFalse(fresh.targets)
        self.device.activate.assert_not_called()
        self.device.send_tick.assert_not_called()
