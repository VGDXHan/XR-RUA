"""Offline workbench and history display tests. No device or service access."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.kernel_fixture import run_session
from tests.test_rua import FakeDevice, Responses
from tests.test_scene import Synthetic
from x1_rua.agent.context import ContextBuilder
from x1_rua.config import CAMS
from x1_rua.l0.planner import Planner
from x1_rua.l1.perception_view import PerceptionRenderer, render_overlay
from x1_rua.l1.robot import Robot
from x1_rua.l1.tracking import Tracker, observe
from x1_rua.tasks.cocktail import Cocktail


class PerceptionViewTests(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.cam = self.device.cameras = Synthetic()
        self.head = self.cam.frame("head")
        self.kin = Planner().kin
        self.mask = self.head.rgb[:, :, 0] > 0
        self.other = np.roll(self.mask, 80, axis=1)
        self.head.depth[self.other] = self.head.depth[self.mask]
        self.matches = [(self.mask, 0.96), (self.other, 0.78)]
        self.segment = Mock(return_value=self.matches)

    def snapshot(self, *, at=(180, 150)):
        tracker = Tracker("透明塑料杯", at=at)
        tracker.preview_enabled = True
        tracker.on_selection = self.emit = Mock()
        trackers = {"O4": tracker}
        scene = observe(self.kin, self.head, self.device.state(), trackers, {}, self.segment, None, 9)
        packet = PerceptionRenderer.snapshot(scene, self.head, trackers, "scene", 3)
        return packet, tracker

    def test_render_and_archive_match_preserve_pixels_and_target_id(self):
        original = self.head.rgb.copy()
        packet, tracker = self.snapshot()
        self.segment.assert_called_once()
        self.assertEqual(packet.detections[0]["selected_rank"], 1)
        self.assertEqual(packet.detections[0]["candidate_count"], 2)
        self.assertEqual(packet.detections[0]["prompt_mode"], "text")
        self.assertEqual(packet.detections[0]["target"], "O4")
        visible = render_overlay(self.head.rgb, packet.detections)
        all_masks = render_overlay(self.head.rgb, packet.detections, show_all=True)
        self.assertFalse(np.array_equal(visible, original))
        self.assertFalse(np.array_equal(visible, all_masks))
        np.testing.assert_array_equal(self.head.rgb, original)
        np.testing.assert_array_equal(tracker.mask, self.mask)
        archive = [self.emit.call_args.kwargs]
        np.testing.assert_array_equal(render_overlay(original, archive, show_all=True), all_masks)
        # The archived target number stays independent of SAM rank and the live O4 handle.
        archive[0]["num"] = 2
        self.assertFalse(np.array_equal(render_overlay(original, archive), visible))

    def test_selection_override_and_optical_flow_never_reuse_old_candidates(self):
        packet, tracker = self.snapshot(at=(260, 150))
        self.assertEqual(packet.detections[0]["selected_rank"], 2)
        self.assertEqual(packet.detections[0]["score"], 0.78)
        shifted = np.roll(self.other, 4, axis=1)
        with patch.object(tracker, "_propagate", return_value=shifted):
            tracker.update(self.head, self.head.rgb[:, :, 0], self.segment, tracker.detected + 0.1)
        self.segment.assert_called_once()
        self.assertEqual(tracker.preview[0], "flow")
        self.assertEqual(len(tracker.preview[1]), 1)
        self.assertIs(tracker.preview[2], shifted)
        self.assertEqual(len(packet.detections[0]["candidates"]), 2)
        self.assertIsNone(
            PerceptionRenderer.snapshot(
                packet.scene,
                replace(self.head, stamp=self.head.stamp + 0.01),
                {"O4": tracker},
                "scene",
                5,
            )
        )

    def test_no_candidates_do_not_invent_score_or_boxes(self):
        self.segment.return_value = []
        packet, _ = self.snapshot()
        self.assertIsNone(packet.detections[0]["score"])
        np.testing.assert_array_equal(render_overlay(packet.head, packet.detections), self.head.rgb)

    def test_scene_archive_matches_actual_request_and_skips_duplicates(self):
        first, tracker = self.snapshot()
        self.cam.decision_frame = Mock(side_effect=AssertionError("no new capture"))
        robot = Robot(self.device, "test", Event(), self.segment, Mock(), Mock())
        robot.emit = emit = Mock()
        robot.perception = PerceptionRenderer(Mock(), self.kin)
        task = Cocktail("test", robot)
        ctx = ContextBuilder(robot, task, "test", {})
        scene = first.scene
        live = robot.live_scene = SimpleNamespace(held={}, 
            cv=Condition(),
            summary=lambda: "",
            fresh=lambda: scene,
            preview=first,
            camera_frames={"head": self.head, "left_wrist": self.head},
        )
        ctx.build(None, turn=2, variables={}, selected=("head",))
        self.assertEqual([e.args[0] for e in emit.call_args_list], ["camera_geometry"])
        with patch.object(tracker, "_propagate", return_value=self.mask):
            scene = observe(
                self.kin, self.head, self.device.state(), {"O4": tracker}, {}, self.segment, None, 10
            )
        live.preview = robot.perception.snapshot(scene, self.head, {"O4": tracker}, "scene", 3)
        ctx.build(None, turn=3, variables={}, selected=("left_wrist",))
        self.assertEqual(emit.call_count, 2)
        request = ctx.build(None, turn=4, variables={}, selected=("head",))
        self.assertEqual(emit.call_args.args, ("track_selection",))
        fields = emit.call_args.kwargs
        self.assertEqual(fields["pose_sample_ns"], request.sampled_ns)
        self.assertEqual(fields["prompt_mode"], "flow")
        self.assertEqual(fields["candidate_count"], 1)
        self.assertEqual(fields["num"], 1)
        self.assertIsNone(fields["query"])
        self.segment.assert_called_once()
        self.cam.decision_frame.assert_not_called()

    def test_worker_drops_backlog_and_draws_only_supplied_path(self):
        first, _ = self.snapshot()
        delivered = []
        entered, release, received = Event(), Event(), Event()

        def show(packet):
            if packet is None:
                return
            delivered.append(packet)
            if len(delivered) == 1:
                entered.set()
                release.wait(2)
            else:
                received.set()

        rows = np.zeros((12, 6))
        rows[:, 0] = np.linspace(0, 0.2, len(rows))
        with PerceptionRenderer(show, self.kin) as worker:
            worker.offer(first)
            self.assertTrue(entered.wait(3))
            for turn in range(4, 20):
                worker.offer(replace(first, turn=turn), "left", rows)
            release.set()
            self.assertTrue(received.wait(3))
        self.assertFalse(worker.worker.is_alive())
        self.assertEqual([p.turn for p in delivered], [3, 19])
        self.assertEqual([p.route_arm for p in delivered], [None, "left"])
        self.assertEqual(delivered[0].stamp, first.scene.stamp)
        self.assertEqual(delivered[0].received, first.scene.received)
        self.assertIsNone(delivered[0].path)
        self.assertEqual(delivered[1].path.shape, (12, 3))
        for packet in delivered:
            points, colors = packet.cloud
            self.assertEqual(len(points), len(colors))
            self.assertLessEqual(len(points), len(first.scene.xyz))

    def test_read_only_decision_preview_uses_existing_capture_and_same_request(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cam.decision_frame = Mock(return_value=({c: self.head for c in CAMS}, self.device.state()))
        delivered = Event()
        packets = []

        def show(packet):
            packets.append(packet)
            if packet is not None:
                delivered.set()

        def start(path):
            self.assertEqual(path.parent, root)
            raise RuntimeError("UI callback failed")

        policy = Responses("pass")
        policy.segment = self.segment
        invoke = policy.generate

        def generate(*args):
            self.assertTrue(delivered.wait(3))
            return invoke(*args)

        policy.generate = generate
        run_session(
            self.device,
            "test",
            Event(),
            policy,
            Mock(),
            Mock(),
            max_turns=1,
            log_root=root,
            on_session=start,
            draw_perception=show,
        )
        self.cam.decision_frame.assert_called_once()
        self.assertEqual(self.segment.call_count, 2)
        self.assertEqual(packets[0].source, "initial")
        self.assertEqual([obj["num"] for obj in packets[0].detections], [1, 2])
        self.assertIsNone(packets[-1])
        self.assertFalse(self.device.calls)
        self.assertNotIn("candidate_count", str(policy.requests))
