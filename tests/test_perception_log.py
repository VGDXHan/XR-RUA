"""Offline checks for evidence from the actual camera, segmentation and tracking calls."""

import json
import tempfile
import unittest
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock
from zlib import decompress

import numpy as np
from PIL import Image

from tests.kernel_fixture import run_session
from tests.test_rua import FakeDevice, Responses
from tests.test_scene import Synthetic
from x1_rua.agent.events import read_events
from x1_rua.config import CAMS
from x1_rua.l0.camera import Frame
from x1_rua.l1.perception_log import log_cameras
from x1_rua.l1.tracking import Tracker
from x1_rua.l1.vision import Vision
from x1_rua.model import message


class PerceptionLogTests(unittest.TestCase):
    def test_model_geometry_matches_exact_encoded_size(self):
        rgb = np.zeros((720, 1280, 3), np.uint8)
        sizes = []
        actual = message("user", "head", [rgb], image_sizes=sizes)
        self.assertEqual(actual, message("user", "head", [rgb]))
        payload = actual["content"][1]["image_url"]["url"]
        with Image.open(BytesIO(b64decode(payload.split(",")[1]))) as image:
            self.assertEqual(sizes, [image.size])
        emit = Mock()
        frames = {"head": Frame(rgb, 12.3)}
        log_cameras(
            emit, 2, 456, frames, ["head"], sizes, [], source="initial", timing={}, selections=[]
        )
        info = emit.call_args.kwargs["cameras"]["head"]
        self.assertEqual(info["source_size_px"], (1280, 720))
        self.assertEqual(info["model_size_px"], info["source_size_px"])
        np.testing.assert_array_equal(info["model_to_source_scale"], [1, 1])
        np.testing.assert_array_equal(info["model_to_source_offset_px"], [0, 0])

    def test_first_observation_distinguishes_misses_and_archives_original_masks(self):
        camera = Synthetic()
        frame = camera.frame("head")
        gray = frame.rgb[:, :, 0]
        mask = gray > 0
        second = np.roll(mask, 20, axis=1)
        for at, expected, hits in (
            (None, "ambiguous", None),
            ((999, 999), "out_of_bounds", 0),
            ((40, 120), "no_hit", 0),
            ((185, 150), "multiple_hits", 2),
            ((165, 150), "tracked", 1),
        ):
            with self.subTest(at=at):
                segment = Mock(return_value=[(second, 0.94), (mask, 0.81)])
                tracker = Tracker("杯", at=at)
                tracker.on_selection = emit = Mock()
                item = tracker.update(frame, gray, segment, 1)
                self.assertEqual(bool(item), expected == "tracked")
                segment.assert_called_once()
                tracker.update(frame, gray, segment, 2)
                emit.assert_called_once()
                data = json.loads(json.dumps(emit.call_args.kwargs))
                self.assertEqual(data["status"], expected)
                self.assertEqual(data["hit_count"], hits)
                self.assertEqual(data["prompt_mode"], "text")
                self.assertEqual(data["at_role"], None if at is None else "candidate_filter")
                self.assertEqual(data["selected_rank"], 2 if item else None)
                sample = data["candidates"][1]
                self.assertEqual(sample["bbox_px"], [160, 130, 199, 169])
                self.assertEqual(sample["centroid_px"], [179.5, 149.5])
                self.assertEqual(sample["area_px"], 1600)
                self.assertEqual(sample["hit_at"], None if at is None else bool(hits))
                bits = decompress(b64decode(sample["mask_packbits_zlib_b64"]))
                crop = np.unpackbits(np.frombuffer(bits, dtype=np.uint8), count=1600)
                np.testing.assert_array_equal(crop.reshape(40, 40), mask[130:170, 160:200])

    def test_timeline_correlates_capture_to_track_rpc_and_find(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        device = FakeDevice()
        self.addCleanup(device.close)
        camera = device.cameras = Synthetic()
        camera.decision_frame = lambda state, names=CAMS: ({c: camera.frame(c) for c in names}, state())
        policy = Responses(
            "s=robot.scene()\nc=s.track('透明塑料杯',at=(180,150))\nprint(c.snapshot(wait=3))",
            "print(robot.find('head','透明塑料杯'))",
        )
        policy.segment = camera.segment
        run_session(device, "test", Event(), policy, Mock(), Mock(), log_root=folder, max_turns=2)
        events = list(read_events(next(folder.glob("*/events.jsonl"))))
        tracks = [e for e in events if e["event"] == "track_selection"]
        (track,) = [e for e in tracks if e["origin"] == "scene"]
        self.assertEqual((track["turn"], track["rpc"], track["target"]), (1, "T1.A2", "O1"))
        self.assertEqual((track["status"], track["at_px"]), ("tracked", [180, 150]))
        self.assertEqual(track["query"], "transparent plastic cup")
        (first,) = [e for e in events if e["event"] == "scene_capture"]
        self.assertEqual((first["rpc"], first["generation"]), ("T1.A1", 1))
        self.assertGreater(first["elapsed_ms"], 0)
        (found,) = [e for e in events if e["event"] == "vision_find"]
        self.assertEqual((found["turn"], found["rpc"], found["candidate_count"]), (2, "T2.A1", 1))
        self.assertEqual(found["query"], track["query"])
        self.assertEqual(found["candidates"][0]["mask_id"], 1)
        views = [e for e in events if e["event"] == "camera_geometry"]
        self.assertEqual([e["cameras"]["head"]["image_index"] for e in views], [1, 1])
        self.assertEqual([e["source"] for e in views], ["initial", "scene"])
        first_tracks = [e for e in tracks if e["origin"] == "decision"]
        self.assertEqual(
            [e["query"] for e in first_tracks],
            ["metal cylinder", "transparent plastic cup"],
        )
        self.assertTrue(all(e["pose_sample_ns"] == views[0]["pose_sample_ns"] for e in first_tracks))
        timing = views[0]["timing_ms"]
        self.assertGreater(timing["observe"], timing["segment"])
        self.assertEqual(timing["segment"], sum(e["segment_ms"] for e in first_tracks))
        for stage in ("capture", "observe", "segment", "encode"):
            self.assertGreater(timing[stage], 0)
            self.assertGreater(timing["total"], timing[stage])
        self.assertEqual(views[1]["timing_ms"]["segment"], 0)
        self.assertNotIn("mask_packbits", str(policy.requests))
        self.assertFalse(device.calls)

    def test_failed_fit_keeps_hit_and_limits_noisy_mask_storage(self):
        frame = Synthetic().frame("head")
        frame.depth[:] = 0
        gray = frame.rgb[:, :, 0]
        mask = np.random.default_rng(5).random(gray.shape) > 0.5
        mask[150, 180] = True
        tracker = Tracker("杯", at=(180, 150))
        tracker.on_selection = emit = Mock()
        self.assertIsNone(tracker.update(frame, gray, lambda *_: [(mask, 0.8)], 1))
        data = emit.call_args.kwargs
        self.assertEqual((data["status"], data["hit_count"], data["selected_rank"]), ("fit_failed", 1, 1))
        self.assertIsNone(data["candidates"][0]["mask_packbits_zlib_b64"])

    def test_find_records_only_effective_sam_prompt(self):
        camera = Synthetic()
        vision = Vision(camera, camera.segment, Mock())
        vision.on_find = emit = Mock()
        vision.find(at=(180, 150))
        event = emit.call_args.kwargs
        self.assertEqual(
            (event["prompt_mode"], event["at_role"], event["points_px"]),
            ("point", "prompt", [[180, 150]]),
        )
        self.assertEqual(event["point_labels"], [1])
        vision.find(box=(150, 125, 210, 180))
        self.assertEqual(emit.call_args.kwargs["prompt_mode"], "box")
        vision.find(text="雪克壶", at=(180, 150))
        event = emit.call_args.kwargs
        self.assertEqual(
            (event["prompt_mode"], event["query"]), ("text", "metal cylinder")
        )
        self.assertEqual(event["at_role"], "ignored")
        self.assertNotIn("points_px", event)

    def test_logging_failure_does_not_affect_measurement(self):
        camera = Synthetic()
        broken = Mock(side_effect=OSError("no log"))
        vision = Vision(camera, camera.segment, Mock())
        vision.on_find = broken
        self.assertTrue(vision.measure("cup").found)
        track = Tracker("cup", at=(180, 150))
        track.on_selection = broken
        frame = camera.frame("head")
        self.assertTrue(track.update(frame, frame.rgb[:, :, 0], camera.segment, 1)["visible"])
        self.assertEqual(broken.call_count, 2)
