"""Offline archived decisions, including accepted lookahead and partial files."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image


class TracePerceptionTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtWidgets import QApplication

        self.app = QApplication.instance() or QApplication([])
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "logs"
        self.folder = self.root / "session"
        self.first = self.folder / "round_001"
        self.second = self.folder / "round_002"
        self.first.mkdir(parents=True)
        self.second.mkdir()
        self.geometry = {
            "event": "camera_geometry",
            "turn": 1,
            "pose_sample_ns": 10,
            "cameras": {
                "head": {
                    "image_index": 2,
                    "stamp": 8.12345,
                    "source_size_px": [640, 360],
                    "model_size_px": [320, 180],
                }
            },
        }
        self.selection = {
            "event": "track_selection",
            "origin": "decision",
            "turn": 1,
            "pose_sample_ns": 10,
            "label": "透明杯",
            "selected_rank": 1,
            "camera": "head",
            "stamp": 8.12345,
            "source_size_px": [640, 360],
            "candidates": [
                {"rank": 1, "bbox_px": [80, 80, 130, 144], "centroid_px": [105, 102], "score": 0.925},
                {"rank": 2, "bbox_px": [300, 50, 360, 140], "centroid_px": [332, 96], "score": 0.63},
            ],
        }
        self.write_events(self.geometry, self.selection)
        self.write_images(self.first)
        (self.first / "execution.json").write_text('{"pose_sample_ns":10}')

    def write_images(self, folder):
        parts = []
        (folder / "images").mkdir(parents=True)
        for i, (label, rgb) in enumerate(
            [
                ("[Reference] 透明杯", "red"),
                ("[Camera] head", "white"),
                ("[3D] XY", "blue"),
                ("[3D] ISO", "green"),
            ],
            1,
        ):
            if i == 2:
                parts.append(
                    {
                        "type": "text",
                        "text": (
                            "[Task Memory]\n[RGB-D] lift_link · t=8.123s · 可见表面估计\n"
                            "#2 透明杯 center=[0.501, -0.231, 0.155] size=[0.07, 0.07, 0.088]"
                        ),
                    }
                )
            parts.extend([{"type": "text", "text": label}, {"type": "image_url"}])
            Image.new("RGB", (320, 180), rgb).save(folder / f"images/{i:02d}.jpg")
        (folder / "request.json").write_text(
            json.dumps({"messages": [{"role": "user", "content": parts}]})
        )

    def write_events(self, *events):
        rows = [json.dumps({"version": 1, "seconds": 1.0, **e}) for e in events]
        (self.folder / "events.jsonl").write_text("\n".join(rows))

    def open_trace(self, n):
        from x1_rua.trace_view import TraceView

        self.win = TraceView(self.root)
        self.addCleanup(self.win.close)
        self.win.rounds.setCurrentIndex(self.win.rounds.findText(f"第 {n} 轮"))
        return self.win.perception

    def test_observation_cameras_and_reference_in_both_request_formats(self):
        from x1_rua.sim.workbench import _inputs as workbench_inputs
        from x1_rua.trace_perception import _inputs

        for provider, text, image in (("messages", "text", "image_url"), ("input", "input_text", "input_image")):
            parts = [{"type": text, "text": "[Observations]\n### 双臂实测"}]
            for i, label in enumerate(("### 现场图像 · head · t=1.000000s",
                                       "### 现场图像 · left_wrist · t=1.100000s", "[Reference] 透明杯")):
                url = f"data:image/jpeg;base64,{i}"
                parts.append({"type": text, "text": label})
                parts.append({"type": image, "image_url": url if provider == "input" else {"url": url}})
            request = {provider: [{"content": "test"}, {"content": parts}]}
            (self.first / "request.json").write_text(json.dumps(request))
            self.assertEqual(_inputs(self.first)[0], {"head": 1, "left_wrist": 2})
            shots = workbench_inputs(request, {}, {})["images"]
            self.assertEqual({s["camera"]: s["key"] for s in shots if "camera" in s}, {"head": 0, "left_wrist": 1})
            self.assertEqual([s["key"] for s in shots if s.get("reference")], [2])

    def test_same_frame_only_and_stale_pictures_are_cleared(self):
        for mismatch in ({"pose_sample_ns": 9}, {"stamp": 8.12346}, {"source_size_px": [320, 180]}):
            self.write_events(self.geometry, self.selection, {**self.selection, **mismatch})
            from x1_rua.trace_perception import read_perception

            self.assertEqual(len(read_perception(self.first).detections["head"]), 1)
        ui = self.open_trace(1)
        self.assertEqual(ui.table.rowCount(), 2)
        self.assertIn("#2", ui.table.item(0, 0).text())
        self.assertEqual(ui.table.item(0, 2).text(), "0.925")
        self.assertIn("-231", ui.table.item(0, 5).text())
        self.assertEqual(ui.table.item(1, 5).text(), "—")
        self.assertEqual(ui.photo.pix.toImage().pixelColor(300, 170).name(), "#ffffff")
        chosen = ui.photo.pix.toImage()
        ui.overlay.setCurrentIndex(1)
        self.assertNotEqual(ui.photo.pix.toImage(), chosen)
        self.assertEqual(ui.projection.currentData(), "ISO")
        ui.projection.setCurrentIndex(1)
        self.assertGreater(ui.plot.pix.toImage().pixelColor(0, 0).blue(), 245)
        self.win.rounds.setCurrentIndex(0)
        self.assertEqual(ui.table.rowCount(), 0)
        self.assertIsNone(ui.photo.pix)
        self.assertIsNone(ui.plot.pix)
        self.assertIn("未归档同步框", ui.status.text())

    def test_accepted_lookahead_uses_its_sample_and_original_request(self):
        ahead = self.first / "lookahead"
        self.write_images(ahead)
        (ahead / "prompt.txt").write_text("提前生成")
        (self.second / "execution.json").write_text(
            '{"source":"round_001/lookahead","pose_sample_ns":20}'
        )
        self.write_events(
            self.geometry,
            self.selection,
            {**self.geometry, "turn": 2, "pose_sample_ns": 20},
            {**self.geometry, "turn": 2, "pose_sample_ns": 21},
            {**self.selection, "turn": 2, "pose_sample_ns": 21},
            {**self.selection, "origin": "scene", "pose_sample_ns": None},
        )
        ui = self.open_trace(2)
        self.assertEqual(self.win.views["prompt.txt"].toPlainText(), "提前生成")
        self.assertEqual(len(ui.found), 1)
        self.assertEqual(ui.found[0]["origin"], "scene")
        self.assertIn("提前请求", ui.status.text())

    def test_decision_snapshot_wins_over_background_tracking_of_same_frame(self):
        self.write_events(
            self.geometry,
            {**self.selection, "num": 4, "center": [0.52, 0.23, 0.15], "size": [0.07, 0.07, 0.11]},
            {**self.selection, "origin": "scene", "target": "O2"},
        )
        ui = self.open_trace(1)
        self.assertEqual(len(ui.found), 1)
        self.assertEqual(ui.found[0]["origin"], "decision")
        self.assertEqual(ui.table.rowCount(), 2)
        self.assertIn("#4", ui.table.item(0, 0).text())
        self.assertIn("520", ui.table.item(0, 5).text())

    def test_invalid_records_and_links_do_not_read_unrelated_images(self):
        image = self.first / "images/02.jpg"
        image.unlink()
        image.symlink_to(self.first / "images/01.jpg")
        (self.first / "prompt.txt").symlink_to(self.first / "request.json")
        (self.first / "images/03.jpg").write_bytes(b"bad jpeg")
        self.write_events(self.geometry, {**self.selection, "candidates": [None]})
        ui = self.open_trace(1)
        self.assertIn("暂无记录", self.win.views["prompt.txt"].toPlainText())
        self.assertIsNone(ui.photo.pix)
        self.assertEqual(ui.projection.count(), 1)
        self.assertFalse(ui.found)
