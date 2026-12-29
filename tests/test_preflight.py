"""Only local fixtures and read-only doubles. Never open a robot connection."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from tests.test_scene import Synthetic
from x1_rua import preflight
from x1_rua.config import CAMS, LIFT_REFERENCE_M
from x1_rua.l0.camera import Frame
from x1_rua.l1.tracking import Tracker
from x1_rua.l1.vision import Vision


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "logs").mkdir()
        self.enterContext(patch.object(preflight, "ROOT", self.root))
        self.enterContext(redirect_stdout(StringIO()))
        self.driver = self.enterContext(patch.object(preflight, "X1"))
        self.device = self.driver.return_value
        self.device.feedback.read_sdk_task.return_value = {
            "type": 0,
            "status": 1,
            "error_code": 0,
            "sdk_status": {"status": 0, "error_reason": ""},
        }
        self.device.height.return_value = LIFT_REFERENCE_M
        self.head = Synthetic().frame("head")
        self.frames = {cam: Frame(self.head.rgb, self.head.stamp) for cam in CAMS}
        self.frames["head"] = self.head
        self.device.cameras.decision_frame.return_value = self.frames, np.zeros(14)
        self.vision = self.enterContext(patch.object(preflight, "VisionServices")).return_value
        self.vision.dense.return_value = self.head.depth.copy()
        self.mask = self.head.rgb[:, :, 0] > 0
        self.other = np.roll(self.mask, 70, axis=1)
        self.head.depth[self.other] = self.head.depth[self.mask]
        self.vision.dense.return_value = self.head.depth.copy()
        self.vision.segment.side_effect = [
            [(self.mask, 0.9)],
            [(self.other, 0.8)],
        ]

    def read_report(self):
        (folder,) = (self.root / "logs").iterdir()
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertTrue((folder / "candidates.png").is_file())
        return json.loads((folder / "report.json").read_text())

    def tearDown(self):
        self.device.begin.assert_not_called()
        self.device.activate.assert_not_called()
        self.device.execute.assert_not_called()
        self.device.set_height.assert_not_called()
        self.device.command_grippers.assert_not_called()

    def test_photo_never_connects_or_invents_geometry(self):
        from main import main

        photo = self.root / "fixture.png"
        self.assertTrue(cv2.imwrite(str(photo), self.head.rgb))
        self.vision.segment.side_effect = [[(self.mask, 0.9)], [(self.other, 0.95), (self.mask, 0.6)]]
        with (
            patch("sys.argv", ["main.py", "--preflight-photo", str(photo)]),
            self.assertRaises(SystemExit) as exit,
        ):
            main()
        self.assertEqual(exit.exception.code, 2)
        report = self.read_report()
        self.driver.assert_not_called()
        self.vision.dense.assert_not_called()
        self.assertIn("2 个候选", report["issues"][0])
        self.assertIn("#1 和 #3", report["issues"][1])
        self.assertEqual([m["id"] for m in report["candidates"]], ["#1", "#2", "#3"])
        self.assertTrue(all("center_m" not in m for m in report["candidates"]))

    def test_find_cli_returns_each_candidate_on_the_original_frame(self):
        from main import main

        cameras = Mock()
        cameras.frame.return_value = self.head
        matches = [(self.other, 0.95), (self.mask, 0.8)]
        dense = self.head.depth.copy()
        self.head.depth[self.mask | self.other] = 0
        with (
            patch("sys.argv", ["main.py", "--find", "透明塑料杯"]),
            patch("main.ROOT", self.root),
            patch("x1_rua.l0.camera.RosCameras", return_value=cameras),
            patch("x1_rua.l1.sam.Segmenter") as model,
            patch("x1_rua.l1.depth.Completion") as depth,
            redirect_stdout(StringIO()) as output,
        ):
            model.return_value.find.return_value = matches
            depth.return_value.return_value = dense
            main()
        cameras.close.assert_called_once()
        depth.return_value.assert_called_once_with(self.head)
        self.assertFalse(self.head.depth[self.mask | self.other].any())
        self.assertEqual(
            [s[:2] for s in output.getvalue().splitlines() if s.startswith("#")], ["#1", "#2"]
        )

    def test_read_only_snapshot_predicts_even_with_dense_input_and_releases_device(self):
        raw = self.head.depth.copy()
        self.assertEqual(preflight.run(), 0)
        report = self.read_report()
        self.device.close.assert_called_once()
        self.device.cameras.decision_frame.assert_called_once_with(self.device.state)
        self.vision.dense.assert_called_once_with(self.head)
        for call in self.vision.segment.call_args_list:
            self.assertIs(call.args[0], self.head.rgb)
        np.testing.assert_array_equal(self.head.depth, raw)
        self.assertEqual(report["issues"], [])
        self.assertAlmostEqual(report["table_z_m"], 0.09, places=4)
        self.assertEqual(len(report["cameras"]), 3)
        self.assertTrue(all("center_m" in m for m in report["candidates"]))

    def test_predicted_coverage_and_fit_only(self):
        self.head.depth[self.mask] = 0
        self.assertEqual(preflight.run(), 0)
        self.vision.dense.assert_called_once_with(self.head)
        report = self.read_report()
        self.assertEqual(report["depth_source"], "lingbot")
        self.assertEqual(report["candidates"][0]["predicted_depth_fraction"], 1)
        self.assertIn("center_m", report["candidates"][0])

    def test_no_depth_missing_wrist_and_height_mismatch_are_reported(self):
        self.head.depth.fill(0)
        del self.frames["left_wrist"]
        self.device.height.return_value += 0.02
        self.assertEqual(preflight.run(), 2)
        report = self.read_report()
        self.vision.dense.assert_not_called()
        for message in ("升降台", "left_wrist", "桌面", "没有有效深度"):
            self.assertIn(message, str(report["issues"]))
        self.assertTrue(all("center_m" not in m for m in report["candidates"]))

    def test_sdk_failure_closes_without_activating(self):
        self.device.feedback.read_sdk_task.side_effect = RuntimeError("SDK 状态过期")
        with self.assertRaisesRegex(RuntimeError, "SDK 状态过期"):
            preflight.run()
        self.device.close.assert_called_once()
        self.vision.segment.assert_not_called()

    def test_ambiguous_measurement_requires_a_single_mask(self):
        self.device.cameras.frame.return_value = self.head
        segment = Mock(return_value=[(self.other, 0.95), (self.mask, 0.8)])
        vision = Vision(self.device.cameras, segment, Mock())
        result = vision.measure("透明塑料杯")
        self.assertFalse(result.found)
        self.assertIn("2 个候选", result.why_missing)
        self.assertFalse(vision.measured)
        masks = vision.find("head", "透明塑料杯")
        self.assertTrue(vision.measure(masks[1]).found)

    def test_select_by_point_and_do_not_switch_on_occlusion(self):
        gray = self.head.rgb[:, :, 0]
        segment = Mock(return_value=[(self.other, 0.95), (self.mask, 0.8)])
        ambiguous = Tracker("杯")
        self.assertIsNone(ambiguous.update(self.head, gray, segment, 1))
        self.assertIn("2 个候选", ambiguous.reason)
        selected = Tracker("杯", at=(180, 150))
        item = selected.update(self.head, gray, segment, 1)
        self.assertEqual(item["score"], 0.8)
        edge = np.roll(self.mask, 39, axis=1)
        for stamp, matches in enumerate(([], [(self.other, 0.95)], [(edge, 0.95)]), start=2):
            segment.return_value = matches
            self.assertIsNone(selected.update(self.head, gray, segment, stamp))
            self.assertIsNone(ambiguous.update(self.head, gray, segment, stamp))
        segment.return_value = [(edge, 0.95), (self.mask, 0.75)]
        self.assertEqual(selected.update(self.head, gray, segment, 5)["score"], 0.75)

    def test_invalid_or_nonunique_pixel_never_falls_back_to_highest_score(self):
        for at in ((-1, 1), (2,), (np.nan, 1), "invalid"):
            with self.assertRaises(ValueError):
                Tracker("杯", at=at)
        segment = Mock(return_value=[(self.mask, 0.95), (self.mask, 0.8)])
        for at in ((180, 150), (0, 0), (9999, 9999)):
            obj = Tracker("杯", at=at)
            self.assertIsNone(obj.update(self.head, self.head.rgb[:, :, 0], segment, 1))
            self.assertIn("未唯一命中", obj.reason)
