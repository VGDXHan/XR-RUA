"""Offline checks for the evidence linked from pour events."""

import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from x1_rua.agent.events import Timeline, read_events
from x1_rua.l0.camera import Frame
from x1_rua.station.pour_log import PourLog


class PourLogTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.size = (0.08, 0.08, 0.12)
        self.raw = Frame(
            rgb=np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3),
            stamp=1798359897.899621, received=4952.567,
            k=np.diag([710.0, 712.0, 1.0]), pose=np.eye(4),
            depth=np.linspace(0.1, 1.0, 72, dtype=np.float32).reshape(8, 9),
            sensor_depth=np.zeros((8, 9)), depth_source="lingbot",
            positions={"lift_joint": 0.304, "head_pitch_joint": -0.4},
        )
        self.row = np.arange(14) / 100
        self.center = np.array([0.68, 0.11, 0.19])
        self.axis = np.array([0.0, 0.0, 1.0])

    def test_writer_can_lag_behind_without_losing_or_mixing_exposures(self):
        release = Event()
        details = {"phase": "调角", "level": None, "diagnostic": {"bins": np.array([3, 7])}}
        expected = {key: getattr(self.raw, key).copy() for key in ("rgb", "depth", "k", "pose")}
        expected.update(row=self.row.copy(), center=self.center.copy(), axis=self.axis.copy(), size=self.size)
        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(release.wait, 2)
            log = PourLog(self.directory, writer, self.size, emit=Mock())
            first = log.record(self.raw, self.row, self.center, self.axis, details)
            self.assertFalse(any(self.directory.iterdir()))
            self.raw.rgb = np.zeros_like(self.raw.rgb)
            self.raw.depth = np.full_like(self.raw.depth, 0.5)
            self.raw.positions["head_pitch_joint"] = 0.1
            self.row[0] = 1.0
            self.center[0] += 0.1
            self.axis[:] = (0.0, 1.0, 0.0)
            details["diagnostic"]["bins"][1] = 9
            second = log.record(self.raw, self.row, self.center, self.axis, details)
            release.set()
        self.assertFalse(Path(first).is_absolute())
        self.assertEqual(Path(first).parent, Path(second).parent)
        self.assertLess(first, second)
        with np.load(self.directory / first, allow_pickle=False) as saved:
            self.assertTrue(all(not a.dtype.hasobject for a in saved.values()))
            for key, value in expected.items():
                np.testing.assert_array_equal(saved[key], value)
            self.assertEqual(saved["depth"].dtype, np.float32)
            self.assertEqual(saved["depth_source"], "lingbot")
            self.assertNotIn("sensor_depth", saved)
            self.assertEqual(saved["stamp"], self.raw.stamp)
            self.assertEqual(saved["received"], self.raw.received)
            self.assertEqual(json.loads(saved["positions"].item())["head_pitch_joint"], -0.4)
            self.assertEqual(json.loads(saved["details"].item()),
                             {"phase": "调角", "level": None, "diagnostic": {"bins": [3, 7]}})
        with np.load(self.directory / second, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["rgb"], self.raw.rgb)
            np.testing.assert_array_equal(saved["depth"], self.raw.depth)
            self.assertEqual(json.loads(saved["details"].item())["diagnostic"]["bins"], [3, 9])

    def test_failed_write_is_visible_in_task_events_and_next_call_has_its_own_directory(self):
        with Timeline(self.directory) as events:
            with patch("numpy.lib.format.write_array", side_effect=OSError("disk full")), ThreadPoolExecutor(1) as writer:
                failed = PourLog(self.directory, writer, self.size, emit=events.emit)
                first = failed.record(self.raw, self.row, self.center, self.axis, {})
            with ThreadPoolExecutor(1) as writer:
                other = PourLog(self.directory, writer, self.size, emit=events.emit)
                second = other.record(self.raw, self.row, self.center, self.axis, {})
        self.assertNotEqual(Path(first).parent, Path(second).parent)
        self.assertFalse((self.directory / first).exists())
        self.assertTrue((self.directory / second).exists())
        error, = read_events(events.path)
        self.assertEqual((error["event"], error["phase"], error["archive"]), ("pour", "archive_error", first))
        self.assertIn("disk full", error["reason"])
