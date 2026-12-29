"""Per-turn, host-only scene diagnostics through the isolated Python kernel."""

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.kernel import wire
from rua_harness.kernel.host import Kernel
from rua_harness.kernel.worker import Worker

from tests.kernel_fixture import run_session
from tests.test_rua import FakeDevice, Responses
from tests.test_scene import Synthetic
from x1_rua.agent.events import Timeline, format_timeline, read_events


class TwoTargets(Synthetic):
    """The active cup track and the shaker must not occupy the same pixels."""
    def frame(self, *args, **kwargs):
        frame = super().frame(*args, **kwargs)
        frame.rgb[130:170, 260:300, 1] = 255
        frame.depth[130:170, 260:300] = frame.depth[130:170, 160:200]
        return frame

    def segment(self, rgb, text=None, *args, **kwargs):
        if text == "transparent plastic cup":
            return [(np.logical_and(rgb[:, :, 1] > 0, rgb[:, :, 0] == 0), .98)]
        return super().segment(rgb, text, *args, **kwargs)


class SceneLogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_worker_keeps_old_reply_shape_for_running_workbench(self):
        kernel = Kernel(self.root / "cells", Mock(), proxy="rua_harness.benches.robotwin.proxy")
        self.addCleanup(kernel.close)
        kernel.start()
        wire.send(kernel.conn, ("exec", "x = 3", "part"))
        self.assertTrue(kernel.conn.poll(3))
        reply = wire.recv_untrusted(kernel.conn)
        while reply[0] == "statement":
            self.assertTrue(kernel.conn.poll(3))
            reply = wire.recv_untrusted(kernel.conn)
        self.assertEqual((reply[0], len(reply)), ("done", 6))
        self.assertEqual(kernel.run("print(x)", mode="part").output.strip(), "3")

    def invoke(self, *cells):
        device = FakeDevice()
        self.addCleanup(device.close)
        device.cameras = TwoTargets()
        device.initial[[6, 13]] = 0.003
        policy = Responses(*cells)
        policy.segment = device.cameras.segment
        run_session(
            device,
            "离线日志测试",
            Event(),
            policy,
            Mock(),
            Mock(),
            log_root=self.root,
            max_turns=len(cells),
        )
        self.assertFalse(device.calls)
        self.assertEqual(len(policy.requests), len(cells))
        self.policy = policy
        return [json.loads(p.read_text()) for p in sorted(self.root.glob("*/round_*/execution.json"))]

    def test_unprinted_handles_stale_target_and_planned_opening(self):
        first, second, third, fourth = self.invoke(
            "s=robot.scene()\nshaker=s.track('雪克壶')\ncup=s.track('透明塑料杯')\n"
            "alias=cup\ncup.stop()\ncup=s.track('透明塑料杯')",
            "cup.stop()\no=s.track('透明塑料杯')\nobj=o.snapshot(wait=4,cloud=True)",
            "pl=s.plan_grasp(shaker,'left')\nrl=pl.snapshot(wait=4)\npr=s.plan_grasp(cup,'right')",
            "shaker.stop()\ns.close()\ns2=robot.scene()\nfresh=s2.track('雪克壶')",
        )
        self.assertEqual(first["scene_handles"]["alias"]["state"], "stopped")
        self.assertEqual(first["scene_handles"]["cup"]["id"], "O3")
        self.assertEqual(
            second["actions"][0]["scene"], {"generation": 1, "id": "O3", "state": "stopped"}
        )
        self.assertEqual(second["actions"][1]["scene"]["id"], "O4")
        obj = second["actions"][2]["scene"]
        self.assertTrue(obj["visible"])
        self.assertEqual(len(obj["center"]), 3)
        self.assertNotIn("cloud", obj)
        self.assertEqual(third["scene_handles"]["o"], {"generation": 1, "id": "O4", "state": "active"})
        self.assertEqual(third["scene_handles"]["cup"]["state"], "stopped")
        self.assertEqual(third["variables"]["cup"], "_Track")
        self.assertNotIn("pr", third["scene_handles"])
        created, snapshot, bad = third["actions"]
        self.assertEqual((created["scene"]["id"], created["scene"]["target"]), ("P5", "O1"))
        plan = snapshot["scene"]
        self.assertTrue(plan["feasible"])
        self.assertGreaterEqual(plan["version"], 1)
        self.assertEqual(plan["candidate_count"], len(plan["candidates"]))
        self.assertGreater(plan["candidate_count"], 0)
        self.assertTrue(all(c["closing"][2] == 0 for c in plan["candidates"]))
        best = plan["candidates"][0]
        self.assertGreater(best["opening"], 0.003)
        self.assertEqual(best["open_at"], "start")
        self.assertAlmostEqual(best["required_width"], best["width"] + 0.008)
        self.assertEqual(bad["id"], "T3.A3")
        self.assertEqual(bad["status"], "FAILED")
        self.assertEqual(bad["scene"]["target"], "O3")
        self.assertEqual(bad["scene"]["target_state"], "stopped")
        self.assertIn("未知场景操作或对象已停止", third["error"])
        self.assertEqual(fourth["scene_handles"]["pl"]["state"], "stopped")
        self.assertEqual(fourth["scene_handles"]["shaker"]["state"], "stopped")
        self.assertEqual(
            fourth["scene_handles"]["fresh"], {"generation": 2, "id": "O1", "state": "active"}
        )
        # The model keeps the original variable types, without archive-only details.
        request = str(self.policy.requests[-1])
        self.assertIn("cup: _Track", request)
        self.assertNotIn("candidate_count", request)
        self.assertNotIn("target_state", request)
        events = list(read_events(next(self.root.glob("*/events.jsonl"))))
        failed = next(e for e in events if e.get("rpc") == "T3.A3" and e.get("status") == "FAILED")
        self.assertEqual(failed["scene"]["target"], "O3")
        timeline = format_timeline(next(self.root.glob("*/events.jsonl")))
        self.assertIn("O3 已停止", timeline)
        self.assertIn(f"可行  候选 {plan['candidate_count']}", timeline)

    def test_diagnostic_exception_does_not_change_result(self):
        with patch("x1_rua.agent.scene_log.describe", side_effect=RuntimeError("private-text")):
            (row,) = self.invoke("s=robot.scene()\no=s.track('box')\nprint(o.id)")
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["output"].strip(), "O1")
        self.assertEqual(row["actions"][-1]["scene_log_error"], "RuntimeError")
        self.assertNotIn("private-text", str(row))

    def test_worker_never_introspects_lookalikes(self):
        from rua_harness.benches.robotwin.proxy import _Track

        class Decoy:
            def __getattribute__(self, name):
                raise AssertionError("unexpected access to cell value")

            def __repr__(self):
                raise AssertionError("unexpected repr")

        worker = object.__new__(Worker)
        worker.scene_types = (_Track,)
        worker.ns = {"fake": Decoy(), "cup": _Track(None, 1, "O1")}
        self.assertEqual(worker.scene_handles(), {"cup": (1, "O1")})

    def test_timeline_summarizes_large_diagnostics(self):
        with Timeline(self.root) as timeline:
            timeline.emit(
                "camera_geometry",
                turn=1,
                cameras={
                    "head": {
                        "source_size_px": [1280, 720],
                        "model_size_px": [896, 504],
                        "image_index": 4,
                    }
                },
                timing_ms={"capture": 1.1, "segment": 2300.5},
            )
            timeline.emit("scene_capture", turn=1, generation=1, elapsed_ms=122.2)
            timeline.emit(
                "track_selection",
                turn=1,
                origin="decision",
                source="scene",
                target="O1",
                prompt_mode="flow",
                status="flow",
                candidate_count=1,
            )
            for name in ("track_selection", "vision_find"):
                timeline.emit(
                    name,
                    turn=1,
                    rpc="T1.A3",
                    target="O2",
                    camera="head",
                    query="transparent plastic cup",
                    prompt_mode="text",
                    at_role="candidate_filter",
                    segment_ms=102.1,
                    at_px=[640, 240],
                    status="no_hit",
                    candidate_count=3,
                    hit_count=0,
                    candidates=["large-mask"],
                )
            timeline.emit(
                "motion_guard",
                turn=2,
                rpc="T2.A1",
                status="NOT_SUBMITTED",
                scene=59,
                reason="J4 / J1 间距 3.9 mm",
                grip_targets={"left": 0.5},
                collision={"heavy": []},
            )
        text = format_timeline(self.root / "events.jsonl")
        flow = next(line for line in text.splitlines() if "复用场景" in line)
        self.assertIn("光流", flow)
        self.assertNotIn("SAM3", flow)
        self.assertIn("SAM3 query=transparent plastic cup", text)
        self.assertIn("筛选候选 [640, 240]", text)
        self.assertIn("分割 102.1 ms", text)
        for token in (
            "1280×720 → 896×504",
            "分割 2300.5 ms",
            "场景首帧",
            "命中 0",
            "分割候选",
            "T2.A1",
            "未下发",
        ):
            self.assertIn(token, text)
        self.assertNotIn("large-mask", text)
        self.assertNotIn("heavy", text)
        self.assertIn("large-mask", (self.root / "events.jsonl").read_text())

    def test_bad_event_does_not_lose_stop_record(self):
        with Timeline(self.root) as timeline:
            timeline.emit("start")
            timeline.emit("track_selection", candidates=[object()])
            timeline.emit("stop", reason="failure_limit")
        self.assertTrue(timeline.incomplete)
        events = read_events(self.root / "events.jsonl")
        self.assertEqual([e["event"] for e in events], ["start", "stop"])
