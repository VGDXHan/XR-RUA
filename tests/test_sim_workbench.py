"""No cloud model, hardware or browser needed."""

import importlib.util
import json
import tempfile
import time
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "use ./sim.sh --test")
class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.dest = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.session = self.dest / "logs/run"
        self.first = self.session / "round_001"
        self.first.mkdir(parents=True)

    def test_input_order_output_and_source_of_speculation(self):
        from x1_rua.sim.workbench import collect

        start = {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,abc"},
        }
        new = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,def"}}
        parts = [
            {"type": "text", "text": "[Instruction]\n查找杯子"},
            {"type": "text", "text": "\n\n[Task Memory]\n初始图片：head"},
            start,
        ]
        request = {"messages": [{"content": "instructions"}, {"content": parts}]}
        (self.first / "request.json").write_text(json.dumps(request))
        (self.first / "execution.json").write_text(
            json.dumps(
                {
                    "status": "completed",
                    "calls": [{"name": "look", "args": "'left_wrist', tile=False"}],
                }
            )
        )
        parts.extend([{"type": "text", "text": "\n\n[Latest observation]"}, new])
        ahead = self.first / "lookahead"
        ahead.mkdir()
        (ahead / "request.json").write_text(json.dumps(request))
        reply = {
            "content": "</script>text",
            "reasoning_content": "private-field",
            "tool_calls": [
                {
                    "function": {
                        "name": "python",
                        "arguments": '{"code":"robot.state()"}',
                    }
                }
            ],
        }
        (ahead / "response.json").write_text(
            json.dumps({"choices": [{"message": reply}]})
        )
        (ahead / "execution.json").write_text('{"elapsed_ms":212}')
        second = self.session / "round_002"
        second.mkdir()
        (second / "execution.json").write_text(
            '{"source":"round_001/lookahead","feedback":"done","status":"completed"}'
        )
        data = collect(self.dest)
        first, second = data["rounds"]
        self.assertEqual(len(data["images"]), 2)
        self.assertEqual(first["ahead"]["status"], "已采用")
        self.assertTrue(second["reused"])
        self.assertEqual(second["ms"], 212)
        self.assertEqual(second["feedback"], "done")
        self.assertEqual(second["output"][1]["body"], "robot.state()")
        self.assertEqual([i["label"] for i in second["images"]], ["头部", "左腕"])
        self.assertEqual([i["initial"] for i in second["images"]], [True, False])
        self.assertEqual(second["output"][0]["body"], "</script>text")
        self.assertNotIn("private-field", json.dumps(data))

    def test_titles_follow_the_first_comment_and_how_it_ended(self):
        from x1_rua.sim.workbench import collect, tool_title

        self.assertEqual(tool_title("python", {}, "# 找杯子并提起\nrobot.find('杯子')"), "找杯子并提起")
        self.assertEqual(tool_title("python", {}, "robot.pour(a, cup)"), "执行代码")
        for status, title in (("done", "报告完成"), ("stuck", "提前结束")):
            (self.first / "execution.json").write_text(json.dumps({"tool": "finish", "arguments": {"status": status}}))
            self.assertEqual(collect(self.dest)["rounds"][0]["title"], title)

    def test_partial_archive_and_discarded_lookahead(self):
        from x1_rua.sim.workbench import collect

        (self.first / "request.json").write_text('{"messages":')
        (self.first / "response.json").write_text(
            '{"choices":[null,{"message":{"tool_calls":[42]}}]}'
        )
        (self.first / "lookahead").mkdir()
        row = collect(self.dest, live=True)["rounds"][0]
        self.assertEqual(row["status"], "waiting")
        self.assertEqual(row["ahead"]["status"], "待核对")
        (self.first / "execution.json").write_text(
            '{"status":"error","error":"interrupted"}'
        )
        row = collect(self.dest)["rounds"][0]
        self.assertEqual(row["error"], "interrupted")
        self.assertEqual(row["ahead"]["status"], "未采用")

    def test_rgbd_and_plans_share_the_same_frame(self):
        import numpy as np

        from x1_rua.sim import CocktailEnv
        from x1_rua.sim.map_data import capture

        with CocktailEnv() as env, env.render_copy() as replica:
            env.preview_paths = {}
            q = env.state()
            paths = {
                arm: np.tile(q[7 * i : 7 * i + 6], (12, 1))
                for i, arm in enumerate(("left", "right"))
            }
            env.execute(paths)
            env.snapshot(replica)
            capture(replica, self.dest, 11, replica.preview_paths)
            with np.load(self.dest / "map/00000011.npz", allow_pickle=False) as sample:
                self.assertFalse(sample["replay"])
                self.assertEqual(int(sample["frame"]), 11)
                self.assertEqual(sample["points"].shape, sample["colors"].shape)
                self.assertGreater(len(sample["points"]), 100)
                for arm, path in paths.items():
                    np.testing.assert_allclose(sample[arm], path, atol=1e-6)
                np.testing.assert_allclose(sample["state"], env.state())
                np.testing.assert_allclose(
                    sample["cup"][:2], [0.728, -0.258], atol=0.01
                )
            self.assertEqual(env.tick, 12)

    def test_read_only_monitor_does_not_step_environment(self):
        from x1_rua.sim import CocktailEnv
        from x1_rua.sim.monitor import preview

        with CocktailEnv() as env, preview(env, self.dest):
            frame = self.dest / "preview.jpg"
            deadline = time.monotonic() + 5
            while not frame.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(frame.read_bytes().startswith(b"\xff\xd8"))
            from PIL import Image

            with Image.open(self.dest / "cameras/00000000.jpg") as lenses:
                self.assertEqual(lenses.size, (3 * 640, 360))
                lenses.load()
            self.assertEqual(env.tick, 0)
            self.assertEqual(env.robot.steps, 0)
