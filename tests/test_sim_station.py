"""Station-only API through MuJoCo and the isolated Python kernel."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "requires ./sim.sh --setup")
class StationTests(unittest.TestCase):
    def run_cells(self, cells, *, finish=False, **kwargs):
        """`finish` lets the script say that it is done after its last cell."""
        from x1_rua.sim.env import CocktailEnv
        from x1_rua.sim.rua import run_glm
        from x1_rua.sim.scripted import ScriptedPolicy

        env = self.enterContext(
            CocktailEnv(start_joints=(0, 0.05, -0.1, 0.05, 0, 0), log=lambda _: None, **kwargs)
        )
        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        policy = ScriptedPolicy("station")
        policy.cells = cells
        trace = run_glm(env, output, max_turns=len(cells) + finish, policy=policy, profile="station")
        rounds = sorted((output / "logs").glob("*/round_*"))
        self.assertEqual(len(rounds), len(cells) + finish, trace.error)
        self.assertIsNone(env.robot.live_scene)
        self.assertIsNone(env.queues)
        prompt = (rounds[0] / "prompt.txt").read_text()
        self.assertIn("robot.goto(arm, target=None", prompt)
        self.assertNotIn("grasp_pose", prompt)
        self.assertNotIn("task.parallel(", prompt)
        self.assertNotIn("robot.measure(", prompt)
        self.assertNotIn("task.pour(", prompt)
        self.assertNotIn("task.shake(", prompt)
        self.inputs = [(r / "prompt.txt").read_text().split("[user]\n", 1)[1] for r in rounds]
        return env, trace, [json.loads((r / "execution.json").read_text()) for r in rounds]

    def test_shifted_props_and_trial_do_not_issue_motion(self):
        cells = [
            """shaker = robot.find('雪克壶')
assert shaker.found
absent = robot.find('不存在的物体')
assert not absent.found and absent.reason
assert robot.find('透明塑料杯').found
assert abs(shaker.center[0]-.673) < .003 and abs(shaker.center[1]-.286) < .003""",
            """m = robot.goto('left', shaker, dry_run=True)
assert m.feasible and m.reached is None and len(m.target_pose) == 6
assert robot.goto("left", initial=True, dry_run=True).feasible
assert robot.goto('right', robot.find('cup'), dry_run=True).feasible
assert not robot.goto('left', [4,0,0], dry_run=True).feasible""",
            "robot.goto('left', [1,2])",
        ]
        env, trace, rows = self.run_cells(cells, shaker_xy=(0.673, 0.286))
        self.assertEqual(len(env.robot.state()["left"].initial_pose), 6)
        self.assertEqual(len(env.robot.state()["right"].initial_joints), 6)
        for row in rows[:2]:
            self.assertFalse(row.get("error"), row.get("error"))
        self.assertIn("[x, y, z]", rows[2]["error"])
        self.assertTrue(all(np.array_equal(t["command"], trace.frames[0]["command"]) for t in trace.frames))
        self.assertFalse(trace.report(env)["success"])

    def test_turning_an_empty_hand_keeps_its_position(self):
        cells = [
            """m = robot.goto("left", roll=30)
assert m.reached and m.top is None and m.tilt is None
assert max(abs(a - b) for a, b in zip(m.target_pose[:3], m.actual_pose[:3])) < .004
assert abs(m.actual_pose[5] - 30) < 3.5
assert abs(robot.goto("left", roll=30).actual_pose[5] - 30) < 3.5""",
            'robot.goto("left", roll=0, point="center")',
        ]
        env, _, rows = self.run_cells(cells)
        self.assertFalse(rows[0].get("error"), rows[0].get("error"))
        self.assertIn("没有拿着物体", rows[1]["error"])
        self.assertFalse(env.collisions)

    def test_leading_attachment_check_blocks_motion(self):
        cells = [
            'assert robot.find("雪克壶").attached == "left", "左手未持壶"\n'
            'robot.gripper("right", .42)',
            "pass",
        ]
        _, trace, rows = self.run_cells(cells)
        self.assertIn("左手未持壶", rows[0]["error"])
        self.assertIn("T1.S1 L1 FAILED", self.inputs[1])
        self.assertIn("T1.S2 L2 SKIPPED", self.inputs[1])
        self.assertEqual([a["name"] for a in rows[0]["actions"]], ["find", "tracked_object"])
        self.assertTrue(all(frame["command"][13] == 1 for frame in trace.frames))

    def test_station_sequence(self):
        from x1_rua.sim.scripted import STATION_CELLS

        cells = STATION_CELLS.copy()
        cells[2] += """
assert a.err_mm < 8 and b.err_mm < 8 and a.holding and b.holding
assert a.status == b.status == "completed"
assert a.attached == shaker.id and b.attached == cup.id
assert shaker.attached == "left" and cup.attached == "right\""""
        cells[4] += '\nassert shaker.tilt < 5 and shaker.max_tilt > 90'
        cells[-1] += """
assert shaker.attached is None and cup.attached is None
assert released["left"].attached is None and released["right"].attached is None
assert a.holding and b.holding"""  # earlier tickets retain their own results
        env, trace, rows = self.run_cells(cells, finish=True)
        for row in rows:
            self.assertFalse(row.get("error"), row.get("error"))
        # The model receives observations and measured facts, never evaluator particle counts.
        for prompt in self.inputs:
            self.assertNotIn("异常接触 ", prompt)
            self.assertNotIn("壶内剩余 ", prompt)
        self.assertIn("T3 · left 抓起 雪克壶", self.inputs[3])
        self.assertIn("手里：left 雪克壶，right 透明塑料杯", self.inputs[3])
        self.assertIn("T4 · left 播放 摇酒", self.inputs[4])
        self.assertIn("T5 · left 倒入 透明塑料杯，3 秒", self.inputs[5])
        self.assertIn("手里：left 雪克壶，right 透明塑料杯", self.inputs[6])
        self.assertIn("手里：left 空，right 空", self.inputs[7])
        self.assertNotIn("待抓取", self.inputs[5])
        report = trace.report(env)
        self.assertTrue(report["success"] and report["handoff"], report)
        for key in ("hands_open", "arms_home", "returned"):
            self.assertTrue(report[key], key)
        timing = report["scene_timing"]
        # Physics is 50 Hz. Capture is 10 Hz and starts before the tracker has
        # finished loading the models, so compare the two over the same interval.
        self.assertGreater(timing["publish_interval"]["count"], 0)
        self.assertGreaterEqual(timing["publish_interval"]["median_ms"], 80.0)
        self.assertTrue(report["held_during_shake"])
        self.assertEqual(report["shake_cycles"], 3)
        self.assertGreaterEqual(report["in_cup"], 22)
        self.assertEqual(report["collisions"], {})
        self.assertTrue(env.placed())
        # Inspect the actual command stream. Serial gripper calls cannot pass this.
        openings = np.array([frame["command"][[6, 13]] for frame in trace.frames])
        delta = np.diff(openings, axis=0)
        self.assertTrue((delta < -1e-6).all(axis=1).any())
        self.assertTrue((delta > 1e-6).all(axis=1).any())
        np.testing.assert_allclose(
            env.command.reshape(2, 7)[:, :6], env.robot.initial.reshape(2, 7)[:, :6], atol=0.001
        )
        # A recorded home call cannot substitute for the final joint measurement.
        env.data.qpos[0] += 0.03
        self.assertFalse(env.completion()["arms_home"])
        self.assertFalse(trace.report(env)["success"])

    def test_async_grippers_and_sync_result(self):
        cells = [
            """left = robot.gripper("left", 1, wait=False)
assert left.status == "running" and left.holding is None and left.opening is None and left.goal == 1
right = robot.gripper("right", 1, wait=False)
robot.gripper("left", "open")
robot.gripper("right", "open")
assert left.holding is False and right.holding is False
assert left.status == right.status == "completed" and left.opening > .95""",
            """g = robot.gripper("left", .65, wait=False)
opened = robot.gripper("left", "open")
assert g.status == "completed" and g.opening < .7 and g.goal == .65
assert opened.opening > .95 and opened.attached is None and g.opening < .7""",
            """closing = robot.gripper("right", .70, wait=False)
m = robot.goto("right", by=[0,0,.02])
assert m.reached
assert closing.status == "completed" and closing.opening < .75
last = robot.gripper("right", "open", wait=False)""",
            """robot.gripper("right", "open")
assert last.status == "completed" and last.opening > .95
single = robot.gripper("left", "open")
assert single.holding is False""",
        ]
        env, _, rows = self.run_cells(cells)
        for row in rows:
            self.assertFalse(row.get("error"), row.get("error"))
        self.assertFalse(env.collisions)

    def test_closing_on_nothing_binds_nothing(self):
        cells = [
            """g = robot.gripper("right", .5)
assert g.attached is None and not g.holding
assert robot.find("cup").attached is None""",
            'robot.gripper("left", 1, wait=0)',
        ]
        _, _, rows = self.run_cells(cells)
        self.assertFalse(rows[0].get("error"), rows[0].get("error"))
        self.assertIn("布尔", rows[1]["error"])

    def test_async_results_survive_implicit_join_reuse_and_failure(self):
        cells = [
            """first = robot.goto("left", by=[0,0,.02], wait=False)
assert first.status == "running" and first.reached is None and first.err_mm is None""",
            """second = robot.goto("left", by=[0,0,.01])
assert second.reached, "第二次运动未到位"
assert first.status == second.status == "completed"
assert first.target_pose[2] < second.target_pose[2] - .005
assert first.err_mm < 8 and second.err_deg < 3.5""",
            """bad = robot.goto("left", [4,0,0], wait=False)
robot.goto("left", initial=True)""",
            """assert bad.status == "failed" and bad.reached is False
assert bad.err_mm is None and bad.reason
assert first.reached and second.reached""",
        ]
        _, _, rows = self.run_cells(cells)
        self.assertIn("Blocked", rows[2]["error"])
        for i in (0, 1, 3):
            self.assertFalse(rows[i].get("error"), rows[i].get("error"))
