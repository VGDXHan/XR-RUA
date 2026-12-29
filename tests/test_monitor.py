"""Offline monitoring through the station kernel, with no service or device."""

import json
import unittest
from threading import Event
from unittest.mock import Mock, patch

import httpx
import numpy as np

from tests import test_harness_flow as flow
from tests.test_inbox import finish, until
from tests.test_rua import tool_reply
from x1_rua.action import monitor_scope
from x1_rua.agent.monitor import decision
from x1_rua.model import ASTRA, ChatModel, parse
from x1_rua.runtime import Engines
from x1_rua.station.place import Descent


def watch(code, instruction="观察物体"):
    return tool_reply("python", {"monitor": {"instruction": instruction, "views": ["head"]}, "code": code})


class ProtocolTests(unittest.TestCase):
    def test_monitor_is_optional(self):
        for value in (None, {"instruction": "观察"}):
            args = {"monitor": value, "code": "pass"}
            self.assertEqual(parse(tool_reply("python", args)), ("python", args))
        for value in ({}, {"instruction": "观察", "views": ["ISO"]}, "观察"):
            self.assertEqual(parse(tool_reply("python", {"monitor": value, "code": "pass"})), (None, {}))
        for value in (-1, 101, True):
            with self.assertRaises(ValueError):
                decision(json.dumps({"speed": value, "reason": "test"}))

    def test_separate_model_selection(self):
        with patch.dict("os.environ", RUA_MONITOR_MODEL=ASTRA, OPENAI_API_KEY="test"):
            engines = Engines(vision=Mock())
            engines.configure("test", model="glm-5.3-flash")
            self.assertEqual(engines.require_monitor().model, ASTRA)
            self.assertEqual(engines.policy.model, "glm-5.3-flash")

    def test_retime_preserves_sent_rows_geometry_and_depth(self):
        depth = np.linspace(0, .08, 201)
        rows = np.outer(depth, np.arange(6))
        path = Descent(None, "left", rows, depth)
        path.mark_sent(20)
        path.retime(25)
        np.testing.assert_array_equal(path.snapshot()[:22], rows[:22])
        self.assertAlmostEqual(path.depth[100] - path.depth[99], .0001, delta=.000001)
        prefix = path.snapshot()[:102].copy()
        path.mark_sent(100)
        path.retime(100)
        np.testing.assert_array_equal(path.snapshot()[:102], prefix)
        np.testing.assert_allclose(path.snapshot(), np.outer(path.depth, np.arange(6)))
        np.testing.assert_allclose(path.snapshot()[-1], rows[-1])
        self.assertAlmostEqual(path.depth[150] - path.depth[149], .0004, delta=.000004)


class MonitorTests(unittest.TestCase):
    setUp = flow.FlowTests.setUp
    start = flow.FlowTests.start
    factory = flow.FlowTests.factory
    record = flow.FlowTests.record

    def test_astra_observes_without_tools_and_interrupts_an_inflight_main_request(self):
        sent = []
        def serve(request):
            sent.append(json.loads(request.content))
            until(lambda: len(self.model.requests) == 2)
            return httpx.Response(200, json={"status": "completed", "output": [
                {"type": "message", "content": [{"type": "output_text",
                 "text": '{"speed":0,"reason":"已接触"}'}]}
            ]})

        self.observer = ChatModel("test", model=ASTRA, transport=httpx.MockTransport(serve))
        def generate(model, history, cancel, *, tools, max_tokens=4096, on_prefix=None):
            model.requests.append("".join(p.get("text", "") for p in history[1]["content"]))
            if len(model.requests) == 1:
                return watch("robot.goto('left', initial=True, wait=False)")
            if len(model.requests) == 2:
                cancel.wait(2)
                return None
            return finish()
        with patch.object(flow.Model, "generate", generate):
            self.start("start", "in flight", finish())()
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["model"], ASTRA)
        self.assertNotIn("tools", sent[0])
        self.assertEqual(sent[0]["input"][1]["content"][-1]["type"], "input_image")
        self.assertIn("已接触", self.model.requests[2].split("[Observations]")[-1])
        self.assertFalse(self.arms.ended)

    def test_trailing_monitor_is_registered_before_the_first_motion(self):
        started = Event()
        def generate(model, history, cancel, *, tools, max_tokens=4096, on_prefix=None):
            if started.is_set():
                return finish()
            args = {"code": "robot.goto('left', initial=True)\npass", "monitor": {"instruction": "看物体"}}
            on_prefix(json.dumps(args).split("pass")[0])
            self.assertFalse(started.wait(.05))
            return tool_reply("python", args)

        def move(arms, name):
            self.assertEqual(monitor_scope.get().instruction, "看物体")
            started.set()

        self.observer = Mock()
        self.observer.answer.return_value = '{"speed":null,"reason":"观察中"}'
        with patch.object(flow.Model, "generate", generate), patch.object(flow.Arms, "_move", move):
            self.start("first", finish())()
        self.assertTrue(started.is_set())
        self.assertFalse(self.record(1)["streamed_units"])

    def test_two_monitors_only_change_their_own_descent(self):
        self.observer = Mock()
        both = Event()
        def answer(history, cancel, *, timeout):
            both.wait(3)
            left = "看左边" in history[1]["content"][0]["text"]
            return json.dumps({"speed": 25 if left else 75, "reason": "变速"})
        self.observer.answer.side_effect = answer
        paths = {}
        def move(arms, name):
            arm = name.split()[0]
            depths = np.linspace(0, .08, 201)
            path = Descent(arms.robot, arm, np.outer(depths, np.ones(6)), depths)
            paths[arm] = path
            arms.robot.descents[arm] = path
            if len(paths) == 2:
                both.set()
            until(lambda: path.speed != 100)
            del arms.robot.descents[arm]
        with patch.object(flow.Arms, "_move", move):
            self.start(watch("robot.goto('left', initial=True, wait=False)", "看左边"),
                       watch("robot.goto('right', initial=True)", "看右边"), finish())()
        self.assertEqual({k: p.speed for k, p in paths.items()}, {"left": 25, "right": 75})

    def test_stop_interrupts_both_and_skips_queue(self):
        def answer(history, cancel, *, timeout):
            until(lambda: len(self.arms.began) == 2)
            return '{"speed":0,"reason":"达到监测条件"}'

        self.observer = Mock(answer=Mock(side_effect=answer))
        code = """robot.goto('left', initial=True, wait=False)
robot.goto('left', initial=True, wait=False)
robot.goto('right', initial=True)"""
        self.start(watch(code), finish())()
        self.assertEqual(self.arms.ended, [])
        self.assertEqual(len(self.arms.began), 2)
        self.assertIn("达到监测条件", self.model.requests[1].text)
        self.assertIn("SKIPPED", [a["status"] for a in self.record(1)["actions"]])
        self.assertEqual(self.observer.answer.call_count, 1)
        parts = self.observer.answer.call_args.args[0][1]["content"]
        self.assertIn("[Observations]", parts[0]["text"] + parts[2]["text"])
        self.assertEqual(parts[-1]["type"], "image_url")
        self.assertNotIn("[History]", str(parts))

    def test_next_turn_independent_and_late_stop_ignored(self):
        seen = Event()
        exited = Event()
        scopes = {}
        def answer(history, cancel, *, timeout):
            seen.set()
            cancel.wait(3)
            exited.set()
            return '{"speed":0,"reason":"已经过期"}'

        def move(arms, name):
            scopes[name] = monitor_scope.get()
            if name == "left goto":
                seen.wait(3)
                until(lambda: "right goto" in scopes)
            else:
                exited.wait(3)
            arms.ended.append((name, 0))

        self.observer = Mock(answer=Mock(side_effect=answer))
        with patch.object(flow.Arms, "_move", move):
            self.start(watch("robot.goto('left', initial=True, wait=False)"),
                       "robot.goto('right', initial=True)", finish())()
        self.assertTrue(exited.is_set())
        self.assertTrue(scopes["left goto"].cancel.is_set())
        self.assertIsNone(scopes["right goto"])
        self.assertNotIn("已经过期", self.model.requests[-1].text)

    def test_latest_frame_and_speed_scope(self):
        self.observer = Mock()
        self.observer.answer.side_effect = ['{"speed":25,"reason":"接近"}', '{"speed":null,"reason":"观察中"}']
        def move(arms, name):
            scope = monitor_scope.get()
            until(lambda: scope.speed == 25)
            with arms.scene.cv:
                arms.scene.fresh()
                arms.scene.cv.notify_all()
            until(lambda: scope.reason == "观察中")
            self.assertEqual(scope.speed, 25)
        with patch.object(flow.Arms, "_move", move):
            self.start(watch("robot.goto('left', initial=True)"), finish())()
        self.assertEqual(self.observer.answer.call_count, 2)
        self.assertEqual(sum(p["type"] == "image_url" for p in self.observer.answer.call_args.args[0][1]["content"]), 2)
