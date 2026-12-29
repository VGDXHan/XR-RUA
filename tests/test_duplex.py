"""Offline transport, sandbox and task scheduling. No SDK/API requests."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import httpx

from tests.kernel_fixture import run
from tests.test_rua import FakeDevice, Responses, tool_reply
from x1_rua.agent.units import complete_lines, preview_code, split
from x1_rua.model import GLMModel
from x1_rua.runtime import Engines


def event(delta=None, finish=None):
    data = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}]}
    return ("data: " + json.dumps(data) + "\n\n").encode()


def call(fragment, name=None):
    fn = {"arguments": fragment}
    if name:
        fn["name"] = name
    return event({"tool_calls": [{"id": "call", "index": 0, "type": "function", "function": fn}]})


class Chunks(httpx.AsyncByteStream):
    def __init__(self, parts):
        self.parts = parts

    async def __aiter__(self):
        for piece in self.parts:
            if isinstance(piece, Event):
                for _ in range(100):
                    if piece.is_set():
                        break
                    await asyncio.sleep(0.01)
                else:
                    raise AssertionError("pre-execution did not overlap generation")
            else:
                yield piece


def stream(parts):
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Chunks(parts))


def response(code):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "tool_calls", "message": tool_reply("python", {"code": code})}]
        },
    )


class DuplexTests(unittest.TestCase):
    def setUp(self):
        self.device = FakeDevice()
        self.addCleanup(self.device.close)
        self.engines = Engines()
        self.engines.dense = None
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("x1_rua.runtime.ROOT", self.root))
        self.cancel = Event()
        self.requests = []

    def invoke(self, *replies, limit=None):
        sequence = iter(replies)

        def post(req):
            payload = json.loads(req.content)
            self.requests.append(payload)
            answer = next(sequence)
            return answer() if callable(answer) else answer

        self.engines.policy = GLMModel("mock", model="glm-5.3-flash", transport=httpx.MockTransport(post))
        return run(
            self.device,
            "test",
            self.cancel,
            self.engines,
            Mock(),
            Mock(),
            max_turns=limit or len(replies),
        )

    def test_streamed_skill_does_not_feed_the_python_consumer(self):
        from x1_rua.model import message, parse
        from x1_rua.prompts import Prompts

        prompts = Prompts(station=True)
        response = stream([
            call('{"names":["shake",', "skill"), call('"pour"]}'), event(finish="tool_calls"), b"data: [DONE]\n\n",
        ])
        client = GLMModel("mock", model="glm-5.3-flash", transport=httpx.MockTransport(lambda request: response))
        prefix = Mock()
        reply = client.generate([message("system", prompts.system), message("user", "摇匀后倒入杯中")],
                                self.cancel, tools=prompts.tools, on_prefix=prefix)
        self.assertEqual(parse(reply), ("skill", {"names": ["shake", "pour"]}))
        prefix.assert_not_called()

    def test_preview_includes_unfinished_lines_without_executing_them(self):
        raw = r'{"views":["head"],"code":"a=1\nrobot.find(\"\u676f\u5'
        self.assertEqual(preview_code(raw), 'a=1\nrobot.find("杯')
        self.assertEqual(complete_lines(raw), "a=1\n")
        self.assertEqual(preview_code(r'{"code":"robot.wait()","views":[]}'), "robot.wait()")

    def test_unit_boundaries(self):
        self.assertEqual(complete_lines(r'{"code":"print(123)\\n'), "")
        self.assertEqual(complete_lines(r'{"code":"a=1\nprint('), "a=1\n")
        self.assertFalse(split("if True:\n  print(1)\n", final=False))
        steps = split("x = (1 +\n2)\nassert x == 3, 'no'\n", final=False)
        self.assertEqual([s.line for s in steps], [1, 3])
        self.assertEqual(steps[1].code, "assert x == 3, 'no'")
        self.assertEqual(len(split("if True:\n  x=1\nelse:\n  x=2\n", final=True)), 1)

    def test_results_of_the_station_tools_are_kept_in_the_record(self):
        from types import SimpleNamespace

        from x1_rua.duplex import Ledger

        results = {
            "pour": {"message": "倒了 3 秒"}, "shake": {"message": "放完"}, "bind": {"attached": "O1"}, "find": {"id": "O1"},
        }
        robot = SimpleNamespace(api=results, emit=Mock(), dispatch=lambda name, *_: results[name], call_id=None)
        ledger = Ledger(robot, 3)
        for name in results:
            ledger.dispatch(name, (), {})
        kept = [call.get("result") for call in ledger.calls]
        self.assertEqual(kept, ["{'message': '倒了 3 秒'}", "{'message': '放完'}", "{'attached': 'O1'}", None])
        self.assertIn("T3.A1 pour COMPLETED {'message': '倒了 3 秒'}", ledger.text())

    def test_streamed_find_runs_once_before_decode_finishes(self):
        ready = Event()

        def segment(*args):
            ready.set()
            return Responses.segment(*args)

        self.engines.segment = Mock(side_effect=segment)
        code = "m=robot.find('head','cup')\nprint(m[0].box)"
        raw = json.dumps({"code": code})
        prefix, suffix = raw.split("print")
        self.invoke(
            stream(
                [
                    event({"reasoning_content": "ignore"}),
                    call(prefix[:5], "python"),
                    call(prefix[5:]),
                    ready,
                    call("print" + suffix),
                    event(finish="tool_calls"),
                    b"data: [DONE]\n\n",
                ]
            )
        )
        self.assertEqual(self.engines.segment.call_count, 1)
        info = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertIn("(20, 10, 59, 39)", info["output"])
        self.assertEqual(info["streamed_prefix"], "find")
        self.assertFalse(self.device.calls)

    def test_stream_truncated_or_extra_call_never_moves(self):
        cmd = json.dumps({"code": "robot.gripper('left',0)\n"})
        for suffix in [
            [],
            [event(finish="length"), b"data: [DONE]\n\n"],
            [event({"tool_calls": [{"index": 1}]}), event(finish="tool_calls"), b"data: [DONE]\n\n"],
        ]:
            self.assertIn("轮数", self.invoke(stream([call(cmd, "python"), *suffix])))
        self.assertFalse(self.device.calls)

    def test_interrupted_cell_has_skipped_tail(self):
        self.invoke(response("x=5\nraise ValueError('stop')\nrobot.gripper('left',0)"), response("pass"))
        msg = str(self.requests[1])
        for state in ["T1.S1 L1 COMPLETED", "T1.S2 L2 FAILED", "T1.S3 L3 SKIPPED"]:
            self.assertIn(state, msg)
        self.assertFalse(self.device.calls)

    def test_motion_starts_before_tail_and_next_turn_waits_for_completion(self):
        moved, done = Event(), Event()
        execute = self.device.execute

        def move(*args, **kwargs):
            moved.set()
            result = execute(*args, **kwargs)
            done.set()
            return result

        def next_turn():
            self.assertTrue(done.is_set())
            return response("print(v)")

        self.device.execute = move
        raw = json.dumps(
            {"code": "v=1\n# T1.S2 试提\nrobot.goto('left',by=(0,0,.02))\nassert v == 1\nv+=1\nprint(v)"}
        )
        head, tail = raw.split("assert")
        self.invoke(
            stream(
                [
                    call(head, "python"),
                    moved,
                    call("assert" + tail),
                    event(finish="tool_calls"),
                    b"data: [DONE]\n\n",
                ]
            ),
            next_turn,
        )
        self.assertEqual(len(self.device.calls), 1)
        self.assertEqual(len(self.requests), 2)
        self.assertIn("T1.S2 L3 COMPLETED", str(self.requests[1]))
        self.assertIn("T1.S3 L4 COMPLETED", str(self.requests[1]))
        self.assertIn("T1.S4 L5 COMPLETED", str(self.requests[1]))
        self.assertNotIn("RUNNING ·", str(self.requests[1]))
        self.assertFalse(list(self.root.glob("**/lookahead")))
        info = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertEqual(info["variables"]["v"], "int=2")
        self.assertEqual(info["streamed_units"], 2)
        self.assertEqual(info["statements"][1]["intent"], "试提")

    def test_guard_failure_discards_queued_motion_and_preserves_assignments(self):
        self.invoke(
            response(
                "v=42\nrobot.gripper('left',0.6)\nassert False,'未确认'\nrobot.gripper('right',0.5)\nv=1"
            ),
            response("print(v)"),
        )
        self.assertEqual(len(self.device.calls), 1)
        self.assertIn("未确认", str(self.requests[1]))
        info = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertEqual(
            [r["status"] for r in info["statements"]],
            ["COMPLETED", "COMPLETED", "FAILED", "SKIPPED", "SKIPPED"],
        )
        last = json.loads(next(self.root.rglob("round_002/execution.json")).read_text())
        self.assertEqual(last["output"].strip(), "42")

    def test_guard_revokes_inflight_generation(self):
        prefix = json.dumps(
            {"code": "x=42\nassert False,'拒绝'\nrobot.gripper('left',0.2)\npass"}
        ).split("pass")[0]
        self.invoke(stream([call(prefix, "python"), Event()]), response("print('replanned')"))
        self.assertFalse(self.device.calls)
        self.assertIn("拒绝", str(self.requests[1]))
        record = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertTrue(record["generation_cancelled"])

    def test_streamed_leading_asserts_stop_before_motion(self):
        code = "assert robot.state().left.gripper >= 0\nassert False, '暂停'\nrobot.gripper('left',.2)\npass"
        prefix = json.dumps({"code": code}).split("pass")[0]
        self.invoke(stream([call(prefix, "python"), Event()]), response("print('replanned')"))
        info = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertTrue(info["generation_cancelled"])
        self.assertEqual([r["status"] for r in info["statements"]], ["COMPLETED", "FAILED", "SKIPPED"])
        self.assertFalse(self.device.calls)

    def test_late_broken_stream_never_replays_executed_prefix(self):
        sent = Event()
        execute = self.device.execute

        def move(*a, **kw):
            result = execute(*a, **kw)
            sent.set()
            return result

        self.device.execute = move
        prefix = json.dumps({"code": "robot.gripper('left',0.6)\npass"}).split("pass")[0]
        self.invoke(stream([call(prefix, "python"), sent]), response("print('接着做')"))
        self.assertEqual(len(self.device.calls), 1)
        after = str(self.requests[1])
        self.assertIn("GLM 工具流中断或格式无效，代码只收到上面这些", after)
        self.assertIn("T1.S1 L1 COMPLETED", after)
        record = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertEqual(len(record["actions"]), 1)

    def test_a_stream_that_keeps_breaking_ends_the_task(self):
        cmd = json.dumps({"code": "robot.gripper('left',0)\n"})
        result = self.invoke(*(stream([call(cmd, "python")]) for _ in range(4)))
        self.assertIn("连续三轮", result)
        self.assertEqual(len(self.requests), 3)

    def test_consecutive_failed_checks_are_bounded(self):
        result = self.invoke(*(response("v=0\nassert False\nrobot.goto('left',initial=True)") for _ in range(4)))
        self.assertIn("连续三轮", result)
        self.assertEqual(len(self.requests), 3)
        self.assertFalse(self.device.calls)

    def test_watchdog_revokes_stuck_stream(self):
        with (
            patch("x1_rua.agent.executor.WATCHDOG_SECONDS", 0.12),
            self.assertRaisesRegex(RuntimeError, "看门狗"),
        ):
            self.invoke(stream([Event()]))
        self.assertTrue(self.cancel.is_set())
        self.assertFalse(self.device.calls)

    def test_adjacent_observations_preserve_mask_identity_without_repeat(self):
        ready = Event()
        labels = []

        def segment(rgb, label, *args):
            labels.append(label)
            if len(labels) == 2:
                ready.set()
            return Responses.segment(rgb, label, *args)

        self.engines.segment = segment
        raw = json.dumps(
            {"code": "a=robot.find('head','red')\nb=robot.find('head','blue')\nprint(a[0].seq,b[0].seq)"}
        )
        prefix, tail = raw.split("print")
        self.invoke(
            stream(
                [
                    call(prefix, "python"),
                    ready,
                    call("print" + tail),
                    event(finish="tool_calls"),
                    b"data: [DONE]\n\n",
                ]
            )
        )
        info = json.loads(next(self.root.rglob("round_001/execution.json")).read_text())
        self.assertEqual(labels, ["red", "blue"])
        self.assertEqual(info["output"].strip(), "1 2")

    def delayed_motion(self):
        requested, returned = Event(), Event()
        execute = self.device.execute

        def move(*args, **kwargs):
            if not returned.is_set():
                self.assertTrue(requested.wait(2), "no overlap")
                result = execute(*args, **kwargs)
                returned.set()
                return result
            return execute(*args, **kwargs)

        self.device.execute = move
        return requested, returned

    def test_cross_turn_starts_early_but_waits_for_the_motion_to_return(self):
        requested, returned = self.delayed_motion()
        right_started = Event()
        execute = self.device.execute

        def move(*args, **kwargs):
            if self.device.calls:
                self.assertTrue(returned.is_set())
                right_started.set()
            return execute(*args, **kwargs)

        self.device.execute = move
        first = "robot.gripper('left',.5)"
        second = "robot.gripper('right',.4)\nprint(123)"
        head, tail = json.dumps({"code": second}).split("print")

        def early():
            self.assertFalse(returned.is_set())
            self.assertFalse(self.device.calls)
            requested.set()
            return stream(
                [
                    call(head, "python"),
                    right_started,
                    call("print" + tail),
                    event(finish="tool_calls"),
                    b"data: [DONE]\n\n",
                ]
            )

        self.invoke(response(first), early, response("pass"))
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(len(self.device.calls), 2)
        self.assertIn("[In flight] T1.S1", str(self.requests[1]))
        self.assertIn("运动中", str(self.requests[1]))
        self.assertIn("第 2 轮", str(self.requests[1]))
        self.assertNotIn("从 S2 开始", str(self.requests[1]))
        self.assertIn("T2.S3 L2 COMPLETED", str(self.requests[2]))
        self.assertNotIn("[Execution State] T1", str(self.requests[2]))
        from x1_rua.agent.events import metrics, read_events
        from x1_rua.sim.workbench import collect

        folder = next(self.root.glob("logs/*"))
        events = list(read_events(folder / "events.jsonl"))
        done = next(
            e for e in events if e["event"] == "rpc" and e["rpc"] == "T1.A1" and e["status"] == "COMPLETED"
        )
        step = next(e for e in events if e["event"] == "unit" and e["unit"] == "T2.S2")
        self.assertLess(done["seq"], step["seq"])
        self.assertEqual(metrics(folder)["lookahead_used"], 1)
        board = collect(self.root)
        self.assertEqual(board["rounds"][0]["ahead"]["status"], "已采用")
        self.assertEqual(board["rounds"][1]["input"], board["rounds"][0]["ahead"]["input"])
        self.assertIn("T1.S1", board["rounds"][1]["input"])

    def blocked_motion(self):
        """The first motion overlaps the early request, then the motion layer rejects it."""
        from rua_harness.kernel.host import CallFailed

        requested = Event()

        def move(*args, **kwargs):
            self.assertTrue(requested.wait(2), "no overlap")
            raise CallFailed("Blocked", "未合拢")

        self.device.execute = move
        return requested

    def test_failed_motion_drops_buffered_actions_and_requests_fresh_input(self):
        requested = self.blocked_motion()

        def early():
            requested.set()
            return response("robot.gripper('right',.4)")

        self.invoke(
            response("robot.gripper('left',.5)"),
            early,
            response("print('恢复')"),
            limit=2,
        )
        self.assertFalse(self.device.calls)
        self.assertEqual(len(self.requests), 3)
        fresh = "".join(p.get("text", "") for p in self.requests[2]["messages"][1]["content"])
        self.assertIn("T1.S1 L1 FAILED", fresh)
        self.assertNotIn("[In flight]", fresh)
        self.assertNotIn("gripper('right',.4)", fresh)
        self.assertIn("未合拢", fresh)
        from x1_rua.agent.events import metrics

        summary = metrics(next(self.root.glob("logs/*")))
        self.assertEqual(summary["lookahead_discarded"], 1)
        self.assertEqual(summary["lookahead_used"], 0)

    def test_failed_motion_revokes_streamed_next_turn(self):
        requested = self.blocked_motion()

        def early():
            requested.set()
            return stream([call(r'{"code":"robot.gripper(\"right\",.4)\n', "python"), Event()])

        self.invoke(
            response("robot.gripper('left',.5)"),
            early,
            response("print('恢复')"),
            limit=2,
        )
        self.assertFalse(self.device.calls)
        self.assertIn("未合拢", str(self.requests[-1]))
        info = json.loads(next(self.root.glob("**/lookahead/execution.json")).read_text())
        self.assertEqual(info["status"], "cancelled")

    def test_no_cross_turn_after_requesting_images(self):
        self.invoke(
            response(
                "robot.look('all')\nrobot.gripper('left',.5)"
            ),
            response("print(9)"),
        )
        parts = self.requests[1]["messages"][1]["content"]
        self.assertIn("T1.S2 L2 COMPLETED", "".join(p.get("text", "") for p in parts))
        self.assertFalse(list(self.root.glob("**/lookahead")))

    def test_edited_prompt_discards_early_response(self):
        import shutil

        from x1_rua import prompts

        directory = shutil.copytree(prompts.DIRECTORY, self.root / "prompts")
        requested, _ = self.delayed_motion()

        def early():
            path = directory / "common/rap.md"
            path.write_text(path.read_text() + "\n规则更新")
            requested.set()
            return response("robot.gripper('right',.4)")

        with patch.object(prompts, "DIRECTORY", directory):
            self.invoke(
                response("robot.gripper('left',.5)"),
                early,
                response("print(7)"),
                limit=2,
            )
        self.assertEqual(len(self.device.calls), 1)
        self.assertIn("规则更新", self.requests[-1]["messages"][0]["content"])
        from x1_rua.agent.events import metrics

        summary = metrics(next(self.root.glob("logs/*")))
        self.assertEqual(summary["lookahead_discarded"], 1)

    def test_failed_stream_cannot_execute_already_buffered_code(self):
        requested, _ = self.delayed_motion()

        def early():
            requested.set()
            return stream([event(finish="length"), b"data: [DONE]\n\n"])

        self.invoke(
            response("robot.gripper('left',.5)"),
            early,
            response("print(9)"),
            limit=2,
        )
        self.assertEqual(len(self.device.calls), 1)
        self.assertEqual(len(self.requests), 3)
        latest = json.loads(next(self.root.glob("**/round_002/execution.json")).read_text())
        self.assertEqual(latest["output"].strip(), "9")
        self.assertNotIn("source", latest)

    def test_streamed_ack_with_prose_is_retried_without_a_side_effect(self):
        head = event({"content": "robot.gripper('left',0)"})
        body = stream(
            [
                head,
                call(r'{"code":"print(\"submitted\")\n', "python"),
                call('"}'),
                event(finish="tool_calls"),
                b"data: [DONE]\n\n",
            ]
        )
        self.invoke(body, response("print(1)"))
        info = json.loads(next(self.root.glob("**/round_001/execution.json")).read_text())
        self.assertEqual(info["status"], "invalid_call")
        self.assertFalse(info["statements"])
        self.assertFalse(self.device.calls)

    def test_removed_require_after_streamed_action_preserves_the_move(self):
        sent = Event()
        execute = self.device.execute

        def move(*a, **kw):
            result = execute(*a, **kw)
            sent.set()
            return result

        self.device.execute = move
        code = "robot.goto('left',by=(0,0,.02))\nrequire(robot.state().left.at[2] > 0)"
        head, tail = json.dumps({"code": code}).split("require")
        self.invoke(
            stream(
                [
                    call(head, "python"),
                    sent,
                    call("require" + tail),
                    event(finish="tool_calls"),
                    b"data: [DONE]\n\n",
                ]
            ),
            response("print(robot.state())"),
        )
        self.assertEqual(len(self.device.calls), 1)
        feedback = "".join(p.get("text", "") for p in self.requests[1]["messages"][1]["content"])
        self.assertIn("T1.S1 L1 COMPLETED", feedback)
        self.assertIn("实测误差", feedback)
        self.assertIn("NameError", feedback)

    def test_views_in_either_order_do_not_delay_streaming_or_bypass_validation(self):
        from x1_rua.model import parse
        from x1_rua.view_selection import select_views

        self.assertEqual(select_views(["ISO", "XY"]), ("head", "XY", "ISO"))
        self.assertEqual(select_views([]), ("head",))
        self.assertEqual(select_views(["left_wrist", "left_wrist"]), ("left_wrist",))
        for invalid in ("head", ["all"], ["overview"], ["fake", "left_wrist"], None, [123]):
            self.assertEqual(
                parse(tool_reply("python", {"code": "print(1)", "views": invalid})), (None, {})
            )
        for args in ({"code": "v=2", "views": ["XY"]}, {"views": ["left_wrist"], "code": "v=2"}):
            self.assertEqual(parse(tool_reply("python", args)), ("python", args))
        self.assertEqual(complete_lines(r'{"views":["XY","head"],"code":"x=1\nprint('), "x=1\n")
        self.assertEqual(complete_lines(r'{"views":["missing"],"code":"robot.wait(1)\n'), "")
