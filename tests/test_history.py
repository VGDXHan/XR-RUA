"""Latest observations and optional summaries. No GPU or hardware."""

import threading
import unittest
from concurrent.futures import wait
from unittest.mock import Mock

import numpy as np

from x1_rua.history import History
from x1_rua.model import message


def texts(messages):
    return [m["content"][0]["text"] for m in messages]


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.compress = Mock()
        self.history = History(self.compress, "compress facts", self.log.append)
        self.addCleanup(self.history.close)

    def append(self, start, stop):
        for i in range(start, stop + 1):
            tool = message("tool", f"result-{i}", [np.zeros((2, 2, 3), np.uint8)])
            self.history.append(i, tool, calls=[{"name": f"code-{i}"}])

    def wait_for_worker(self):
        future = self.history._pending[0]
        self.assertFalse(wait([future], timeout=3).not_done)

    def test_no_compression_retains_only_latest_feedback(self):
        history = History(None, None, self.log.append)
        self.addCleanup(history.close)
        self.assertIsNone(history.latest)
        photo = np.zeros((2, 2, 3), np.uint8)
        history.append(1, message("tool", "with photo", [photo]))
        history.append(2, message("tool", "no photo"))
        self.assertEqual(history.latest, message("tool", "no photo"))
        self.assertEqual(history.summary(), "")
        self.assertFalse(history._entries)

    def test_slow_worker_preserves_latest_and_recompresses_previous_record(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def worker(request, stop):
            self.assertEqual([part["role"] for part in request], ["system", "user"])
            self.assertTrue(all(len(part["content"]) == 1 for part in request))
            if not entered.is_set():
                entered.set()
                release.wait(3)
                return "earlier facts"
            return "combined facts"

        self.compress.side_effect = worker
        self.append(1, 3)
        self.compress.assert_not_called()
        self.append(4, 4)
        self.assertTrue(entered.wait(1))
        self.append(5, 9)
        self.assertEqual(self.history.summary(), "")
        snapshot = self.history.latest
        self.assertEqual(len(snapshot["content"]), 2)
        self.assertEqual(snapshot["content"][0]["text"], "result-9")
        self.compress.assert_called_once()
        first_input = texts(self.compress.call_args.args[0])[1]
        self.assertIn("result-4", first_input)
        self.assertNotIn("result-5", first_input)
        release.set()
        self.wait_for_worker()
        self.assertIn("earlier facts", self.history.summary())
        self.assertIs(self.history.latest, snapshot)
        self.wait_for_worker()
        second_input = texts(self.compress.call_args.args[0])[1]
        self.assertIn("earlier facts", second_input)
        self.assertIn("code-5", second_input)
        self.assertIn("result-8", second_input)
        self.assertNotIn("code-4", second_input)
        self.assertNotIn("code-9", second_input)
        second = self.history.summary()
        self.assertIn("combined facts", second)
        self.assertNotIn("earlier facts", second)
        self.assertIs(self.history.latest, snapshot)

    def test_latest_wrist_observation_reaches_policy_before_replacement(self):
        self.compress.return_value = "confirmed results"
        self.append(1, 4)
        self.wait_for_worker()
        self.assertEqual(self.history.summary(), "")
        self.assertEqual(len(self.history.latest["content"]), 2)
        self.append(5, 5)
        self.assertIn("confirmed results", self.history.summary())
        self.assertEqual(self.history.latest["content"][0]["text"], "result-5")

    def test_failure_and_retry_preserve_the_same_prefix(self):
        self.compress.side_effect = [RuntimeError("no memory"), "recovered", "next"]
        self.append(1, 4)
        self.wait_for_worker()
        self.append(5, 5)
        self.assertEqual(self.history.summary(), "")
        self.assertEqual(self.history.latest["content"][0]["text"], "result-5")
        self.assertIn("no memory", self.log[-1])
        self.append(6, 9)
        self.wait_for_worker()
        self.assertEqual(
            self.compress.call_args_list[0].args[0], self.compress.call_args_list[1].args[0]
        )
        self.assertIn("recovered", self.history.summary())

    def test_compression_uses_actual_readings_instead_of_command_coordinates(self):
        self.compress.return_value = "T1 right at (0.776, -0.275, 0.154)"
        self.history.append(
            1,
            message("tool", "(no output)"),
            code="robot.goto('right', (0.765,-0.271,0.08))",
            calls=[{"name": "goto"}],
            readings=["Move right: at (0.776, -0.275, 0.154)"],
        )
        error = (
            "Traceback:\nrobot.goto('right', (0.765,-0.271,0.06))\nNotExecuted: Path leaves joint limits"
        )
        self.history.append(2, message("tool", error), error=error)
        self.append(3, 4)
        self.wait_for_worker()
        data = texts(self.compress.call_args.args[0])[1]
        self.assertNotIn("0.08", data)
        self.assertNotIn("0.06", data)
        self.assertIn("0.154", data)
        self.append(5, 5)
        self.assertIn("T2 error: NotExecuted: Path leaves joint limits", self.history.summary())

    def test_compression_does_not_change_a_ratio_to_mm(self):
        self.compress.return_value = "T1 left opening 0.447mm"
        self.history.append(1, message("tool", "opening 0.447"))
        self.append(2, 4)
        self.wait_for_worker()
        self.append(5, 5)
        self.assertEqual(self.history.summary(), "")
        self.assertIn("历史压缩失败", self.log[-1])

    def test_empty_response_and_tool_output_are_rejected(self):
        self.compress.return_value = "<tool_call>python()</tool_call>"
        self.append(1, 4)
        self.wait_for_worker()
        self.append(5, 5)
        self.assertEqual(self.history.summary(), "")
        self.compress.return_value = " "
        self.append(6, 9)
        self.wait_for_worker()
        self.assertEqual(self.history.summary(), "")
        self.assertEqual(self.history.latest["content"][0]["text"], "result-9")

    def test_close_signals_only_this_session_and_discards_late_results(self):
        entered, stopped = threading.Event(), threading.Event()

        def worker(request, cancel):
            entered.set()
            if cancel.wait(2):
                stopped.set()
            return "late result"

        self.compress.side_effect = worker
        self.append(1, 5)
        self.assertTrue(entered.wait(1))
        self.history.close()
        self.assertTrue(stopped.wait(1))
        self.assertEqual(self.history.summary(), "")
        self.assertEqual(self.history.latest["content"][0]["text"], "result-5")
