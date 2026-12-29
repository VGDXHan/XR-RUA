"""Exercise the pour observer's hand-off to the 50 Hz writer without devices."""

import unittest
from types import SimpleNamespace

import numpy as np

from x1_rua.config import HZ
from x1_rua.l0.joint_planner import _rate_ratio
from x1_rua.l1.follow import BRAKE
from x1_rua.station.coordinator import Retraced, Stream
from x1_rua.station.pour_path import PROBE_RATE, PROBE_TICKS, STEP, LevelPath, PourPath, pace_for_return


def turn(ticks):
    u = np.linspace(0, 1, ticks)
    s = u * u * (3 - 2 * u)
    return np.column_stack((s, -0.3 * s**2, 0.4 * s, np.sin(s), np.cos(s), -s))


class PourPathTests(unittest.TestCase):
    def test_faster_return_keeps_both_endpoints_and_joint_limits(self):
        for count in (171, 151, 150, 149, 91):
            rows = turn(count)
            outward, planned, cruise = pace_for_return(rows, rows - .01, rows[:, 0])
            self.assertEqual(len(outward) % 3, 1)
            np.testing.assert_array_equal(outward[[0, -1]], rows[[0, -1]])
            np.testing.assert_allclose(planned, outward - .01)
            intervals = 3 * round((count - 1) / (3 * .85 * 1.5))
            if count == 91:
                self.assertGreater(len(outward) - 1, intervals)
            else:
                self.assertEqual(len(outward) - 1, intervals)
                speed = np.diff(outward[:, 0])
                np.testing.assert_allclose(speed[2*BRAKE:-2*BRAKE], cruise)
            full = np.vstack((outward[0], outward, Retraced.back(outward), outward[0]))
            self.assertLessEqual(_rate_ratio(full), 1)

    def test_adjust_tilt_both_ways_and_withdraw_without_replaying_corrections(self):
        rows = turn(151)
        path = LevelPath(rows, rows[:, 0], 0.7, 300)
        for tick, goal in ((45, 1.), (130, 0.3), (154, 0.15), (171, 0.42), (191, None)):
            path.mark_sent(tick)
            before = path.snapshot()
            path.aim(goal)
            np.testing.assert_array_equal(path[:tick + 2], before[:tick + 2])
        path.mark_sent(198)
        path.brake()
        flow = path.snapshot()
        self.assertLess(flow[-1, 0], flow[:, 0].max())
        outward, deviations = path.outward(flow * 0.01)
        np.testing.assert_array_equal(outward[-1], flow[-1])
        np.testing.assert_allclose(deviations[-1], flow[-1] * 0.01)
        self.assertTrue(np.all(np.diff(outward[:, 0]) >= -1e-12))
        self.assertLessEqual(_rate_ratio(np.vstack((flow, outward[::-1]))), 1)

    def test_probe_turns_back_without_holding_and_can_transfer_before_the_turn(self):
        rows = turn(151)
        path = LevelPath(rows, rows[:, 0], 0.5, 100, probe=True)
        self.assertEqual(path.held(len(path)), 0)
        self.assertLessEqual(path.snapshot()[:, 0].max(), 0.5)
        np.testing.assert_array_equal(path[-1], rows[0])
        path.mark_sent(path.back - 4)
        path.aim(0.8)
        self.assertEqual(path.held(len(path)), 100)
        self.assertAlmostEqual(path.snapshot()[:, 0].max(), 0.8)
        path.mark_sent(path.back - 1)
        before = path.snapshot()
        path.aim(1.)
        self.assertIs(before, path.snapshot())

    def test_slew_limited_increase_and_immediate_reversal(self):
        rows = turn(151)
        path = LevelPath(rows, rows[:, 0], 1., 100, probe=True, rate=0.25)
        self.assertLessEqual(np.diff(path.snapshot()[:, 0]).max(), 0.25 / 50 + 1e-12)
        for tick in range(10, 101, 10):
            path.mark_sent(tick)
            path.probe()
        path.brake()
        self.assertLessEqual(path.at.argmax(), 101 + BRAKE)
        self.assertLess(path.at[-1], 1e-9)
        self.assertLessEqual(_rate_ratio(path.snapshot()), 1)

    def test_each_clear_exposure_only_extends_the_probe_by_one_window(self):
        rows = turn(201)
        path = LevelPath(rows, rows[:, 0], 1., 100, probe=True, rate=0.25)
        self.assertEqual(path.back, 1 + PROBE_TICKS)
        for tick in range(12, 220, 12):
            path.mark_sent(tick)
            previous = path.snapshot()
            target = path.probe()
            np.testing.assert_array_equal(previous[:tick + 2], path[:tick + 2])
            self.assertLessEqual(path.back - tick - 2, PROBE_TICKS)
            self.assertLessEqual(target - path.handoff, STEP + 1e-12)
            self.assertLessEqual(path.snapshot()[tick:, 0].max() - previous[tick, 0], STEP + 1e-12)
            self.assertLessEqual(_rate_ratio(path.snapshot()), 1)
        # With no more images the existing trajectory returns, even without a brake request.
        self.assertEqual(path.held(len(path)), 0)
        self.assertGreater(path.snapshot()[:, 0].max(), 0.5)
        np.testing.assert_array_equal(path[-1], rows[0])
        path.mark_sent(path.back - 1)
        previous = path.snapshot()
        self.assertIsNone(path.probe())
        self.assertIs(previous, path.snapshot())

    def test_probe_times_the_tilt_instead_of_the_steepest_neighbour(self):
        rows = turn(151)
        path = LevelPath(rows, rows[:, 0], 1., 3 * HZ, probe=True, rate=np.radians(5))
        for tick in range(10, 301, 10):
            path.mark_sent(tick)
            path.probe()
        commanded = path.snapshot()[:301, 0]
        first = np.interp(np.radians(7), commanded, np.arange(len(commanded)))
        self.assertLessEqual(first / HZ, 7 / 5)
        for start in range(HZ, 5 * HZ, HZ):
            self.assertAlmostEqual(commanded[start + HZ] - commanded[start], PROBE_RATE, delta=np.radians(.1))

    def test_probe_respects_the_turnaround_budget_at_every_cutoff(self):
        rows = turn(151)
        path = LevelPath(rows, rows[:, 0], 1., 3 * HZ, probe=True, rate=np.radians(5))
        for tick in range(int(np.ceil(path.probe_clock[-1]))):
            path.mark_sent(tick)
            path.probe()
            sweep = path.snapshot()
            self.assertLessEqual(sweep[tick:, 0].max() - sweep[tick, 0], np.radians(3) + 1e-12)
            self.assertLessEqual(_rate_ratio(sweep), 1)
            np.testing.assert_array_equal(sweep[-1], rows[0])

    def test_stopping_from_every_tick_preserves_the_in_flight_command_and_rate_limits(self):
        for rows in (turn(71), turn(171)):
            path = LevelPath(rows, rows[:, 0], 1., 25)
            for tick in range(len(path) - 1):
                live = LevelPath(rows, rows[:, 0], 1., 25)
                live.mark_sent(tick)
                live.brake()
                np.testing.assert_array_equal(live[:tick + 2], path[:tick + 2])
                outward, _ = live.outward(np.zeros_like(live.snapshot()))
                self.assertLessEqual(_rate_ratio(np.vstack((live.snapshot(), outward[::-1]))), 1)

    def test_request_between_snapshot_and_dispatch_keeps_the_in_flight_row(self):
        rows = turn(151)
        path = PourPath(rows)
        stream = Stream({"left": path}, {}, lambda *_: None)
        device = SimpleNamespace(joint_feedback=lambda arm: None)
        row, sent = np.zeros(14), []
        while True:
            stream.refresh(row)
            if stream.tick == 65:
                path.brake()
            joints = {}
            stream.commands(device, row, joints, {})
            row[:6] = joints["left"]
            sent.append(joints["left"])
            stream.tick += 1
            if stream.tick == stream.length:
                break
        self.assertEqual(len(sent), 65 + BRAKE)
        self.assertEqual(len(stream.went["left"]), len(sent))
        np.testing.assert_array_equal(sent, path.snapshot())
        np.testing.assert_array_equal(sent[:66], rows[:66])
        np.testing.assert_array_equal(sent[-1], sent[-2])
        for q, original in zip(path.snapshot().T, rows.T, strict=True):
            np.testing.assert_allclose(q, np.interp(path.snapshot()[:, 0], rows[:, 0], original))

    def test_fast_turn_takes_longer_to_stop_within_joint_limits(self):
        rows = turn(71)
        path = PourPath(rows)
        path.mark_sent(40)
        path.brake()
        stop = path.snapshot()
        self.assertTrue(41 + BRAKE < len(stop) < len(rows))
        self.assertLessEqual(_rate_ratio(np.vstack((stop[0], stop, stop[-1]))), 1)
        path.brake()
        self.assertIs(stop, path.snapshot())

    def test_no_motion_before_start_and_no_delay_near_the_end(self):
        rows = turn(151)
        path = PourPath(rows)
        path.brake()
        np.testing.assert_array_equal(path.snapshot(), [rows[0], rows[0]])
        path = PourPath(rows)
        path.mark_sent(len(rows) - BRAKE)
        path.brake()
        np.testing.assert_array_equal(path.snapshot(), rows)
