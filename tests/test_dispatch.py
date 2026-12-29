"""The 50 Hz loop with an arm that sags and checks that take as long as the real ones. No ROS, devices or simulator."""

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Condition, Event, Thread, Timer
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np

from x1_rua.config import ARMS, HZ
from x1_rua.l0.geometry import World
from x1_rua.l0.motion import ArmConflict
from x1_rua.l1.follow import LivePath
from x1_rua.l1.plan_view import StationDisplay
from x1_rua.l1.scene import JOINT_TOLERANCE
from x1_rua.station.coordinator import (
    ENTRY_TICKS,
    NEAR_TICKS,
    Retraced,
    Stream,
    TrajectoryCoordinator,
)
from x1_rua.station.motion import Motion
from x1_rua.station.squeeze import Closing

CHECK_S = 0.1


class Arms:
    """Follows what it is sent two ticks late. J4 of the left arm ends up 2 degrees low."""

    simulated = False

    def __init__(self):
        self.gripper_targets, self.ticks, self.queue = {}, [], [np.zeros(12)] * 3
        self.sag = np.zeros(12)

    def start_stream(self, paths):
        pass

    def state(self):
        q = self.queue[-3] - self.sag
        return np.r_[q[:6], 1.0, q[6:], 1.0]

    def joint_feedback(self, arm):
        return None

    def send_tick(self, joints, grips):
        q = self.queue[-1].copy()
        for arm, rows in joints.items():
            q[6 * ARMS.index(arm) :][:6] = rows
        self.queue.append(q)
        if "left" in joints:
            self.sag[3] = min(np.radians(2), self.sag[3] + 0.0007)
        self.ticks.append((monotonic(), joints))


class DispatchLoopTests(unittest.TestCase):
    def setUp(self):
        self.device, self.checks, self.verdict = Arms(), [], lambda paired: None
        self.limits = np.full(6, -np.pi), np.full(6, np.pi)

        def coordinate(row, world, paired, cancelled):
            sleep(CHECK_S)
            self.checks.append((len(self.device.ticks), paired))
            self.verdict(paired)

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        graph = SimpleNamespace(directory=self.folder, planner=SimpleNamespace(coordinate=coordinate))
        self.goals = {}
        robot = SimpleNamespace(goals=self.goals, device=self.device, cancel=Event(), graph=graph, log=lambda *_: None,
                                plan=SimpleNamespace(kin=SimpleNamespace(limits=lambda arm: self.limits)))
        world = World(None, (), None, {})
        scene = SimpleNamespace(cv=Condition(), held={}, grip_shapes={}, frame=SimpleNamespace(world=world), closing=lambda: False)
        self.coordinator = TrajectoryCoordinator(robot, scene, Event())
        self.addCleanup(self.coordinator.close)

    def test_a_path_ending_at_a_joint_limit_is_not_predicted_beyond_it(self):
        self.limits = np.zeros(6), np.full(6, np.pi)  # J4 sags below zero at the end
        self.run_path("left", self.path(1.5)[::-1])
        self.assertTrue(self.checks)
        self.assertGreaterEqual(min(paired[1:, :6].min() for _, paired in self.checks), 0)
        self.assertLess(self.device.state()[3], 0)

    @staticmethod
    def path(seconds, reach=1.0):
        u = np.linspace(0, 1, round(seconds * HZ))
        return np.outer(u * u * (3 - 2 * u), np.full(6, reach))

    def run_path(self, arm, rows):
        return self.coordinator.execute({arm: rows}, {}, monitor=lambda *_: False)

    def gaps(self, arm):
        return np.diff([at for at, joints in self.device.ticks if arm in joints])

    def test_a_steady_sag_neither_repeats_the_check_nor_holds_up_a_tick(self):
        rows = self.path(3.0)
        self.run_path("left", rows)
        self.assertLess(len(self.checks), 15)
        self.assertLess(self.gaps("left").max(), 2 / HZ)
        self.assertAlmostEqual(self.gaps("left").mean(), 1 / HZ, delta=0.002)
        self.coordinator.close()  # the last check has ended as well
        # What is left is checked with the sag. Up to the tolerance of a joint may be counted as an arm that is late.
        self.assertLess(self.checks[-1][1][-1, 3], 1 - np.radians(2) + 2 * JOINT_TOLERANCE)
        with np.load(self.folder / "dispatch-01.npz") as log:
            np.testing.assert_allclose(log["sent"][:, :6], rows)
            self.assertLess(np.diff(log["at"]).max(), 2 / HZ)

    def test_a_way_back_is_checked_with_what_the_arm_was_off_by_on_the_way_there(self):
        rows, off = np.zeros((3 * NEAR_TICKS, 6)), np.full((3 * NEAR_TICKS, 6), 0.02)
        for path, end in ((rows, -0.1), (Retraced.of(rows, off), 0.02)):
            stream, paired = Stream({"left": path}, {}, None), np.zeros((len(rows), 14))
            row = np.zeros(14)
            row[5] = -0.1  # the wrist hangs behind at the turn
            stream.refresh(row)
            stream.project(paired, measured=False)
            self.assertAlmostEqual(paired[0, 5], -0.1)  # where it is now counts at first
            self.assertAlmostEqual(paired[NEAR_TICKS, 5], end)
            self.assertAlmostEqual(paired[-1, 5], end)

    def test_round_trip_uses_outward_feedback_without_a_gap_at_the_peak(self):
        def back(values):
            ticks = np.arange(len(values))
            at = np.arange(ticks[-1] - 1.5, -1, -1.5)
            return np.column_stack([np.interp(at, ticks, q) for q in values.T])

        rows = self.path(0.62, reach=0.05)
        previous = self.path(0.20, reach=0.005) - 0.005
        offsets = previous * 0.1
        path = Retraced.round_trip(rows, rows, previous, offsets)
        np.testing.assert_array_equal(path.measured[:len(rows)], rows)
        self.run_path("left", path)
        sent = np.array([q["left"] for _, q in self.device.ticks])
        np.testing.assert_allclose(sent, np.vstack((rows, back(rows), back(previous))))
        self.assertLess(self.gaps("left")[path.turn], 2 / HZ)
        measured = np.asarray(self.coordinator.went["left"])
        expected = np.vstack((back(measured[:len(rows)]), back(offsets)))
        np.testing.assert_allclose(path.off[path.turn + 1:], expected)
        np.testing.assert_allclose(path.measured[path.turn + 1], back(rows + measured[:len(rows)])[0])
        self.assertGreater(len(self.checks), 1)

    def test_display_follows_the_measured_return_and_clears_an_interrupted_stream(self):
        display = self.coordinator.robot.perception = StationDisplay(None)
        rows = self.path(0.25)
        back = Retraced.of(rows, np.full_like(rows, 0.01))
        observed = []

        def check(paired):
            observed.append(display.routes()["left"])
            raise ArmConflict("left / right", None)

        self.verdict = check
        with self.assertRaises(ArmConflict):
            self.run_path("left", back)
        self.assertFalse(display.routes())
        self.assertEqual(observed[0][1], 0)
        np.testing.assert_allclose(observed[0][0], rows + back.off)

    def test_display_reads_the_full_corrected_path_without_consuming_samples(self):
        display = StationDisplay(None)
        rows = self.path(1.0)
        live = LivePath(rows, "O1", None)
        stream = Stream({"left": live}, {}, None, tick=10)
        with display.executing(stream):
            live.mark_sent(9)
            self.assertTrue(live.splice(15, rows[15:] + 0.1))
            display.reviewed("left", {"left": live.snapshot()[9:]})
            shown, progress = display.routes()["left"]
            self.assertIs(shown, live.snapshot())
            self.assertEqual((progress, live.sent), (9, 9))

    def test_what_each_path_was_off_by_is_kept(self):
        rows = self.path(0.5)
        self.run_path("left", rows)
        off = np.array(self.coordinator.went["left"])
        self.coordinator.close()
        with np.load(self.folder / "dispatch-01.npz") as log:
            np.testing.assert_allclose(off, log["row"][:, :6] - rows)

    def test_an_arm_that_stops_following_is_checked_again(self):
        self.run_path("left", self.path(1.0))
        before = len(self.checks)
        self.device.sag[1] = 0.3
        self.run_path("left", self.path(1.0) + self.device.queue[-1][:6])
        self.assertGreater(len(self.checks), before)

    def test_a_conflict_found_on_the_way_stops_the_stream(self):
        def verdict(paired):
            if self.device.ticks:
                raise ArmConflict("left / right", None)

        self.verdict = verdict
        with self.assertRaises(ArmConflict):
            self.run_path("left", self.path(3.0))
        self.assertLess(len(self.device.ticks), 40)

    def test_the_other_arm_joins_without_a_pause_at_the_tick_it_was_checked_for(self):
        first = Thread(target=self.run_path, args=("left", self.path(3.0)))
        first.start()
        sleep(1.0)
        rows = self.path(1.0, 0.5)
        self.run_path("right", rows)
        first.join()
        self.assertLess(self.gaps("left").max(), 2 / HZ)
        start = next(i for i, (_, joints) in enumerate(self.device.ticks) if "right" in joints)
        both = [(at, p) for at, p in self.checks if at <= start and p[-1, 7] > 0.4]
        self.assertTrue(both)
        # The right arm waits in the check for exactly as long as it does in reality.
        waits = np.flatnonzero(both[-1][1][:, 7] > 0)[0]
        self.assertEqual(waits, ENTRY_TICKS + 1)

    def test_a_check_counts_only_for_the_arm_it_was_made_for(self):
        """The running arm ends while a newcomer waits for its tick. The one behind it needs a check of its own."""
        first = Thread(target=self.run_path, args=("left", self.path(0.6)))
        first.start()
        sleep(0.4)
        begin = self.path(0.6)[-1]
        with ThreadPoolExecutor(2) as pool:
            second = pool.submit(self.run_path, "right", self.path(2.0))
            sleep(0.03)
            third = pool.submit(self.run_path, "left", begin - self.path(0.5, 0.5))
            second.result(8)
            third.result(8)
        first.join()
        np.testing.assert_allclose(self.device.queue[-1][:6], begin - 0.5)
        self.assertTrue(any(p[-1, 7] > 0.9 and p[-1, 0] < 0.6 for _, p in self.checks))  # both together

    def test_an_arm_that_keeps_deviating_does_not_hold_up_the_other(self):
        sending = self.device.send_tick

        def send_tick(joints, grips):
            sending(joints, grips)
            self.device.sag[1] = 0.15 * np.sin(len(self.device.ticks) / 6)  # news on almost every tick

        self.device.send_tick = send_tick
        first = Thread(target=self.run_path, args=("left", self.path(3.0)))
        first.start()
        sleep(0.5)
        self.run_path("right", self.path(1.0, 0.5))
        first.join()
        self.assertGreater(sum({"left", "right"} <= set(joints) for _, joints in self.device.ticks), 40)

    def test_the_arm_goes_on_while_the_hand_looks_once_more(self):
        sent = []
        sending = self.device.send_tick
        self.device.send_tick = lambda joints, grips: (sent.append((set(joints), dict(grips))), sending(joints, grips))
        self.device.task = SimpleNamespace(constraints=SimpleNamespace(gripper_target=lambda arm, previous, goal, elapsed_s: goal))
        push = [0.0]
        self.device.gripper_frames = lambda arm: [SimpleNamespace(received=monotonic(), effort=-push[0])]
        hand = Closing()
        Timer(0.3, lambda: push.__setitem__(0, 0.9)).start()
        self.coordinator.execute({}, {"left": hand}, monitor=lambda *_: False)
        self.assertTrue(hand.felt and hand.resting)  # it came back at once
        held, push[0] = float(hand), 0.1  # the body gives way
        self.run_path("left", self.path(1.5))
        self.assertFalse(hand.again)
        self.assertLess(float(hand), held)
        self.assertTrue(any("left" in arms and "left" in grips for arms, grips in sent))
        self.assertEqual(self.goals["left"], float(hand))

    def test_a_newcomer_in_conflict_waits_for_the_running_arm(self):
        def verdict(paired):
            if np.ptp(paired[:, 0]) > 0.01 and np.ptp(paired[:, 7]) > 0.01:
                raise ArmConflict("left / right", None)

        self.verdict = verdict
        first = Thread(target=self.run_path, args=("left", self.path(2.0)))
        first.start()
        sleep(0.5)
        self.run_path("right", self.path(0.5))
        first.join()
        order = [set(joints) for _, joints in self.device.ticks if joints]
        self.assertNotIn({"left", "right"}, order)
        self.assertEqual((order[0], order[-1]), ({"left"}, {"right"}))


class StartTests(unittest.TestCase):
    def test_a_new_path_begins_at_the_angles_that_hold_the_arm(self):
        motion = object.__new__(Motion)
        sent = np.array([0.1, 0.9, -0.7, 0.3, 0.0, 0.0])
        motion.coordinator = SimpleNamespace(sent={"left": sent})
        row = np.zeros(14)
        row[:6] = sent - [0, 0, 0, np.radians(2.3), 0, 0]
        np.testing.assert_array_equal(motion._start(row)[:6], sent)
        self.assertNotEqual(row[3], sent[3])  # the measured state stays as it is
        row[1] += 0.2  # moved by something else since
        np.testing.assert_array_equal(motion._start(row), row)


if __name__ == "__main__":
    unittest.main()
