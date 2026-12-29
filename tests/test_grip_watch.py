"""Noticing that a hand has lost what it holds. Synthetic resistances, no ROS, devices or simulator."""

import unittest
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

from x1_rua.station.slip import LOST_S, Slip, SlipWatch


class SlipTests(unittest.TestCase):
    def told(self, *stretches):
        """Seconds at which the watch speaks up. Each stretch is (seconds, resistance), sampled every 0.05 s."""
        slip, at, out = Slip(), 0.0, []
        for seconds, push in stretches:
            for _ in range(round(seconds / 0.05)):
                at += 0.05
                if slip(at, -push):
                    out.append(round(at, 2))
        return out

    def test_a_short_drop_is_nothing(self):
        self.assertEqual(self.told((1, 0.3), (0.3, 0.05), (1, 0.3), (0.3, -0.1), (1, 0.3)), [])

    def test_a_lost_hold_is_told_once_until_the_resistance_is_back(self):
        first, second = self.told((1, 0.3), (2, 0.05), (0.2, 0.4), (2, 0.1))
        self.assertAlmostEqual(first, 1.05 + LOST_S, delta=0.06)
        self.assertGreater(second, 3.2 + LOST_S)


class WatchTests(unittest.TestCase):
    def setUp(self):
        self.push, self.lost, self.reads = {"left": 0.4, "right": 0.4}, [], []
        self.measured = True
        self.told = Event()

        def frames(arm):
            self.reads.append(arm)
            effort = -self.push[arm] if self.measured else None
            return [SimpleNamespace(received=monotonic(), effort=effort)]

        def lost(arm, resistance):
            self.lost.append((arm, resistance))
            self.told.set()

        self.scene = SimpleNamespace(held={})
        self.watch = SlipWatch(SimpleNamespace(gripper_frames=frames), self.scene, lost)
        self.addCleanup(self.watch.close)

    def test_only_the_hand_that_holds_something_is_read(self):
        sleep(0.1)
        self.assertEqual(self.reads, [])
        self.scene.held = {"right": ("O1",)}
        self.push = {"left": 0.0, "right": 0.02}
        self.assertTrue(self.told.wait(2))
        sleep(LOST_S + 0.1)
        self.assertEqual(self.lost, [("right", 0.02)])
        self.assertEqual(set(self.reads), {"right"})

    def test_a_hand_that_opens_on_purpose_is_not_watched_and_starts_anew(self):
        self.scene.held = {"left": ("O1",)}
        self.watch.opening.add("left")
        self.push["left"] = 0.0
        sleep(LOST_S + 0.15)
        self.watch.opening.discard("left")
        sleep(LOST_S / 2)
        self.assertEqual(self.lost, [])
        self.assertTrue(self.told.wait(2))

    def test_without_a_measured_effort_there_is_no_watch(self):
        self.measured, self.push["left"] = False, 0.0
        self.scene.held = {"left": ("O1",)}
        sleep(LOST_S + 0.2)
        self.assertEqual(self.lost, [])

    def test_missing_feedback_does_not_end_the_watch(self):
        good = self.watch.device.gripper_frames
        self.watch.device.gripper_frames = lambda arm: (_ for _ in ()).throw(RuntimeError("过期"))
        self.scene.held = {"left": ("O1",)}
        self.push["left"] = 0.0
        sleep(0.1)
        self.watch.device.gripper_frames = good
        self.assertTrue(self.told.wait(2))


if __name__ == "__main__":
    unittest.main()
