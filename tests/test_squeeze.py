"""Closing a hand by the resistance of the gripper. Recorded resistances, no ROS, devices or simulator."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from x1_rua.config import HZ
from x1_rua.l0 import aperture
from x1_rua.station.squeeze import MORE_M, NARROWEST, SPEED, Closing, Release

GAPS, AIR_RIGHT, CUP, AIR_LEFT, SHAKER = np.loadtxt(Path(__file__).parent / "data/grip_effort.csv", delimiter=",").T
DELAY = 5  # ticks the measured gap and its report stay behind the command


def limited(previous, goal):
    return max(goal, previous - 1.875 / HZ)


class ClosingTests(unittest.TestCase):
    def close(self, resistance, measured=True, fades=lambda push, gap: push):
        """Run the ticks against a body with this resistance over the gap."""
        closing = Closing()
        steps = closing.plan(limited, 1.0, 0)
        frames = []
        tick = 0
        while tick < len(steps):
            real = aperture.width(steps[max(0, tick - DELAY)], command=True) * 1000
            push = fades(float(np.interp(real, GAPS[::-1], resistance[::-1])), aperture.width(steps[max(0, tick - 3 * DELAY)], command=True) * 1000 - real)
            frames.append(SimpleNamespace(received=tick / HZ, effort=-push if measured else None))
            closing.feel(frames[-3:], steps[max(0, tick - DELAY)], tick)
            tick += 1
        return closing, aperture.width(float(closing), command=True) * 1000

    def test_the_setpoints_go_down_evenly_to_the_narrowest_gap(self):
        closing = Closing()
        steps = closing.plan(limited, 1.0, 3)
        self.assertEqual(steps[:3], [None] * 3)
        gaps = np.array([aperture.width(s, command=True) for s in steps[3:]])
        self.assertAlmostEqual(gaps[-1], NARROWEST)
        np.testing.assert_allclose(np.diff(gaps)[:-1], -SPEED / HZ)  # one speed all the way

    def test_stop_threshold_and_hold_gap_are_independent_for_each_hand(self):
        standard, firm = Closing(), Closing(threshold=0.8, hold_mm=4)
        ratio = aperture.POINTS[1][1]  # 80 mm measured
        for hand in (standard, firm):
            hand.plan(limited, 0.45, 0)
            hand.feel([SimpleNamespace(received=0, effort=-0.7)], ratio, 1)
        self.assertTrue(standard.felt)
        self.assertFalse(firm.felt)
        firm.feel([SimpleNamespace(received=0.1, effort=-0.9)], ratio, 2)
        self.assertTrue(firm.felt)
        self.assertAlmostEqual(aperture.width(float(standard), command=True), 0.077)
        self.assertAlmostEqual(aperture.width(float(firm), command=True), 0.076)

    def test_a_hand_lets_go_at_the_same_speed(self):
        steps = Release(1.0).plan(limited, 0.44, 0)
        gaps = np.array([aperture.width(s, command=True) for s in steps])
        np.testing.assert_allclose(np.diff(gaps)[:-11], SPEED / HZ)
        self.assertLessEqual(np.diff(gaps).max(), SPEED / HZ + 1e-9)
        self.assertEqual(steps[-10:], [1.0] * 10)

    def test_a_hard_and_a_soft_body_both_end_it(self):
        # The curves were taken standing still. On the move a cup gave about 0.15 more.
        for resistance, low, high in ((SHAKER, 70, 76.5), (CUP + 0.15, 58, 70)):
            closing, gap = self.close(resistance)
            self.assertTrue(closing.felt)
            self.assertGreater(gap, low)
            self.assertLess(gap, high)
            self.assertTrue(closing.again)  # firm at once

    def test_a_body_that_gives_way_is_closed_on_once(self):
        _, before = self.close(CUP + 0.15)
        soft, after = self.close(CUP + 0.15, fades=lambda push, moved: push if moved > 0.5 else 0.1)
        self.assertFalse(soft.again)
        self.assertLess(after, before - 2)
        self.assertGreater(after, before - 1000 * MORE_M - 3.5)

    def test_the_air_does_not(self):
        for resistance in (AIR_LEFT, AIR_RIGHT):
            closing, gap = self.close(resistance)
            self.assertFalse(closing.felt)
            self.assertAlmostEqual(gap, NARROWEST * 1000)

    def test_close_does_not_reopen_a_hand_below_the_calibrated_range(self):
        self.assertAlmostEqual(Closing().plan(limited, .15, 0)[-1], .15)


if __name__ == "__main__":
    unittest.main()
