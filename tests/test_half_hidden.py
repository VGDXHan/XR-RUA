"""Glass the arm hides a part of stays where it was seen best. Synthetic, no models or ROS."""

import unittest

import numpy as np

from x1_rua.l0.camera import Frame
from x1_rua.l1.glass import BestView

H, W = 240, 320


def area(rows, cols):
    out = np.zeros((H, W), bool)
    out[rows[0]:rows[1], cols[0]:cols[1]] = True
    return out


class HalfHiddenTests(unittest.TestCase):
    CUP = area((80, 140), (100, 150))
    ARM = area((60, 240), (130, 220))

    def setUp(self):
        self.memory, self.time = BestView(), 0.0

    def look(self, outlines, arm=None, *, cup=0.8, targets=None):
        """Points of one frame, split into measured and remembered. The camera looks along x."""
        self.time += 0.4
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        frame = Frame(np.zeros((H, W, 3), np.uint8), self.time, np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]), pose,
                      depth=np.full((H, W), cup, np.float32))
        none = np.zeros((H, W), bool)
        pixels, points = self.memory.split(frame, outlines, none if arm is None else arm, none if targets is None else targets, ~none)
        return frame.points(pixels), points

    def test_a_half_hidden_cup_keeps_its_place_instead_of_the_depth_of_the_arm(self):
        self.look(self.CUP)
        measured, remembered = self.look(self.CUP, self.ARM, cup=0.45)
        self.assertEqual(len(measured), 0)
        self.assertEqual(len(remembered), self.CUP.sum())
        np.testing.assert_allclose(remembered[:, 0], 0.8, atol=1e-6)
        measured, remembered = self.look(self.CUP, cup=0.7)  # in full view again
        self.assertEqual((len(measured), len(remembered)), (self.CUP.sum(), 0))
        self.assertEqual(len(self.memory.things), 1)

    def test_without_a_better_view_it_is_measured_as_it_is(self):
        measured, remembered = self.look(self.CUP, self.ARM, cup=0.45)
        self.assertEqual((len(measured), len(remembered)), ((self.CUP & ~self.ARM).sum(), 0))

    def test_a_cup_that_was_moved_is_measured_where_it_is(self):
        self.look(self.CUP)
        measured, remembered = self.look(np.roll(self.CUP, -30, 1), self.ARM)
        self.assertGreater(len(measured), 0)
        self.assertEqual(len(remembered), 0)

    def test_an_arm_creeping_over_a_cup_does_not_wear_the_memory_away(self):
        self.look(self.CUP)
        for edge in range(149, 120, -1):
            _, remembered = self.look(self.CUP, area((60, 240), (edge, 220)), cup=0.8 if edge > 144 else 0.45)
        np.testing.assert_allclose(remembered[:, 0], 0.8, atol=1e-6)
        self.assertGreater(len(remembered), 0.85 * self.CUP.sum())

    def test_a_target_is_never_left_behind(self):
        self.look(self.CUP)
        self.look(self.CUP, targets=self.CUP)
        _, remembered = self.look(np.roll(self.CUP, -10, 0), self.ARM)
        self.assertEqual(len(remembered), 0)

    def test_neighbours_and_a_still_scene_do_not_pile_up(self):
        both = self.CUP | area((80, 140), (60, 97))
        arm = area((130, 240), (60, 220))  # hides the foot of both all the time
        for _ in range(20):
            _, remembered = self.look(both, arm)
        self.assertEqual((len(self.memory.things), len(remembered)), (2, 0))

    def test_a_cup_taken_away_is_forgotten(self):
        self.look(self.CUP)
        for _ in range(8):
            self.look(np.zeros((H, W), bool))
        self.assertEqual(self.memory.things, [])


if __name__ == "__main__":
    unittest.main()
