"""Stream observations on the metric sampling plane used by Level."""

import unittest

import numpy as np

from x1_rua.station.stream import Stream


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.before = np.full((160, 144, 3), 110, np.float32)
        self.free = np.ones(self.before.shape[:2], bool)
        self.stream = Stream(self.before, 36, 36, 11)
        self.previous, self.seen = self.before, np.zeros_like(self.free)
        self.assertEqual(self.observe(self.before, None), "unknown")

    def observe(self, image, motion, free=None):
        self.info = {}
        visible = self.free if free is None else free
        state = self.stream.observe(image, visible, self.previous, self.seen & visible, motion, self.info)
        self.previous, self.seen = image, visible
        return state

    def jet(self, shift, shade):
        image = self.before.copy()
        for y in range(10, 80):
            x = 72 + shift + (y - 36) // 3
            if y % 9:
                image[y, x:x + 3] = shade
        return image

    def test_broken_sloping_refraction_crosses_twice_and_disturbs_the_contents(self):
        self.assertEqual(self.observe(self.jet(-4, 80), 0.12), "unknown")
        self.assertEqual(self.observe(self.jet(-2, 127), 0.09), "flowing")
        self.assertEqual(self.info["stream_span"], 0)
        self.assertGreater(self.info["stream_motion"], 0.7)
        self.assertEqual(self.observe(self.jet(0, 75), 0.12), "flowing")

    def test_a_moving_shadow_without_motion_in_the_cup_is_inconclusive(self):
        self.assertEqual(self.observe(self.jet(-2, 70), 0.01), "unknown")
        self.assertEqual(self.observe(self.jet(1, 80), 0.01), "unknown")

    def test_wall_motion_and_local_glints_do_not_cross_the_opening(self):
        for shade in (50, 95, 55):
            image = self.before.copy()
            image[:, 47:53] = shade
            image[40:52, 65:74] = shade
            self.assertEqual(self.observe(image, 0.15), "unknown")

    def test_clear_requires_a_still_view_of_the_rim_and_cup(self):
        self.assertEqual(self.observe(self.before - 20, 0.01), "clear")
        self.assertEqual(self.observe(self.before - 20, 0.2), "unknown")
        self.assertEqual(self.observe(self.before, None), "unknown")
        hidden = self.free.copy()
        hidden[:, 60:84] = False
        self.assertEqual(self.observe(self.before, 0, hidden), "unknown")
        self.assertEqual(self.observe(self.before, 0), "unknown")
        self.assertEqual(self.observe(self.before, 0), "clear")

    def test_an_uninterrupted_highlight_is_sufficient_in_one_exposure(self):
        image = self.before.copy()
        image[:, 70:74] = 200
        self.assertEqual(self.observe(image, None), "flowing")
        self.assertEqual(self.info["stream_span"], 1)
