"""Stationary ice and rim highlights viewed with a changing estimate of the cup centre."""

import unittest
from dataclasses import replace

import cv2
import numpy as np

from tests.test_level import POSE, SIZE, K, picture
from x1_rua.l0.camera import Frame
from x1_rua.station.level import Level


def views():
    for center, pitch in (([0.74, 0.04, 0.18], 29), ([0.68, -0.08, 0.18], 39)):
        s, c = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
        pose = POSE.copy()
        pose[:3, :3] = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
        yield np.array(center), pose


def iced_cup(center, pose):
    # The only complete ring in the image is the upper edge of the cup.
    rgb = picture(1., clear=True, center=center, pose=pose)
    head = Frame(rgb, 0., K, pose, np.full(rgb.shape[:2], 0.9, np.float32))
    u, v = np.rint(head.project(center)).astype(int)
    for dx, dy in np.random.default_rng(3).integers([-22, 10], [22, 65], size=(53, 2)):
        cv2.circle(rgb, (u + dx, v + dy), 4, (240,) * 3, -1)
    return head


class LevelAlignmentTests(unittest.TestCase):
    def test_a_few_mm_of_tracking_jitter_cannot_move_stationary_ice(self):
        for center, pose in views():
            base = iced_cup(center, pose)
            level = Level(base, center, SIZE)
            for n, offset in enumerate(((3, 0.5, -0.5), (-2, 0, 0.5), (0, 0, 0)), 1):
                with self.subTest(center=center, offset=offset):
                    image = replace(base, stamp=n / 10, depth=base.depth + 0.01 * (-1) ** n)
                    self.assertIsNone(level.fraction(image, center + np.array(offset) / 1000))
                    self.assertLess(level.diagnostics["inside_motion"], 0.05)
                    self.assertEqual(level.flow_state, "clear")

    def test_the_original_lip_does_not_become_a_new_surface_when_the_estimate_rises(self):
        for center, pose in views():
            with self.subTest(center=center):
                base = iced_cup(center, pose)
                level = Level(base, center, SIZE)
                self.assertIsNone(level.fraction(base))
                for n in (1, 2, 3):
                    self.assertIsNone(level.fraction(replace(base, stamp=n / 10), center + [0, 0, 0.004]))

    def test_a_new_jet_still_counts_unless_the_opening_is_hidden(self):
        for center, pose in views():
            base = iced_cup(center, pose)
            u, v = np.rint(base.project(center + [0, 0, SIZE[2] / 2])).astype(int)
            rgb = cv2.line(base.rgb.copy(), (u - 5, v - 32), (u + 2, v + 16), (245,) * 3, 4)
            for error in (-0.01, 0.01):
                with self.subTest(center=center, error=error):
                    level = Level(base, center, SIZE)
                    image = replace(base, rgb=rgb, stamp=0.1, depth=base.depth + error)
                    level.fraction(image, center + [0.003, 0, -0.0005])
                    self.assertEqual(level.flow_state, "flowing")
                    hidden = image.depth.copy()
                    hidden[v - 45:v + 24, u - 44:u + 44] = 0.35 + error
                    level.fraction(replace(image, stamp=0.2, depth=hidden), center)
                    self.assertEqual(level.flow_state, "unknown")

    def test_a_refracting_stream_with_moving_ice_survives_alignment(self):
        for center, pose in views():
            with self.subTest(center=center):
                base = iced_cup(center, pose)
                level = Level(base, center, SIZE)
                u, v = np.rint(base.project(center + [0, 0, SIZE[2] / 2])).astype(int)
                for n, (shade, offset) in enumerate(((50, 0.003), (112, -0.002)), 1):
                    rgb = base.rgb.copy()
                    ice = rgb[v + 54:v + 130, u - 25:u + 25]
                    ice[:] = np.roll(ice, 4 * n, axis=1)
                    cv2.line(rgb, (u - 8, v - 40), (u + 10, v + 42), (shade,) * 3, 5)
                    level.fraction(replace(base, stamp=n / 10, rgb=rgb), center + [offset, 0, 0])
                    self.assertLess(level.diagnostics["stream_span"], 1.)
                self.assertEqual(level.flow_state, "flowing")

    def test_a_clear_existing_meniscus_remains_measurable(self):
        for center, pose in views():
            with self.subTest(center=center):
                before = Frame(picture(0.7, clear=True, center=center, pose=pose), 0., K, pose)
                level = Level(before, center, SIZE)
                self.assertAlmostEqual(level.fraction(before), 0.7, delta=0.02)
                self.assertAlmostEqual(level.fraction(replace(before, stamp=0.1)), 0.7, delta=0.02)

    def test_a_single_old_glint_does_not_hide_a_new_pair_of_arcs(self):
        for center, pose in views():
            with self.subTest(center=center):
                rgb = picture(0.8, clear=True, center=center, pose=pose)
                filled = Frame(rgb, 0.1, K, pose)
                # Keep only the far arc in the initial view.
                v = round(filled.project(center + [0, 0, 0.3 * SIZE[2]])[1])
                base = picture(center=center, pose=pose)
                base[:v] = rgb[:v]
                level = Level(Frame(base, 0., K, pose), center, SIZE)
                self.assertIsNone(level.initial)
                self.assertAlmostEqual(level.fraction(filled), 0.8, delta=0.02)
                self.assertEqual(level.diagnostics["method"], "meniscus")

    def test_only_a_held_cup_moves_with_the_measured_grasp(self):
        for center, pose in views():
            base = iced_cup(center, pose)
            moved = center + [0, 0.008, 0]
            dx, dy = np.subtract(base.project(moved), base.project(center))
            rgb = cv2.warpAffine(base.rgb, np.float32([[1, 0, dx], [0, 1, dy]]), base.rgb.shape[1::-1])
            for held, state in ((True, "clear"), (False, "unknown")):
                with self.subTest(center=center, held=held):
                    level = Level(base, center, SIZE, held=held)
                    level.fraction(replace(base, stamp=0.1, rgb=rgb), moved)
                    self.assertEqual(level.flow_state, state)
