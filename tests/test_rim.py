"""Circular edges projected into full-resolution RGB images at different camera poses."""

import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from x1_rua.station.rim import held_edges, held_rim, rim_center


def picture(top, radius, pitch, shade, arc=360):
    k = np.array([[718.0, 0, 640], [0, 718.0, 360], [0, 0, 1]])
    down = np.radians(pitch)
    s, c = np.sin(down), np.cos(down)
    pose = np.eye(4)
    pose[:3, :3] = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
    pose[:3, 3] = [0.2, 0, 0.506]
    angle = np.linspace(0, np.radians(arc), 181)
    ring = top + radius * np.c_[np.cos(angle), np.sin(angle), np.zeros_like(angle)]
    uv = (ring - pose[:3, 3]) @ pose[:3, :3] @ k.T
    pixels = np.rint(uv[:, :2] / uv[:, 2:]).astype(np.int32)
    rgb = np.full((720, 1280, 3), 120, np.uint8)
    cv2.polylines(rgb, [pixels], arc == 360, (shade,) * 3, 3, cv2.LINE_AA)
    return SimpleNamespace(rgb=rgb, k=k, pose=pose)


def held_picture(top, radius, pitch):
    """Known rim and a cylindrical wall with depth measured along each optical ray."""
    frame = picture(top, radius, pitch, 230)
    frame.depth = np.zeros(frame.rgb.shape[:2], np.float32)
    y, x = np.where(frame.rgb[..., 0] > 140)
    y, x = np.mgrid[y.min():min(y.max() + 200, 720), x.min():x.max() + 1].reshape(2, -1)
    rays = np.c_[x, y, np.ones(len(x))] @ np.linalg.inv(frame.k).T @ frame.pose[:3, :3].T
    delta = top - frame.pose[:3, 3]
    a = np.sum(rays[:, :2] ** 2, axis=1)
    b = rays[:, :2] @ delta[:2]
    disc = b**2 - a * (delta[:2] @ delta[:2] - radius**2)
    depth = (b - np.sqrt(disc.clip(min=0))) / a
    below = delta[2] - rays[:, 2] * depth
    valid = (disc > 0) & (below >= 0) & (below <= .1)
    frame.depth[y[valid], x[valid]] = depth[valid]
    return frame


class RimTests(unittest.TestCase):
    def test_held_edge_band_accepts_small_offsets_without_counting_hidden_arcs(self):
        angle = np.linspace(0, 2*np.pi, 48, endpoint=False)
        uv = (np.c_[70*np.cos(angle), 42*np.sin(angle)] + 100)[None].astype(np.float32)
        clear = np.ones((200, 200), np.uint8)
        for offset in (-3, 3, 8):
            image = np.full_like(clear, 95)
            cv2.ellipse(image, (100, 100), (70+offset, 42+offset), 0, 0, 360, 170, -1, cv2.LINE_AA)
            gray = cv2.GaussianBlur(image, (5, 5), 1)
            ok, _, exact = held_edges(gray, uv, clear)
            self.assertLess(exact[0], .30)
            self.assertEqual(ok[0], abs(offset) <= 3)
            hidden = clear.copy()
            hidden[:, :120] = 0
            self.assertFalse(held_edges(gray, uv, hidden)[0][0])

    def test_held_rim_remeasures_range_lateral_position_and_height(self):
        for top, radius, pitch, error in (
            ([.78, -.02, .28], .05, 34, [-.038, .007, 0]),
            ([.63, .14, .26], .04, 27, [.026, -.005, .008]),
            ([.72, -.12, .22], .046, 39, [-.032, .011, -.01]),
        ):
            frame = held_picture(top, radius, pitch)
            visible = np.ones_like(frame.depth, bool)
            for bias in [-.005, 0., .005]:
                with self.subTest(top=top, bias=bias):
                    sample = SimpleNamespace(**vars(frame))
                    sample.depth = np.where(frame.depth > 0, frame.depth + bias, 0)
                    found = held_rim(sample, np.add(top, error), radius, radius, .1, visible)
                    np.testing.assert_allclose(found, top, atol=.012)

    def test_held_rim_requires_visible_edges_and_matching_wall_depth(self):
        top = np.array([.76, -.02, .28])
        frame = held_picture(top, .05, 34)
        visible = np.ones_like(frame.depth, bool)
        self.assertIsNone(held_rim(frame, top, .05, .05, .1, ~visible))
        self.assertIsNone(held_rim(frame, top + [0, .12, 0], .05, .05, .1, visible))
        frame.depth[:] = 0
        self.assertIsNone(held_rim(frame, top, .05, .05, .1, visible))

    def test_visible_arc_beside_the_hand(self):
        top = np.array([.78, -.02, .28])
        frame = held_picture(top, .05, 34)
        _, x = np.indices(frame.depth.shape)
        prior = top - [.038, -.007, 0]
        center = held_rim(frame, prior, .05, .05, .1, x < 690)
        np.testing.assert_allclose(center, top, atol=.012)
        self.assertIsNone(held_rim(frame, prior, .05, .05, .1, x < 640))

    def test_bright_and_dark_rims_at_different_ranges_and_heights(self):
        for top, radius, pitch, shade, dy, dz in (
            ((0.75, -0.04, 0.22), 0.048, 34, 230, 0.007, 0.015),
            ((0.77, 0.20, 0.25), 0.038, 27, 20, -0.008, -0.014),
            ((0.62, 0.16, 0.21), 0.040, 43, 230, -0.006, -0.008),
        ):
            with self.subTest(top=top):
                frame = picture(top, radius, pitch, shade)
                item = {"center": np.add(top, [0, dy, dz - 0.06]), "size": (0.08, 0.08, 0.12)}
                center = rim_center(frame, item)
                np.testing.assert_allclose(center, top, atol=0.005)
                away = item["center"][:2] - frame.pose[:2, 3]
                self.assertAlmostEqual((center[:2] - item["center"][:2]) @ away, 0)

    def test_partial_rim_and_flat_background_do_not_supply_a_center(self):
        top = (0.75, -0.04, 0.22)
        item = {"center": (0.75, -0.04, 0.17), "size": (0.08, 0.08, 0.12)}
        frame = picture(top, 0.048, 34, 230, arc=175)
        self.assertIsNone(rim_center(frame, item))
        frame.rgb[:] = 120
        self.assertIsNone(rim_center(frame, item))

    def test_a_neighbouring_opening_does_not_move_the_measured_vessel(self):
        frame = picture((0.75, -0.04, 0.22), 0.048, 34, 230)
        item = {"center": (0.75, 0.06, 0.16), "size": (0.08, 0.08, 0.12)}
        self.assertIsNone(rim_center(frame, item))
