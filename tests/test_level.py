"""Reading the liquid level on drawn pictures of a cup, seen by a camera that looks down at it."""

import json
import unittest

import cv2
import numpy as np

from x1_rua.l0.camera import Frame
from x1_rua.station.level import Level

K = np.array([[718.0, 0, 640], [0, 718.0, 360], [0, 0, 1]])
DOWN = np.radians(34)  # as the head camera is mounted: x right, y down, z ahead in the picture
POSE = np.eye(4)
POSE[:3, :3] = np.array([[0, -np.sin(DOWN), np.cos(DOWN)], [-1, 0, 0], [0, -np.cos(DOWN), -np.sin(DOWN)]])
POSE[:3, 3] = 0.2, 0, 0.506
CENTER, SIZE = np.array([0.8, 0.0, 0.175]), (0.076, 0.076, 0.12)


def picture(level=0.0, axis=(0, 0, 1), jet=False, bright=1.0, clear=False, center=CENTER, pose=POSE):
    """A cup of ice on a table, filled up to a share of its height."""
    random = np.random.default_rng(1)
    grain = cv2.resize(random.normal(0, 25, (180, 320, 1)), (1280, 720))[..., None]
    page = (110 + grain * np.ones(3)).astype(np.float32)
    turn = np.linspace(0, 2 * np.pi, 60)
    circle = SIZE[0] / 2 * np.c_[np.cos(turn), np.sin(turn), np.zeros(60)]
    rings = [center + circle + np.multiply(axis, (share - 0.5) * SIZE[2]) for share in (0, level)]
    seen = (np.array(rings) - pose[:3, 3]) @ pose[:3, :3] @ K.T
    seen = (seen[..., :2] / seen[..., 2:]).astype(np.float32)
    if clear:
        cv2.polylines(page, [np.rint(seen[1]).astype(np.int32)], True, (230, 230, 230), 1)
    elif level:
        inside = np.zeros((720, 1280), np.uint8)
        cv2.fillConvexPoly(inside, np.rint(cv2.convexHull(seen.reshape(-1, 2))).astype(np.int32), 1)
        page[inside > 0] = 0.7 * page[inside > 0] + 0.3 * np.array([200, 120, 20])
    if jet:
        x, y = seen[1].mean(0)
        cv2.line(page, (int(x), int(y)), (int(x), int(y) - 200), (220, 220, 220), 7)
    noise = np.random.default_rng(int(level * 100) + 7).normal(0, 3, page.shape)
    return np.clip(page * bright + noise, 0, 255).astype(np.uint8)


def frame(rgb, depth=None):
    return Frame(rgb, 0.0, K, POSE, depth)


class LevelTests(unittest.TestCase):
    def setUp(self):
        self.level = Level(frame(picture()), CENTER, SIZE, (0, 0, 1))

    def test_the_surface_is_read_at_its_true_height_although_the_camera_looks_down(self):
        for share in (0.0, 0.2, 0.5, 0.8):
            with self.subTest(share):
                self.assertAlmostEqual(self.level.fraction(frame(picture(share))), share, delta=0.08)

    def test_existing_liquid_is_measured_from_the_foot_even_on_the_first_image(self):
        for clear in (True, False):
            with self.subTest(clear=clear):
                before = frame(picture(0.43, clear=clear))
                level = Level(before, CENTER, SIZE)
                self.assertAlmostEqual(level.fraction(before), 0.43, delta=0.025)
                now = frame(picture(0.69, clear=clear, jet=True))
                self.assertAlmostEqual(level.fraction(now), 0.69, delta=0.025)
                self.assertAlmostEqual(Level(now, CENTER, SIZE).fraction(now), 0.69, delta=0.025)

    def test_clear_meniscus_from_the_current_view_at_different_ranges(self):
        for center, pitch in (([0.74, 0.04, 0.18], 29), ([0.68, -0.08, 0.18], 39)):
            s, c = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
            pose = POSE.copy()
            pose[:3, :3] = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
            wall = (center - pose[:3, 3]) @ pose[:3, 2] - SIZE[0] / 2 * c
            base = picture(center=center, pose=pose)
            for height in (0.4, 0.7):
                rgb = picture(height, clear=True, center=center, pose=pose)
                for error in (-0.01, 0., 0.01):
                    with self.subTest(pitch=pitch, height=height, error=error):
                        visible = np.full(rgb.shape[:2], 0.9 + error, np.float32)
                        hidden = np.full(rgb.shape[:2], wall - 0.1 + error, np.float32)
                        level = Level(Frame(base, 0., K, pose, visible), center, SIZE)
                        self.assertAlmostEqual(level.fraction(Frame(rgb, 1., K, pose, visible)), height, delta=0.02)
                        self.assertIsNone(level.fraction(Frame(rgb, 2., K, pose, hidden)))

    def test_unchanged_glints_do_not_prove_an_empty_cup(self):
        rgb = picture()
        rng = np.random.default_rng(3)
        for point in rng.integers([612, 348], [668, 423], (65, 2)):
            cv2.circle(rgb, tuple(point), 5, (240, 240, 240), -1)
        before = frame(rgb)
        level = Level(before, CENTER, SIZE)
        self.assertIsNone(level.fraction(before))
        self.assertEqual(level.diagnostics["reason"], "empty_unconfirmed")
        self.assertFalse(level.flowing)

        # A jet can be visible while the ice still hides the surface.
        x, y = np.rint(before.project(CENTER + [0, 0, SIZE[2] / 2])).astype(int)
        jet = cv2.line(rgb.copy(), (x - 9, y - 30), (x, y + 10), (220,) * 3, 4)
        self.assertIsNone(level.fraction(frame(jet)))
        self.assertTrue(level.flowing)
        report = level.diagnostics
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual((report["method"], report["flowing"], report["stream_span"]), ("unknown", True, 1.0))
        level.fraction(before)
        self.assertFalse(level.flowing)
        self.assertTrue(report["flowing"])

    def test_only_an_unobstructed_new_streak_crossing_the_opening_counts(self):
        rgb = picture()
        x, y = np.rint(frame(rgb).project(CENTER + [0, 0, SIZE[2] / 2])).astype(int)
        for name, dx, top, bottom, width, shade in (
            ("ice", 0, -5, 58, 6, 235),
            ("above", 0, -65, -12, 5, 235),
            ("beside", 50, -60, 40, 4, 235),
            ("arm", 0, -60, 40, 35, 235),
            ("shadow", 0, -60, 40, 6, 35),
        ):
            with self.subTest(name=name):
                image = cv2.line(rgb.copy(), (x + dx, y + top), (x + dx, y + bottom), (shade,) * 3, width)
                self.level.fraction(frame(image))
                self.assertFalse(self.level.flowing)
        jet = frame(picture(jet=True))
        fixed = Level(jet, CENTER, SIZE)
        fixed.fraction(frame(jet.rgb))
        self.assertFalse(fixed.flowing)

    def test_flow_is_separate_from_level_and_requires_a_clear_view_of_the_opening(self):
        for center, pitch in (([0.74, 0.04, 0.18], 29), ([0.68, -0.08, 0.18], 39)):
            s, c = np.sin(np.radians(pitch)), np.cos(np.radians(pitch))
            pose = POSE.copy()
            pose[:3, :3] = [[0, -s, c], [-1, 0, 0], [0, -c, -s]]
            rgb = picture(center=center, pose=pose)
            jet = picture(0.54, jet=True, center=center, pose=pose)
            gauge = Level(Frame(rgb, 0., K, pose), center, SIZE)
            for error in (-0.01, 0., 0.01):
                with self.subTest(pitch=pitch, error=error):
                    depth = np.full(rgb.shape[:2], 0.9 + error, np.float32)
                    self.assertAlmostEqual(gauge.fraction(Frame(jet, 1., K, pose, depth)), 0.54, delta=0.03)
                    self.assertEqual(gauge.diagnostics["method"], "color")
                    self.assertTrue(gauge.flowing)
                    blocked = np.full(rgb.shape[:2], 0.35 + error, np.float32)
                    self.assertIsNone(gauge.fraction(Frame(jet, 2., K, pose, blocked)))
                    self.assertFalse(gauge.flowing)
                    self.assertEqual(gauge.diagnostics["reason"], "too_few_visible_bands")
                    self.assertEqual(gauge.diagnostics["visible_fraction"], 0.0)

    def test_depth_occlusion_of_an_existing_surface_does_not_mean_empty(self):
        before = frame(picture(0.44, clear=True))
        depth = np.full((720, 1280), 0.9, np.float32)
        depth[310:402, 570:702] = 0.45
        self.assertIsNone(Level(before, CENTER, SIZE).fraction(frame(before.rgb, depth)))

    def test_a_lip_alone_and_a_blank_picture_do_not_fix_a_level(self):
        for rgb in (picture(0.92, clear=True), np.full((720, 1280, 3), 128, np.uint8)):
            before = frame(rgb)
            self.assertIsNone(Level(before, CENTER, SIZE).fraction(before))

    def test_a_higher_outer_lip_does_not_make_the_inner_lip_a_meniscus(self):
        self.level.lip = 1.03
        self.assertIsNone(self.level.fraction(frame(picture(0.98, clear=True))))

    def test_disappearance_of_the_meniscus_does_not_reset_the_level(self):
        for clear in (True, False):
            before = frame(picture(0.47, clear=clear))
            level = Level(before, CENTER, SIZE)
            self.assertEqual(level.diagnostics["method"], "meniscus" if clear else "color")
            self.assertIsNone(level.fraction(frame(picture())))
            self.assertEqual(level.diagnostics["reason"], "outline_lost")

    def test_a_shifted_clear_surface_rises_with_the_jet(self):
        for height in (0.32, 0.52, 0.68):
            rgb = np.roll(picture(height, clear=True, jet=True), (2, 3), (0, 1))
            self.assertAlmostEqual(self.level.fraction(frame(rgb)), height, delta=0.04)

    def test_a_jet_and_brighter_light_do_not_count(self):
        self.assertEqual(self.level.fraction(frame(picture(0.0, jet=True))), 0)
        self.assertAlmostEqual(self.level.fraction(frame(picture(0.5, jet=True))), 0.5, delta=0.08)
        self.assertAlmostEqual(self.level.fraction(frame(picture(0.5, bright=1.08))), 0.5, delta=0.08)

    def test_a_vessel_a_little_off_its_measured_place(self):
        rgb = np.roll(picture(0.5), (2, -2), (0, 1))
        self.assertAlmostEqual(self.level.fraction(frame(rgb)), 0.5, delta=0.1)

    def test_a_leaning_vessel(self):
        lean = np.array([0, np.sin(0.3), np.cos(0.3)])
        level = Level(frame(picture(axis=lean)), CENTER, SIZE, lean)
        self.assertAlmostEqual(level.fraction(frame(picture(0.6, axis=lean)), CENTER, lean), 0.6, delta=0.08)

    def test_something_before_the_vessel_is_not_a_level(self):
        for top, bottom in ((150, 330), (150, 500)):
            rgb = picture()
            rgb[top:bottom, 540:740] = (210, 210, 215)
            with self.subTest(bottom):
                self.assertIsNone(self.level.fraction(frame(rgb)))

    def test_fingers_hide_the_middle(self):
        """Known by depth. A surface behind them cannot be told, one above them can."""
        far, near = np.full((720, 1280), 0.9, np.float32), np.full((720, 1280), 0.9, np.float32)
        near[272:310, 560:720] = 0.55

        def held(share):
            rgb = picture(share)
            rgb[272:310, 560:720] = 120
            return frame(rgb, near)

        level = Level(held(0), CENTER, SIZE)
        self.assertIsNone(level.fraction(held(0.35)))
        self.assertAlmostEqual(level.fraction(held(0.8)), 0.8, delta=0.08)
        level_of_open_cup = Level(frame(picture(), far), CENTER, SIZE).fraction(frame(picture(0.5), far))
        self.assertAlmostEqual(level_of_open_cup, 0.5, delta=0.08)
        self.assertIsNone(level.fraction(frame(picture(0.5), np.zeros((720, 1280), np.float32))))

    def test_one_picture_is_read_once(self):
        now = frame(picture(0.5))
        self.assertEqual(self.level.fraction(now), self.level.fraction(now))
        self.level.answer = "kept"
        self.assertEqual(self.level.fraction(now), "kept")

    def test_motion_needs_shared_visible_samples_and_discounts_exposure(self):
        self.assertIsNone(self.level.diagnostics["inside_motion"])
        self.assertEqual(self.level.flow_state, "unknown")
        rgb = picture()
        brighter = cv2.add(rgb, (20, 20, 20, 0))
        self.level.fraction(Frame(brighter, 0.1, K, POSE))
        self.assertLess(self.level.diagnostics["inside_motion"], 0.01)
        self.assertEqual(self.level.flow_state, "clear")
        hidden = np.full(rgb.shape[:2], 0.35, np.float32)
        self.level.fraction(Frame(rgb, 0.2, K, POSE, hidden))
        self.assertIsNone(self.level.diagnostics["inside_motion"])
        self.assertEqual(self.level.flow_state, "unknown")
        self.level.fraction(Frame(rgb, 0.3, K, POSE))
        self.assertIsNone(self.level.diagnostics["inside_motion"])
        self.assertEqual(self.level.flow_state, "unknown")

    def test_a_change_up_to_the_rim_does_not_measure_a_full_cup(self):
        rgb = picture()
        rgb[200:490, 585:695] = 230
        self.assertIsNone(self.level.fraction(frame(rgb)))
        self.assertEqual(self.level.diagnostics["candidate"], 1.0)
        self.assertEqual(self.level.diagnostics["reason"], "no_clear_boundary")

    def test_weak_meniscus_needs_three_consistent_new_views(self):
        base = picture()
        views = [Frame(cv2.addWeighted(picture(h, clear=True), 0.13, base, 0.87, 0), t, K, POSE)
                 for h, t in ((0.42, 0.1), (0.45, 0.2), (0.48, 0.3))]
        first, middle, last = views
        for image in (first, middle, middle):
            self.assertIsNone(self.level.fraction(image))
        self.assertAlmostEqual(self.level.fraction(last), 0.48, delta=0.02)
        self.assertEqual(self.level.diagnostics["method"], "tracked_meniscus")
        self.assertAlmostEqual(self.level.diagnostics["arc_rise"], 0.06, delta=0.02)
        self.assertIsNone(self.level.fraction(Frame(base, 0.4, K, POSE)))

        # An edge already on the cup is neither a new liquid surface nor proof it is empty.
        fixed = Level(middle, CENTER, SIZE)
        for stamp in (0.3, 0.4, 0.5):
            self.assertIsNone(fixed.fraction(Frame(middle.rgb, stamp, K, POSE)))

    def test_occlusion_breaks_a_weak_arc_track(self):
        rgb = cv2.addWeighted(picture(0.45, clear=True), 0.13, picture(), 0.87, 0)
        hidden = np.full(rgb.shape[:2], 0.35, np.float32)
        for i, depth in enumerate((None, None, hidden, None, None), 1):
            self.assertIsNone(self.level.fraction(Frame(rgb, i / 10, K, POSE, depth)))
        self.assertAlmostEqual(self.level.fraction(Frame(rgb, 0.6, K, POSE)), 0.45, delta=0.02)


if __name__ == "__main__":
    unittest.main()
