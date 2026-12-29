"""Occlusion, handover and re-identification rules, on synthetic depth."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import fixed_box
from x1_rua.l1.object_fusion import CONFIRM, HOLD_S, ObjectFusion, wall_profile
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.tracking import Tracker

K = np.array([[480.0, 0, 320], [0, 480.0, 180], [0, 0, 1]])
POSE = np.eye(4)
POSE[:3, :3] = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])  # looking along +X
POSE[:3, 3] = [0, 0, 0.18]
R, H, Z = 0.034, 0.11, 0.18


def render(center, stamp, *, height=H):
    """Depth of an upright cylinder in front of a wall 0.4 m behind it."""
    v, u = np.mgrid[:360, :640]
    d = np.stack([np.ones(u.shape), -(u - 320) / 480, -(v - 180) / 480], -1)  # depth along X is 1
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = -(d[..., 0] * center[0] + d[..., 1] * center[1])
    disc = b * b - a * (center[0] ** 2 + center[1] ** 2 - R * R)
    t = (-b - np.sqrt(np.maximum(disc, 0))) / a
    mask = (disc > 0) & (abs(POSE[2, 3] + t * d[..., 2] - center[2]) < height / 2)
    depth = np.where(mask, t, 1.1).astype(np.float32)
    rgb = np.where(mask[..., None], 200, 60).astype(np.uint8).repeat(3, 2)
    return Frame(rgb, stamp, K, POSE, depth, received=stamp, depth_source="lingbot"), mask


class ObjectFusionTests(unittest.TestCase):
    def setUp(self):
        self.fusion = ObjectFusion()
        self.center = np.array([0.7, 0.0, Z])
        self.tracker = SimpleNamespace(mask=None, reason="")
        self.stamp = 0.0
        self.step(self.center)
        self.item = self.step(self.center)
        self.assertEqual(self.item["source"], "depth")

    def step(self, center, *, covered=None, held=None, boxes=(), height=H, seen=True, dt=0.1, screen=None,
             table_z=Z - H / 2):
        self.stamp += dt
        frame, mask = render(np.asarray(center, float), self.stamp, height=height)
        robot = np.zeros(mask.shape, bool)
        if covered is not None:
            front = mask if screen is None else render(screen, self.stamp)[1]
            columns = np.flatnonzero(front.any(0))
            robot[:, columns[0] : columns[0] + int(len(columns) * covered)] = True
            frame = replace(frame, depth=np.where(robot, 0.4, frame.depth).astype(np.float32))
        self.tracker.mask = mask & ~robot
        points = frame.points(mask & ~robot)
        item = {"label": "杯", "visible": False}
        if seen and len(points) > 30:
            lo, hi = np.percentile(points, [3, 97], axis=0)
            item = dict(label="杯", visible=True, shape="cylinder", center=(center[0], center[1], (lo[2] + hi[2]) / 2),
                        size=(2 * R, 2 * R, hi[2] - lo[2]), cloud=points)
        table = None if table_z is None else fixed_box("table", [0.7, 0, table_z - 0.04], [1, 1, 0.08])
        projection = (points, None, None, list(boxes), np.ones(len(points), bool), table, None, None, robot)
        return self.fusion(frame, {"O1": self.tracker}, held or {}, {"O1": item}, projection)[0].get("O1")

    def test_hand_in_front_keeps_the_object_for_a_limited_time(self):
        item = self.step(self.center, covered=1.0, seen=False)
        self.assertEqual(item["source"], "occluded")
        np.testing.assert_allclose(item["center"], self.item["center"], atol=0.002)
        self.step(self.center, covered=1.0, seen=False, dt=HOLD_S)
        self.assertFalse(self.step(self.center, covered=1.0, seen=False)["visible"])

    def test_thin_sliver_beside_the_hand_neither_refutes_nor_confirms(self):
        away = self.center + [0, 0.25, 0]
        for _ in range(4):
            item = self.step(away, covered=0.93, seen=False, screen=self.center)
            self.assertEqual(item["source"], "occluded")
        self.step(away, covered=0.93, seen=False, screen=self.center, dt=HOLD_S)
        self.assertFalse(self.step(away, covered=0.93, seen=False, screen=self.center)["visible"])

    def test_narrow_lid_joins_the_body_but_a_separate_object_does_not(self):
        known = self.fusion.known["O1"]
        top = Z + H / 2
        x, y = np.meshgrid(np.linspace(-0.012, 0.012, 5), np.linspace(-0.012, 0.012, 5))
        disc = lambda z: np.c_[0.7 + x.ravel(), y.ravel(), np.full(x.size, z)]  # noqa: E731
        def observe_extension(samples):
            low = known.item["center"][2] - known.item["size"][2] / 2
            high = max(samples[:, 2])
            measured = dict(known.item, cloud=np.vstack((known.cloud, samples)),
                            center=(*self.center[:2], (low + high) / 2),
                            size=(2 * R, 2 * R, high - low), payload_size=(2 * R, 2 * R, high - low))
            measured["geometry"] = geometry_from_item(measured)
            return known.integrate(measured, self.stamp)

        self.assertFalse(observe_extension(disc(top + 0.03)))
        self.assertAlmostEqual(known.item["size"][2], self.item["size"][2])
        lid = np.vstack([disc(top + dz) for dz in (0.0, 0.008, 0.016)])
        self.assertTrue(observe_extension(lid))
        item = known.item
        self.assertAlmostEqual(item["center"][2] + item["size"][2] / 2, top + 0.016, delta=0.002)
        self.assertAlmostEqual(item["center"][2] - item["size"][2] / 2, self.item["center"][2] - self.item["size"][2] / 2)
        self.assertEqual(item["payload_size"][2], item["size"][2])

    def test_partial_view_never_shrinks_the_object(self):
        for _ in range(CONFIRM + 2):
            item = self.step(self.center, covered=0.8)
        self.assertAlmostEqual(item["size"][2], self.item["size"][2])
        np.testing.assert_allclose(item["center"], self.item["center"], atol=0.004)

    def test_removed_object_is_lost_after_two_frames(self):
        away = self.center + [0, 0.25, 0]
        self.assertTrue(self.step(away, seen=False)["visible"])
        self.assertFalse(self.step(away, seen=False)["visible"])

    def test_same_body_is_found_at_a_new_place(self):
        away = self.center + [0, 0.08, 0]
        for _ in range(3):
            item = self.step(away)
        self.assertTrue(item["visible"])
        np.testing.assert_allclose(item["center"][:2], away[:2], atol=0.006)

    def test_different_body_needs_repeated_sightings(self):
        other = self.center + [0, 0.12, -0.03]
        self.step(other, height=0.05)
        self.assertFalse(self.step(other, height=0.05)["visible"])

    def test_released_object_stays_where_the_hand_left_it(self):
        place = np.array([0.66, 0.05, Z])
        body = fixed_box("O1", place, [2 * R, 2 * R, H])
        pads = [fixed_box(f"right.{s}.pad", place + [0, y, 0], [0.04, 0.008, 0.02])
                for s, y in (("left", 0.045), ("right", -0.045))]
        held = self.step(place, held={"right": ("O1", np.eye(4), np.array(self.item["size"]))}, boxes=[body, *pads])
        self.assertEqual(held["attached"], "right")
        self.assertEqual(held["model"].geometry, self.item["model"].geometry)
        item = self.step(place, covered=0.9, boxes=pads)
        self.assertEqual(item["source"], "released")
        np.testing.assert_allclose(item["center"][:2], place[:2], atol=1e-6)
        item = self.step(place)
        self.assertEqual(item["source"], "depth")
        np.testing.assert_allclose(item["center"][:2], place[:2], atol=0.004)

    def release_below_support(self, place, offset, arm="left"):
        low = place - [0, 0, offset]
        body = fixed_box("O1", low, self.item["size"])
        self.step(place, held={arm: ("O1", np.eye(4), self.item["size"])}, boxes=[body])
        pads = [fixed_box(f"{arm}.{side}.pad", low + [0, y, 0], [0.04, 0.008, 0.02])
                for side, y in (("left", .045), ("right", -.045))]
        released = self.step(place, boxes=pads)
        self.assertEqual(released["source"], "released")
        np.testing.assert_allclose(released["center"], low)

    def test_repeated_release_recovers_bottom_and_keeps_measured_geometry(self):
        known = self.fusion.known["O1"]
        relative = known.cloud - known.item["center"]
        for arm, offset, table_z in (("left", .0175, .125), ("right", .013, .155), ("left", .018, .105)):
            place = np.array([.69, .06, table_z + self.item["size"][2] / 2])
            self.release_below_support(place, offset, arm)
            item = self.step(place, table_z=table_z)
            self.assertEqual(item["source"], "depth")
            self.assertAlmostEqual(item["center"][2] - item["size"][2] / 2, table_z)
            for name in ("size", "payload_size", "wall_height", "wall_radius", "label"):
                self.assertEqual(item[name], self.item[name])
            np.testing.assert_allclose(known.cloud - known.item["center"], relative, atol=1e-10)
            self.assertEqual(item["velocity"], (0., 0., 0.))

    def test_release_waits_for_clear_observation_without_changing_size(self):
        self.release_below_support(self.center, .0175)
        known = self.fusion.known["O1"]
        for options in ({"covered": .8}, {"table_z": None}, {"seen": False}, {"seen": False}):
            observed = self.step(self.center, **options)
            self.assertNotEqual(observed.get("source"), "depth")
            self.assertAlmostEqual(known.item["center"][2], Z - .0175)
            self.assertEqual(known.item["size"], self.item["size"])
        item = self.step(self.center)
        self.assertAlmostEqual(item["center"][2] - item["size"][2] / 2, Z - H / 2)
        self.assertEqual(item["velocity"], (0., 0., 0.))
        self.assertEqual(self.step(self.center)["velocity"], (0., 0., 0.))

    def test_released_body_on_higher_support_is_not_lowered_to_the_table(self):
        for dz in (.016, .055):
            place = self.center + [0, 0, dz]
            self.release_below_support(place, .0175)
            item = self.step(place)
            self.assertEqual(item["source"], "depth")
            self.assertAlmostEqual(item["center"][2] - item["size"][2] / 2, place[2] - H / 2, delta=.004)
            self.assertEqual(item["size"], self.item["size"])

    def test_release_uses_known_height_when_the_lower_wall_is_missing(self):
        self.release_below_support(self.center, .0175)
        # Missing lower wall shortens the segmented surface but leaves the top in view.
        item = self.step(self.center + [0, 0, .011], height=H - .022)
        self.assertEqual(item["source"], "depth")
        self.assertAlmostEqual(item["center"][2] - item["size"][2] / 2, Z - H / 2, delta=.002)

    def test_confirmed_release_does_not_follow_later_depth_jitter(self):
        self.release_below_support(self.center, .0175)
        restored = self.step(self.center)
        for mm in (6, 8, 9, 6, -4, -8):
            dz = mm / 1000
            item = self.step(self.center + [0, 0, dz], table_z=Z - H / 2 + dz)
            self.assertEqual(item["size"], restored["size"])
            self.assertEqual(item["center"][2], restored["center"][2])
            self.assertEqual(item["velocity"][2], 0.)

    def test_velocity_needs_several_frames_and_ignores_jitter(self):
        self.assertEqual(self.item["velocity"], (0.0, 0.0, 0.0))
        for n in range(6):
            item = self.step(self.center + [0, 0.004 * (n + 1), 0])
        self.assertAlmostEqual(item["velocity"][1], 0.04, delta=0.012)


class WallProfileTests(unittest.TestCase):
    def test_profile_covers_taper_and_depth_returns_and_keeps_unseen_bands_full(self):
        z = np.array([-.02, -.02, .01, .01])
        across = (.035 + .2 * z) * [-1, 1, -1, 1]
        depth = np.array([.036, .031, .037, .037])
        profile = wall_profile(z, across, .10, .035, .2, .05, z, depth)
        # The lower band's 5 and 0 mm depth residuals add 2.5 mm to its widest fitted radius.
        np.testing.assert_allclose(profile, [.05, .0375, .04, .05])
        partial = wall_profile(z[:-1], across[:-1], .10, .035, .2, .05, z, depth)
        np.testing.assert_allclose(partial, [.05, .0375, .05, .05])


class ShapeTests(unittest.TestCase):
    """The shape comes from the visible surface, never from the name."""

    def surface(self, kind):
        rng = np.random.default_rng(0)
        noise = rng.normal(0, 0.0005, (4000, 3))
        angle = rng.uniform(np.pi / 2, 3 * np.pi / 2, 4000)  # the side facing a camera at the origin
        if kind == "sphere":
            normal = rng.normal(size=(4000, 3))
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            normal[:, 0] = -abs(normal[:, 0])
            return [0.6, 0, 0.2] + 0.035 * normal + noise
        z = rng.uniform(0.1, 0.3, 4000)
        if kind == "cylinder":
            return np.c_[0.6 + 0.035 * np.cos(angle), 0.035 * np.sin(angle), z] + noise
        return np.c_[np.full(4000, 0.55), rng.uniform(-0.05, 0.05, 4000), z] + noise

    def test_the_surface_decides_whatever_the_label_says(self):
        for kind in ("sphere", "cylinder", "box"):
            for label in ("雪克壶", "红球", "盒子"):
                with self.subTest(kind=kind, label=label):
                    tracker = Tracker(label)
                    tracker.score = 1.0
                    points = self.surface(kind)
                    frame = SimpleNamespace(points=lambda mask, points=points: points, pose=np.eye(4))
                    item = tracker.fit(frame, None, 1.0)
                    self.assertEqual(item["shape"], kind)
                    if kind == "sphere":
                        np.testing.assert_allclose(item["center"], [0.6, 0, 0.2], atol=0.003)
                        np.testing.assert_allclose(item["size"], [0.07] * 3, atol=0.004)


if __name__ == "__main__":
    unittest.main()
