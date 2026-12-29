"""Unit tests for the CPU-only joint-space planning backend and TOPP-RA."""

import unittest
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from tests.test_rua import FakeDevice
from x1_rua.config import HZ
from x1_rua.l0 import aperture
from x1_rua.l0.geometry import World, check_path, fixed_box
from x1_rua.l0.joint_planner import (
    A_MAX,
    V_MAX,
    JointPolyline,
    corner_widths,
    rrt_connect,
    shortcut_path,
    toppra_time_law,
)
from x1_rua.l0.planner import Planner, RouteBlocked
from x1_rua.l0.routing import RouteOptions
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import Scene
from x1_rua.l1.tracking import SceneFrame


class JointPlannerTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner(RouteOptions(backend="joint"))
        self.start = np.array([0.56, 0.14, 0.20])
        self.goal = np.array([0.56, 0.40, 0.20])
        self.row = np.zeros(14)
        self.row[[6, 13]] = aperture.POINTS[-1][1]
        self.row[:6] = self.plan.solve("left", self.row[:6], self.start, np.eye(3))
        self.world = World(
            fixed_box("table", [0.70, 0, 0.085], [0.7, 1.2, 0.08]),
            (fixed_box("block", [0.52, 0.27, 0.165], [0.22, 0.03, 0.08]),),
            cKDTree(np.empty((0, 3))),
            {},
            refine_mesh=True,
        )

    def test_backend_option_validation(self):
        self.assertEqual(RouteOptions().backend, "astar")
        self.assertEqual(RouteOptions(backend="joint").backend, "joint")
        with self.assertRaises(ValueError):
            RouteOptions(backend="ompl")

    def test_joint_polyline_convex_hull_and_derivatives(self):
        pts = np.array([
            [0.0, 0.2, -0.5, 0.0, 0.0, 0.0],
            [0.4, 0.2, -0.5, 0.0, 0.2, 0.0],
            [0.4, 0.9, -1.0, 0.3, 0.2, -0.2],
            [0.1, 1.1, -1.2, 0.1, -0.1, 0.1],
        ])
        widths = corner_widths(pts, smoothness=1.0)
        curve = JointPolyline(pts, widths)
        u = np.linspace(0.0, 1.0, 401)
        q, dq, d2q = curve.derivatives(u)
        np.testing.assert_allclose(q[[0, -1]], pts[[0, -1]], atol=1e-12)
        self.assertTrue((q >= pts.min(axis=0) - 1e-12).all())
        self.assertTrue((q <= pts.max(axis=0) + 1e-12).all())
        # Verify analytical first/second derivatives against central differences.
        h = 1e-5
        interior = np.array([0.08, 0.22, 0.35, 0.52, 0.68, 0.85])
        _, dq_a, d2q_a = curve.derivatives(interior)
        qp = curve.positions(interior + h)
        qm = curve.positions(interior - h)
        q0 = curve.positions(interior)
        np.testing.assert_allclose(dq_a, (qp - qm) / (2 * h), atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(d2q_a, (qp - 2 * q0 + qm) / (h * h), atol=1e-2, rtol=1e-2)
        # First derivative is continuous across exact corner midpoints.
        eps = 1e-6
        corners = curve.s[1:-1] / curve.length
        _, dq_l, _ = curve.derivatives(corners - eps)
        _, dq_r, _ = curve.derivatives(corners + eps)
        np.testing.assert_allclose(dq_l, dq_r, atol=1e-3)

    def test_toppra_respects_limits_and_smoothness(self):
        pts = np.array([
            [0.0, 0.2, -0.3, 0.0, 0.0, 0.0],
            [0.6, 0.2, -0.8, 0.2, 0.1, 0.0],
            [0.6, 1.0, -1.2, -0.2, 0.4, 0.2],
            [0.1, 1.3, -1.0, 0.0, -0.2, 0.0],
        ])
        curve = JointPolyline(pts, corner_widths(pts, smoothness=1.0))
        fast = toppra_time_law(curve, smoothness=0.0)
        smooth = toppra_time_law(curve, smoothness=1.0)
        slow = toppra_time_law(curve, smoothness=1.0, gentle=True)
        for rows, check_jerk in ((fast, False), (smooth, True), (slow, True)):
            np.testing.assert_allclose(rows[0], pts[0], atol=1e-12)
            np.testing.assert_allclose(rows[-1], pts[-1], atol=1e-12)
            self.assertLessEqual(np.max(np.abs(np.diff(rows, axis=0))) * HZ, V_MAX + 1e-9)
            self.assertLessEqual(np.max(np.abs(np.diff(rows, n=2, axis=0))) * HZ**2, A_MAX + 1e-9)
            if check_jerk:
                self.assertLessEqual(np.max(np.abs(np.diff(rows, n=3, axis=0))) * HZ**3, 60.0 + 1e-6)
        self.assertGreater(len(slow), len(smooth))
        # Also accepts a CubicSpline directly and runs faster than naive half-budget split.
        grid = np.linspace(0.0, 1.0, len(pts))
        spline = CubicSpline(grid, pts)
        sp_rows = toppra_time_law(spline, smoothness=0.0)
        self.assertLessEqual(np.max(np.abs(np.diff(sp_rows, axis=0))) * HZ, V_MAX + 1e-9)
        self.assertLessEqual(np.max(np.abs(np.diff(sp_rows, n=2, axis=0))) * HZ**2, A_MAX + 1e-9)
        naive = self.plan._time_law(spline, 0.6, np.zeros(3), gentle=False)
        self.assertLessEqual(len(sp_rows), len(naive))

    def test_direct_fast_path_in_free_space(self):
        free_world = replace(self.world, objects=())
        rows, check, via = self.plan.route(
            "left", self.row, self.goal, np.eye(3), free_world, cancelled=lambda: False
        )
        self.assertEqual(via, "direct")
        self.assertTrue(check.ok)
        self.assertTrue(check_path(self.plan.kin, free_world, self.row, {"left": rows}).ok)
        np.testing.assert_allclose(self.plan.fk("left", rows[-1])[:3, 3], self.goal, atol=0.004)

    def test_detour_avoids_block_deterministically_with_4mm_margin(self):
        first, check1, via1 = self.plan.route(
            "left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: False
        )
        second, check2, via2 = self.plan.route(
            "left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: False
        )
        self.assertEqual((via1, via2), ("joint", "joint"))
        self.assertTrue(check1.ok and check2.ok)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(first[0], self.row[:6], atol=1e-12)
        np.testing.assert_allclose(self.plan.fk("left", first[-1])[:3, 3], self.goal, atol=0.004)
        self.assertLessEqual(np.max(np.abs(np.diff(first, axis=0))) * HZ, V_MAX + 1e-9)
        self.assertLessEqual(np.max(np.abs(np.diff(first, n=2, axis=0))) * HZ**2, A_MAX + 1e-9)
        self.assertLessEqual(np.max(np.abs(np.diff(first, n=3, axis=0))) * HZ**3, 60.0 + 1e-6)
        probe = np.empty((2 * len(first) - 1, 6))
        probe[::2], probe[1::2] = first, 0.5 * (first[:-1] + first[1:])
        self.assertTrue(check_path(self.plan.kin, self.world, self.row, {"left": probe}).ok)

    def test_exact_goal_pinned_and_cancellation_respected(self):
        exact = self.plan.solve("left", self.row[:6], self.goal, np.eye(3))
        rows, check, via = self.plan.route(
            "left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: False, exact=exact
        )
        self.assertEqual(via, "joint")
        self.assertTrue(check.ok)
        np.testing.assert_allclose(rows[-1], exact, atol=1e-12)
        with self.assertRaises(InterruptedError):
            self.plan.route(
                "left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: True, exact=exact
            )
        with self.assertRaises(InterruptedError):
            rrt_connect(
                self.plan.kin, self.world, self.row, "left", {}, self.row[:6], exact, cancelled=lambda: True
            )

    def test_blocked_start_or_unreachable_goal_raises_route_blocked(self):
        bad_row = self.row.copy()
        bad_row[[6, 13]] = 1.0
        with self.assertRaises(RouteBlocked):
            self.plan.route(
                "left", bad_row, self.goal, np.eye(3), self.world, cancelled=lambda: False
            )
        # Fully enclosing box around goal prevents any path.
        wall = fixed_box("cover", self.goal, [0.30, 0.30, 0.30])
        sealed = replace(self.world, objects=(wall,))
        with self.assertRaises(RouteBlocked):
            self.plan.route(
                "left", self.row, self.goal, np.eye(3), sealed, cancelled=lambda: False
            )

    def test_shortcut_preserves_collision_free_endpoints(self):
        exact = self.plan.solve("left", self.row[:6], self.goal, np.eye(3))
        raw, direct = rrt_connect(
            self.plan.kin, self.world, self.row, "left", {}, self.row[:6], exact, cancelled=lambda: False
        )
        self.assertFalse(direct)
        short = shortcut_path(
            self.plan.kin, self.world, self.row, "left", {}, raw, cancelled=lambda: False
        )
        self.assertLessEqual(len(short), len(raw))
        np.testing.assert_allclose(short[[0, -1]], raw[[0, -1]], atol=1e-12)

    def test_robot_goto_supports_joint_backend_and_keeps_line_strict(self):
        d = FakeDevice()
        self.addCleanup(d.close)
        d.initial[:] = self.row
        robot = Robot(d, "test", Event(), None, Mock(), Mock())
        robot.plan = self.plan
        with patch.object(Scene, "workers", return_value=()):
            robot.scene()
        self.addCleanup(robot.close_scene)
        scene = robot.live_scene
        scene.frame = SceneFrame(1, monotonic(), 0, self.row, None, None, {}, self.world)
        for options in (
            {"xyz": self.goal, "path": "line"},
            {"by": [0, 0.26, 0]},
            {"xyz": self.goal, "contact": True},
        ):
            self.assertFalse(robot.goto("left", dry_run=True, **options).ok)
        trial = robot.goto("left", self.goal, dry_run=True)
        self.assertTrue(trial.ok, trial)
        self.assertEqual(trial.path, "joint")
        result = robot.goto("left", self.goal)
        self.assertTrue(result.moved)
        self.assertEqual(result.path, "joint")
        self.assertEqual(len(d.calls), 1)
