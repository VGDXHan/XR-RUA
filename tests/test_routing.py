"""A* proposals, local rounding and scene-aware goto, with no hardware access."""

import unittest
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree

from tests.test_rua import FakeDevice
from x1_rua import native
from x1_rua.config import HZ
from x1_rua.l0 import aperture
from x1_rua.l0.geometry import (
    Check,
    World,
    arm_boxes,
    check_path,
    fixed_box,
    mesh_separation,
    proximity_cost,
)
from x1_rua.l0.planner import Planner, smooth
from x1_rua.l0.routing import (
    Polyline,
    RouteOptions,
    _bounds,
    _inflation,
    _raster,
    _search,
    detour,
)
from x1_rua.l1.robot import Robot
from x1_rua.l1.scene import Scene
from x1_rua.l1.tracking import SceneFrame


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.plan = Planner()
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

    def test_full_open_outer_envelope_blocks_the_narrow_start(self):
        row = self.row.copy()
        row[[6, 13]] = 1.
        check = check_path(self.plan.kin, self.world, row, {"left": row[None, :6]})
        self.assertFalse(check.ok)
        self.assertEqual(check.pair, ("left.left.mount", "block"))
        with self.assertRaisesRegex(ValueError, "起点或终点"):
            detour(self.plan.kin, "left", row, self.world, self.start, self.goal, {}, lambda: False)

    def test_cloud_collides_below_zero_gap_and_reports_sample_across_chunks(self):
        box = replace(fixed_box("left.J1", [0, 0, 0], [.008] * 3), link=1)
        table = fixed_box("table", [0, 0, -1], [.1] * 3)

        def check(box, points):
            world = World(table, (), cKDTree(points), {})
            return Check(*native.robot().check_boxes(world.native, [box], [], ["left"], {}))

        for x, ok in ((.0039, False), (.0041, True), (.0079, True), (.0151, True)):
            hit = check(box, [[x, 0, 0]])
            self.assertEqual(hit.ok, ok)
            self.assertAlmostEqual(hit.clearance, x - .004)
            self.assertEqual(hit.point, None if ok else (x, 0, 0))
        centers = np.zeros((65, 3))
        centers[-1, 1] = .1
        box = replace(box, center=centers, axes=np.repeat(box.axes, 65, axis=0))
        hit = check(box, [[.003, 0, 0], [.001, .1, 0]])
        self.assertEqual((hit.sample, hit.point), (64, (.001, .1, 0)))
        self.assertIn("点云采样点", hit.location)

    def test_passing_near_costs_more_but_is_not_rejected(self):
        table = fixed_box("table", [0, 0, -1], [.1] * 3)
        i = self.plan.kin
        q = np.linspace(self.row[:6], self.row[:6] + [.05, 0, 0, 0, 0, 0], 20)
        low = min(b.center[0, 2] - abs(b.axes[0, 2]) @ b.half for b in arm_boxes(i, "left", q[-1:], self.row[6]) if b.link)
        costs = []
        for gap in (.070, .040, .020, .002):
            wall = fixed_box("plate", [.5, .2, low - gap - .01], [1., 1., .02])
            world = World(table, (), cKDTree(np.empty((0, 3))), {}, fixtures=(wall,))
            self.assertTrue(check_path(i, world, self.row, {"left": q}).ok)
            travel, near = proximity_cost(i, world, self.row, {"left": q})
            self.assertAlmostEqual(travel, .05)
            costs.append(near)
        self.assertEqual(costs[0], 0)
        self.assertEqual(costs, sorted(costs))
        self.assertGreater(costs[-1], costs[1])

    def test_astar_cloud_bounds_match_point_obstacle_with_one_margin(self):
        cloud = np.array([[.6, .16, .3]])
        point = fixed_box("point", cloud[0], [0., 0., 0.])
        for split in (True, False):
            def bounds(world, split=split):
                return _bounds(self.plan.kin, "left", self.row, world, self.start, 1., split=split)
            original = bounds(self.world)
            modeled = bounds(replace(self.world, objects=(point,) + self.world.objects))
            measured = bounds(replace(self.world, obstacles=cKDTree(cloud)))
            for before, model, depth in zip(original, modeled, measured):
                n = len(depth) - len(before)
                self.assertGreater(n, 0)
                np.testing.assert_allclose(model[n:2*n], depth[-n:])

    def test_overlapping_boxes_and_bounded_search(self):
        low = np.array([[-0.2, 0.02, 0], [0.02, 0.02, 0.02], [0.5, 0.5, 0.5]])
        high = np.array([[0.02, 0.02, 0.05], [0.05, 0.02, 0.05], [0.6, 0.6, 0.6]])
        g = _raster(low, high, np.zeros(3), np.array([3, 3, 3]))
        self.assertEqual(g.sum(), 8)
        self.assertTrue(g[1, 1, 1])
        self.assertFalse(g[2, 1, 0])
        with self.assertRaisesRegex(ValueError, "起点或终点"):
            _search(g, (0, 0, 0), (1, 1, 1), lambda: False)
        with self.assertRaises(InterruptedError):
            _search(g, (0, 0, 0), (2, 2, 2), lambda: True)
        g[:, 1, :] = True
        with self.assertRaisesRegex(ValueError, "未找到"):
            _search(g, (0, 0, 0), (2, 2, 2), lambda: False)
        with patch("x1_rua.l0.routing.MAX_EXPANSIONS", 1), self.assertRaisesRegex(ValueError, "上限"):
            _search(g, (0, 0, 0), (2, 2, 2), lambda: False)

    def test_distinct_vertex_projection_matches_all_triangles(self):
        rng = np.random.default_rng(23)
        for side in ("left", "right"):
            joints = rng.uniform(*self.plan.kin.limits(side), size=(12, 6))
            boxes = arm_boxes(self.plan.kin, side, joints, 1.0)
            for box in boxes:
                if not 1 <= box.link <= 6:
                    continue
                self.assertLess(len(box.support), len(box.surface))
                self.assertEqual(len(box.triangles()) * 3, len(box.surface))
                for obstacle in self.world.objects:
                    fast = np.full(len(joints), -10.0)
                    original = fast.copy()
                    mesh_separation(box, obstacle, fast)
                    mesh_separation(replace(box, support=None), obstacle, original)
                    np.testing.assert_allclose(fast, original, atol=1e-12, rtol=0)

    def test_blend_is_local_and_short_adjacent_windows_meet_once(self):
        pts = np.array([[0, 0, 0], [0, 0, 0.06], [0.02, 0, 0.06], [0.02, 0, 0]])
        curve = Polyline(pts, [0.01, 0.01])
        grid = curve.grid(1.6)
        self.assertGreater(np.diff(grid).min(), 1e-9)
        self.assertLessEqual(np.diff(grid).max() * 1.6, 0.0800001)
        u = np.array([0, 0.04, 0.06, 0.10, 0.14]) / 0.14
        pos = curve.positions(u)
        np.testing.assert_allclose(pos[[0, -1]], pts[[0, -1]], atol=1e-12)
        np.testing.assert_allclose(pos[[1, 3]], [[0, 0, 0.04], [0.02, 0, 0.04]], atol=1e-12)
        np.testing.assert_allclose(pos[2], [0.01 / 6, 0, 0.06 - 0.01 / 6])

    def test_auto_uses_fewer_knots_and_preserves_line(self):
        q = np.zeros(6)
        t = self.plan.fk("left", q)
        target = t[:3, 3] + [0, 0, 0.20]
        with patch.object(self.plan, "solve", wraps=self.plan.solve) as solve:
            rows = self.plan.cartesian("left", q, target, t[:3, :3], "auto")
            count = solve.call_count
            solve.reset_mock()
            self.plan.cartesian("left", q, target, t[:3, :3], "line")
            self.assertLess(count, solve.call_count)
        u = smooth(np.linspace(0, 1, len(rows)))
        expected = t[:3, 3] + u[:, None] * (target - t[:3, 3])
        actual = np.array([self.plan.fk("left", r)[:3, 3] for r in rows])
        self.assertLess(np.linalg.norm(actual - expected, axis=1).max(), 0.004)

    def test_adaptive_refinement_reuses_solved_knots(self):
        q = np.zeros(6)
        t = self.plan.fk("left", q)
        target = t[:3, 3] + [0, 0, 0.06]
        with (
            patch.object(self.plan, "_refine", side_effect=[np.array([0.25]), np.array([])]),
            patch.object(self.plan, "solve", wraps=self.plan.solve) as solve,
        ):
            self.plan.cartesian("left", q, target, t[:3, :3], "auto")
        self.assertEqual(solve.call_count, 3)
        np.testing.assert_allclose(solve.call_args_list[-1].args[2], t[:3, 3] + [0, 0, 0.015])

    def test_fk_deviation_splits_only_the_bad_interval(self):
        q = self.row[:6]
        t = self.plan.fk("left", q)
        omega = np.zeros(3)
        line = Polyline([t[:3, 3], t[:3, 3] + [0, 0, 0.06]])
        grid = np.array([0.0, 0.5, 1.0])

        # Use the first joint as the path parameter for an isolated FK-error test.
        def spline(u):
            return np.column_stack((u, np.zeros((len(u), 5))))

        def fk(_, joints):
            pose = t.copy()
            pose[2, 3] += 0.06 * joints[0]
            if joints[0] == 0.75:
                pose[0, 3] += 0.002
            return pose

        with patch.object(self.plan, "fk", side_effect=fk):
            extra = self.plan._refine("left", line, t, omega, grid, spline, spline(grid))
        np.testing.assert_array_equal(extra, [0.75])

    def test_soft_cost_avoids_wall_but_keeps_a_narrow_passage(self):
        grid = np.zeros((13, 11, 3), bool)
        grid[3:10, :5, :] = True
        mask = grid.copy()
        src, dst = (0, 5, 1), (12, 5, 1)
        options = RouteOptions(inflation_mm=80, inflation_weight=6)
        cost = _inflation(grid, 0.02, options)
        self.assertGreater(cost[6, 5, 1], cost[6, 6, 1])
        self.assertEqual(cost[6, 8, 1], 0)
        self.assertIsNone(_inflation(grid, 0.02, replace(options, inflation_mm=0)))
        direct = _search(grid, src, dst, lambda: False)
        detoured = _search(grid, src, dst, lambda: False, cost)
        self.assertGreater(detoured[:, 1].max(), direct[:, 1].max())
        np.testing.assert_array_equal(grid, mask)
        grid[:, 6:] = True
        cost = _inflation(grid, 0.02, options)
        np.testing.assert_array_equal(_search(grid, src, dst, lambda: False, cost), direct)
        grid[6, 5, :] = True
        with self.assertRaises(ValueError):
            _search(grid, src, dst, lambda: False, cost)

    def test_smoothing_controls_geometry_and_timing(self):
        for args in ({"smoothness": 1.2}, {"inflation_mm": -1}, {"inflation_weight": np.nan}):
            with self.assertRaises(ValueError):
                RouteOptions(**args)
        widths = []
        peaks = []
        for smoothness in (0, 0.5, 1):
            options = RouteOptions(smoothness=smoothness)
            _, blend = detour(
                self.plan.kin,
                "left",
                self.row,
                self.world,
                self.start,
                self.goal,
                {},
                lambda: False,
                options=options,
            )
            widths.append(blend)
            rows, check, via = Planner(options).route(
                "left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: False
            )
            self.assertEqual(via, "astar")
            self.assertTrue(check.ok)
            self.assertLessEqual(Planner._rate_ratio(rows), 1)
            np.testing.assert_allclose(self.plan.fk("left", rows[-1])[:3, 3], self.goal, atol=0.004)
            peaks.append(np.max(abs(np.diff(rows, n=3, axis=0))) * HZ**3)
        np.testing.assert_array_equal(widths[0], 0)
        np.testing.assert_allclose(widths[1], widths[2] / 2)
        self.assertLessEqual(peaks[-1], 60)
        self.assertLess(peaks[-1], peaks[0])

    def test_rejected_arm_sample_is_local_to_one_search(self):
        self.plan.options = RouteOptions(inflation_mm=0)

        def reject_first(kin, world, row, paths, grips):
            if checks.call_count == 1:
                return Check(-0.03, "elbow", "left", len(paths["left"]) // 2)
            return check_path(kin, world, row, paths, grips)

        from x1_rua.l0 import planner

        history = []

        def proposal(*args, **kwargs):
            history.append(len(kwargs["exclusions"]))
            return detour(*args, **kwargs)

        with (
            patch.object(planner, "check_path", side_effect=reject_first) as checks,
            patch.object(planner, "detour", side_effect=proposal),
        ):
            for _ in range(2):
                _, verdict = self.plan.avoid(
                    "left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: False
                )
                self.assertTrue(verdict.ok)
        self.assertEqual(history[0:2], [0, 1])
        self.assertEqual(history[-1], 0)

    def test_collision_reduces_blend_then_rejects_all_unsafe_proposals(self):
        # Isolate one hard-grid search without the optional soft-grid retry.
        self.plan.options = RouteOptions(inflation_mm=0)
        widths = []
        original = self.plan._track

        def track(*args, **kwargs):
            widths.append(args[3].widths)
            return original(*args, **kwargs)

        with (
            patch.object(self.plan, "_track", side_effect=track),
            patch("x1_rua.l0.planner.check_path", return_value=Check(0.0, "blocked")),
            self.assertRaisesRegex(ValueError, "blocked"),
        ):
            self.plan.avoid("left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: False)
        self.assertEqual(len(widths), 3)
        np.testing.assert_allclose(widths[1], widths[0] / 2)
        np.testing.assert_allclose(widths[2], 0)
        with self.assertRaises(InterruptedError):
            self.plan.avoid("left", self.row, self.goal, np.eye(3), self.world, cancelled=lambda: True)

    def test_non_grid_goal_and_actual_rate_limits(self):
        goal = self.goal + [0.002, 0.003, 0.001]
        pts, widths = detour(
            self.plan.kin, "left", self.row, self.world, self.start, goal, {}, lambda: False
        )
        np.testing.assert_array_equal(pts[-1], goal)
        self.assertTrue((widths > 0).all())
        rows, check = self.plan.avoid(
            "left", self.row, goal, np.eye(3), self.world, cancelled=lambda: False
        )
        self.assertTrue(check.ok)
        self.assertTrue(check_path(self.plan.kin, self.world, self.row, {"left": rows}).ok)
        np.testing.assert_allclose(self.plan.fk("left", rows[-1])[:3, 3], goal, atol=0.004)
        self.assertLessEqual(abs(np.diff(rows, axis=0)).max() * HZ, 1.1)
        self.assertLessEqual(abs(np.diff(rows, n=2, axis=0)).max() * HZ**2, 4)

    def test_scene_trial_and_execution_only_reroute_absolute_auto(self):
        d = FakeDevice()
        self.addCleanup(d.close)
        d.initial[:] = self.row
        robot = Robot(d, "test", Event(), None, Mock(), Mock())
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
        self.assertEqual(trial.path, "astar")
        self.assertFalse(d.calls)
        scene.frame = replace(scene.frame, received=monotonic() - 2)
        self.assertFalse(robot.goto("left", self.goal, dry_run=True).ok)
        scene.frame = replace(scene.frame, received=monotonic())
        result = robot.goto("left", self.goal)
        self.assertTrue(result.moved)
        self.assertEqual(result.path, "astar")
        self.assertEqual(len(d.calls), 1)
