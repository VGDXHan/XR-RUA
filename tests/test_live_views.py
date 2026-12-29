"""Offline PyQt checks for three cameras, the 3D scene and same-frame annotations."""

import os
import time
import unittest
from collections import deque
from dataclasses import replace
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from x1_rua.config import CAMS, LIFT_REFERENCE_M
from x1_rua.demo import example
from x1_rua.l0.camera import RosCameras
from x1_rua.l0.device import Recording
from x1_rua.l0.geometry import fixed_box
from x1_rua.l0.grasp import Route
from x1_rua.l1.perception_view import PerceptionFrame
from x1_rua.l1.plan_view import PlanView, StationDisplay, planning_view, show_request
from x1_rua.l1.scene import MAX_AGE
from x1_rua.station.coordinator import Stream


class LiveViewsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua.gui import W

        cls.wait = staticmethod(QTest.qWait)
        cls.app = W.QApplication.instance() or W.QApplication([])
        def route(planner, frame, arm, key, grasp, cancelled):
            return Route(grasp, np.tile(frame.row[:6], (3, 1)), 0.1, "", reachable=True)

        with patch("x1_rua.demo.approach_path", route):
            cls.frame, cls.routes, _, _ = example()

    def setUp(self):
        from x1_rua.gui import STYLE, C, Window

        self.enterContext(patch("x1_rua.gui.X1", side_effect=AssertionError("offline only")))
        self.enterContext(patch("x1_rua.gui.run", side_effect=AssertionError("no model")))
        self.w = Window(preload=False, auto_connect=False)
        self.w.timer.stop()
        self.w.setStyleSheet(STYLE)
        self.w.resize(1280, 800)
        self.w.show()
        # The test does not run QApplication.exec(). Release this GL context before the next window.
        self.addCleanup(self.app.sendPostedEvents, None, C.QEvent.DeferredDelete)
        self.addCleanup(self.w.close)
        self.device = Recording()
        self.w.switch(self.device, LIFT_REFERENCE_M)
        self.wait(10)

    def packet(self, *, age=0, seq=1, source="scene"):
        def sample(value):
            return np.full((90, 160, 3), value, np.uint8)

        detections = tuple(
            {
                **item,
                "target": name,
                "status": "tracked",
                "candidate_count": 2,
                "selected_rank": 1,
                "candidates": (),
            }
            for name, item in self.frame.items.items()
        )
        return PerceptionFrame(
            replace(self.frame, seq=seq, stamp=float(seq), received=time.monotonic() - age),
            sample(30),
            detections,
            source,
            turn=2,
            overlay=sample(80),
            cloud=(self.frame.xyz, self.frame.colors),
        )

    def open_scene(self):
        from x1_rua.scene_view import SceneView

        view = SceneView()
        self.addCleanup(view.close)
        view.show()
        return view

    @staticmethod
    def color(pane):
        return pane.pix.toImage().pixelColor(0, 0).red()

    def test_latest_packet_and_only_its_own_annotations_are_displayed(self):
        panel = self.w.perception
        head = self.w.panes["head"]
        self.w.incoming.append(self.packet(seq=9))
        self.w.incoming.append(self.packet(seq=10))
        self.assertEqual(len(self.w.incoming), 1)
        self.w.refresh()
        self.assertEqual(panel.packet.scene.seq, 10)
        self.assertEqual(panel.version.text(), "实时")
        self.assertEqual(head.caption, head.name)
        self.assertEqual(self.color(head), 80)
        self.assertEqual(len(panel.scene.cloud), len(self.frame.xyz))
        self.assertEqual([text for _, text, _ in panel.scene.labels], ["雪克壶", "透明杯"])
        self.assertEqual(len(panel.scene.lines), 2)
        self.assertIn("雪克壶", panel.scene.lines[0][0])
        self.assertIn("680", panel.scene.lines[0][0])
        self.assertTrue(all(self.w.panes[cam].pix for cam in CAMS[1:]))

    def test_late_frame_does_not_replace_the_last_render_and_disconnect_clears_it(self):
        panel = self.w.perception
        head = self.w.panes["head"]
        first = self.packet()
        self.w.incoming.append(first)
        self.w.refresh()
        self.assertEqual(self.color(head), 80)
        previous = head.pix
        labels = panel.scene.labels
        self.w.incoming.append(replace(self.packet(seq=2, age=MAX_AGE + 1), detections=()))
        self.device.cameras.frames["head"].stamp = 3
        with patch("x1_rua.live_views.monotonic", return_value=first.received + MAX_AGE + 1):
            self.w.refresh()
        self.assertIsNone(panel.packet)
        self.assertIn("已过期", head.caption)
        self.assertIs(head.pix, previous)
        self.assertIs(panel.scene.cloud, first.cloud[0])
        self.assertIs(panel.scene.labels, labels)
        self.assertEqual(panel.version.text(), "上帧")
        self.assertEqual(head.scene_seq, 1)
        self.w.incoming.append(self.packet(seq=3, age=7.4, source="initial"))
        self.w.refresh()
        self.assertIs(head.pix, previous)
        self.assertIn("快照", panel.version.text())
        old = self.w.incoming
        self.w.switch(None, None)
        self.assertIsNone(panel.packet)
        self.assertFalse(panel.frozen)
        self.assertFalse(len(panel.scene.cloud) or panel.scene.labels or panel.scene.lines)
        self.assertFalse(any(p.pix for p in self.w.panes.values()))
        old.append(self.packet())
        self.w.switch(self.device, LIFT_REFERENCE_M)
        self.assertIsNone(panel.packet)
        self.w.incoming.append(self.packet())
        self.w.refresh()
        self.device.cameras.after_motion = time.monotonic()
        self.w.refresh()
        self.assertIsNone(panel.packet)
        self.assertTrue(panel.frozen)

    def test_expired_scene_and_head_hold_while_wrist_video_keeps_up(self):
        display = self.station()
        w = self.w
        w.resize(970, 650)
        panel = w.perception
        first = display.live = self.packet(seq=8)
        w.refresh()
        self.wait(20)
        geometry = panel.scene.geometry()
        head = w.panes["head"]
        picture = head.pix
        with patch("x1_rua.live_views.monotonic", return_value=first.received + 5):
            for i, name in enumerate(CAMS):
                frame = self.device.cameras.frames[name]
                frame.stamp = 20
                frame.rgb = np.full((90, 160, 3), 100 + i, dtype=np.uint8)
            w.refresh()
            display.live = None
            w.refresh()
            w.show_status()
            self.wait(20)
        self.assertEqual(w.status.devices["感知"][1], "已过期")
        self.assertIsNone(panel.packet)
        self.assertIs(panel.scene.cloud, first.cloud[0])
        self.assertEqual(panel.scene.geometry(), geometry)
        self.assertTrue(panel.legend.isVisible())
        self.assertIn("已过期", panel.scene.status)
        self.assertIs(head.pix, picture)
        self.assertEqual([self.color(w.panes[c]) for c in CAMS], [80, 101, 102])
        display.live = self.packet(seq=9)
        w.refresh()
        self.assertIs(panel.packet, display.live)
        self.assertIs(panel.scene.cloud, display.live.cloud[0])
        self.assertFalse(panel.frozen)
        self.assertEqual(head.stamp, 9)
        self.assertEqual(head.caption, head.name)
        self.assertEqual(head.scene_seq, 9)
        self.assertNotIn("已过期", panel.scene.status)

    def test_short_scene_gap_keeps_the_complete_exposure_but_marks_expiry(self):
        display = self.station()
        head = self.w.panes["head"]
        display.live = self.packet(seq=10)
        self.w.refresh()
        previous = head.pix
        raw = self.device.cameras.frames["head"]
        raw.stamp = 15
        late = display.live.received + MAX_AGE + 0.1
        with patch("x1_rua.gui.time.monotonic", return_value=late), patch(
            "x1_rua.live_views.monotonic", return_value=late
        ):
            self.w.refresh()
            self.assertIsNone(self.w.perception.packet)
            self.assertIn("已过期", self.w.perception.count.text())
            self.assertIn("已过期", head.caption)
            self.assertIs(head.pix, previous)
            self.assertEqual(head.stamp, 10)
        display.live = self.packet(seq=11)
        self.w.refresh()
        self.assertEqual(head.stamp, 11)
        self.assertEqual(head.caption, head.name)
        self.assertEqual(head.scene_seq, 11)
        self.assertEqual(self.color(head), 80)

    def test_camera_switches_once_the_annotation_catches_up_and_keeps_its_frame_on_a_gap(self):
        display = self.station()
        head = self.w.panes["head"]
        raw = self.device.cameras.frames["head"]
        raw.stamp = 12
        self.w.refresh()
        original = head.pix
        display.live = self.packet(seq=11)
        self.w.refresh()
        self.assertIs(head.pix, original)
        self.assertEqual(head.stamp, 12)
        display.live = self.packet(seq=12)
        self.w.refresh()
        self.assertEqual(head.caption, head.name)
        self.assertEqual(head.scene_seq, 12)
        self.assertEqual(self.color(head), 80)
        shown = head.pix
        self.w.clear_views()
        self.assertIs(head.pix, shown)
        display.live = None
        self.device.cameras.after_motion = time.monotonic()
        self.device.cameras.preview = lambda cam: None
        self.w.refresh()
        self.assertIs(head.pix, shown)
        self.assertIn("已过期", head.caption)
        self.w.switch(None, None)
        self.assertIsNone(head.pix)
        self.assertIsNone(head.stamp)

    def test_collision_marker_in_the_scene_and_candidate_view(self):
        from x1_rua.l0.geometry import Check
        from x1_rua.l1.perception_view import PerceptionRenderer
        from x1_rua.l1.views import CENTER

        hit = Check(.003, "left.J4 / 环境点云 间距 3.0 mm", "left", 0,
                    ("left.J4", "环境点云"), tuple(CENTER))
        view = self.open_scene()
        packet = replace(self.packet(), collision=hit, collision_seq=1)
        renderer = PerceptionRenderer(None, self.w.perception.scene.kin)
        rendered = renderer._draw(packet, None, None)
        panel = self.w.perception
        panel.receive(rendered)
        np.testing.assert_allclose(panel.scene.parts["碰撞"][:, :3].mean(0), CENTER, atol=1e-6)
        self.assertIn("碰撞", [text for _, text, _ in panel.scene.labels])
        self.assertIn(hit.location, panel.scene.lines[-1][0])
        route = replace(self.routes[0], rows=None, reason=hit.reason, collision=hit)
        view.receive((packet.scene, (route,), "left", ""))
        self.wait(20)
        self.assertIn(hit.location, view.detail.text())
        self.assertFalse(view.canvas.grab().isNull())
        panel.receive(None)
        self.assertFalse(panel.scene.lines)

    def test_small_window(self):
        from x1_rua.gui import W

        self.w.resize(970, 650)
        panel = self.w.perception
        self.w.incoming.append(self.packet())
        self.w.refresh()
        self.wait(25)
        self.assertEqual(self.w.width(), 970)
        self.assertEqual(self.w.height(), 650)
        self.assertTrue(self.w.pause.isVisible() and self.w.pause.isEnabled())
        for item in (self.w.hint, self.w.connect_btn, self.w.home_btn, self.w.release_btn, self.w.pause):
            self.assertGreaterEqual(item.width(), item.minimumSizeHint().width())
        self.assertTrue(panel.scene.isVisible() and panel.scene.height() >= 130)
        self.assertEqual(self.w.status.height(), 44)
        self.assertTrue(self.w.status.isChecked())
        self.w.status.toggle()
        self.assertFalse(self.w.status.isChecked())
        self.assertEqual(self.w.status.height(), 44)
        self.w.panes["left_wrist"].clicked.emit()
        enlarged = self.w.panes["left_wrist"].findChild(W.QDialog)
        self.assertTrue(enlarged.isVisible())
        enlarged.close()

    def test_workbench_suppresses_hover_tooltips(self):
        from x1_rua.gui import C, G, W

        for widget in (self.w.perception.scene, self.w.status, self.w.pause, self.w.prompt):
            pos = widget.rect().center()
            self.app.sendEvent(widget, G.QHelpEvent(C.QEvent.ToolTip, pos, widget.mapToGlobal(pos)))
            self.assertFalse(W.QToolTip.isVisible())

    def test_mouse_moves_the_view(self):
        from PyQt5 import QtCore as C
        from PyQt5 import QtGui as G
        from PyQt5.QtCore import Qt

        scene = self.w.perception.scene
        self.w.incoming.append(self.packet())
        self.w.refresh()

        def drag(button):
            for kind, x, held in ((C.QEvent.MouseButtonPress, 100, button), (C.QEvent.MouseMove, 140, button)):
                event = G.QMouseEvent(kind, C.QPointF(x, 80), button, held, Qt.NoModifier)
                self.app.sendEvent(scene, event)

        azimuth, focus = scene.camera.azimuth, scene.camera.focus.copy()
        drag(Qt.LeftButton)
        self.assertNotEqual(scene.camera.azimuth, azimuth)
        np.testing.assert_array_equal(scene.camera.focus, focus)
        drag(Qt.MiddleButton)
        self.assertGreater(np.linalg.norm(scene.camera.focus - focus), 0.01)
        distance = scene.camera.distance
        scene.camera.zoom(1)
        self.assertLess(scene.camera.distance, distance)

    def test_arms_are_drawn_between_tasks(self):
        panel = self.w.perception
        self.w.refresh()
        self.w.pose.result(timeout=2)
        self.w.refresh()
        self.assertIsNone(panel.packet)
        self.assertEqual(set(panel.scene.hands), {"left", "right"})
        self.assertEqual(panel.scene.message, "")
        self.w.switch(None, None)
        self.assertFalse(panel.scene.hands)

    def station(self):
        display = StationDisplay(self.w.perception.scene.kin)
        self.device.physical = SimpleNamespace(display=display)
        self.device.cameras.after_motion = 0.0
        self.w.switch(self.device, LIFT_REFERENCE_M)
        return display

    def test_idle_and_layer_switch_keep_only_actual_voxels_at_full_size(self):
        display = self.station()
        panel = self.w.perception
        self.assertIn("等待障碍图", panel.count.text())
        f = self.packet()
        box = fixed_box("障碍", [0.625, 0.025, 0.205], [0.01] * 3)
        display.live = replace(f, scene=replace(f.scene, world=replace(f.scene.world, fixtures=(box,))))
        self.w.refresh()
        scene = panel.scene
        self.assertIs(panel.packet, display.live)
        self.assertIn("1 个体素", panel.count.text())
        np.testing.assert_array_equal(scene.cloud, f.cloud[0])
        np.testing.assert_allclose(scene.parts["点云"][:, 6:9], f.cloud[1] / 255, atol=1e-6)
        cubes = scene.parts["障碍"]
        np.testing.assert_allclose(np.ptp(cubes[:, :3], axis=0), 0.01, atol=1e-6)
        np.testing.assert_allclose(cubes[:, :3].mean(0), box.center[0], atol=1e-6)
        parts = dict(scene.parts)
        panel.only.click()
        self.assertTrue(scene.only_obstacles)
        self.assertTrue(all(scene.parts[k] is v for k, v in parts.items()))
        self.assertIs(panel.packet, display.live)
        panel.only.click()
        self.assertFalse(scene.only_obstacles)
        display.live = self.packet(seq=2)
        self.w.refresh()
        self.assertIn("0 个体素", panel.count.text())
        self.assertFalse(len(scene.centers))
        self.device.cameras.after_motion = time.monotonic()
        self.w.refresh()
        self.assertIsNone(panel.packet)
        self.assertIn("已过期", panel.count.text())

    def test_object_readings_follow_live_frames_and_yield_to_warnings(self):
        display = self.station()
        panel = self.w.perception
        legend = panel.legend
        display.live = self.packet()
        self.w.refresh()
        first, second = display.live.detections
        key = first["target"]
        self.assertTrue(legend.isVisible())
        self.assertIn("100%", legend.buttons[key].text())
        legend.buttons[key].click()
        self.assertIn("680, 230, 205 mm", legend.details.text())
        changed = dict(first, center=(0.70, 0.20, 0.15), score=0.84, attached="left")
        display.live = replace(self.packet(seq=2), detections=(changed, second))
        self.w.refresh()
        self.assertTrue(legend.details.isVisible())
        self.assertIn("左手持有", legend.details.text())
        self.assertIn("700, 200, 150 mm", legend.details.text())
        self.assertIn("84%", legend.buttons[key].text())
        legend.buttons[second["target"]].click()
        self.assertFalse(legend.buttons[key].isChecked())
        self.assertNotIn("左手持有", legend.details.text())
        display.live = replace(self.packet(seq=3), reason="规划受阻")
        self.w.refresh()
        self.assertFalse(legend.isVisible())
        self.assertIn("规划受阻", panel.scene.lines[0][0])
        self.w.switch(None, None)
        self.assertFalse(legend.buttons)

    def test_scene_zoom_preserves_the_view_and_keeps_camera_frames_live(self):
        display = self.station()
        panel = self.w.perception
        self.w.resize(970, 650)
        display.live = self.packet()
        self.w.refresh()
        self.wait(10)
        height = panel.scene.height()
        panel.scene.camera.orbit(30, 10)
        angle = panel.scene.camera.azimuth
        panel.zoom.click()
        self.wait(10)
        self.assertGreater(panel.scene.height(), height)
        self.assertFalse(self.w.panes["head"].isVisible())
        display.live = self.packet(seq=2)
        self.w.refresh()
        panel.zoom.click()
        self.wait(10)
        self.assertTrue(self.w.panes["head"].isVisible())
        self.assertEqual(self.w.panes["head"].stamp, 2)
        self.assertEqual(panel.scene.camera.azimuth, angle)
        self.assertIs(panel.packet, display.live)

    def test_reviewed_paths_arrive_without_a_camera_refresh_and_keep_up_with_both_arms(self):
        display = self.station()
        panel = self.w.perception
        self.assertEqual(panel.source.currentData(), "live")
        display.live = self.packet(seq=7)
        self.w.refresh()
        scene, robot = panel.scene, SimpleNamespace(perception=display)
        scene.setUpdatesEnabled(False)  # inspect the vertices before GL consumes them
        rows = np.linspace(self.frame.row[:6], self.frame.row[:6] + 0.1, 12)
        paths = {"left": rows, "right": rows[::-1]}
        with planning_view(robot, self.frame, "left"):
            show_request(self.frame.row, self.frame.world, tuple(paths), SimpleNamespace(voxels=[]), paths)
            self.w.show_routes()
            self.assertFalse(scene.routes)  # still in review

        # Timer stopped. Both the submission and the drawing completion must wake Qt.
        self.app.processEvents()
        for _, future in self.w.route_draws.values():
            future.result(2)
        self.wait(10)
        self.assertEqual(set(scene.routes), set(paths))
        self.assertIs(panel.packet, display.live)
        self.assertFalse(scene.lines)
        self.assertIn("雪克壶", panel.version.toolTip())
        left, right = scene.parts["left轨迹"], scene.parts["right轨迹"]
        np.testing.assert_array_equal(left, scene._route(scene.routes["left"][0]))
        self.assertFalse(np.array_equal(left[0, 6:9], right[0, 6:9]))
        self.assertEqual(len(left), 2 * (len(rows) - 1))
        stream = Stream(paths, {}, None, tick=7, lag={"left": 2})
        with display.executing(stream):
            display.live = self.packet(seq=8)
            self.w.refresh()
            self.assertIs(panel.packet, display.live)
            self.assertEqual(scene.routes["left"][1], 4)
            self.assertEqual(scene.routes["right"][1], 6)
            self.assertTrue(np.all(scene.parts["left轨迹"][:8, 9] < 1))
            self.assertTrue(np.all(scene.parts["left轨迹"][8:, 9] == 1))
            cloud = scene.parts["点云"]
            stream.tick += 1
            self.w.refresh()
            self.assertEqual(scene.routes["left"][1], 5)
            self.assertIs(scene.parts["点云"], cloud)
        self.app.processEvents()
        self.assertFalse(scene.routes)

    def test_late_projection_cannot_replace_a_new_path_or_revive_a_finished_arm(self):
        display = self.station()
        scene = self.w.perception.scene
        scene.setUpdatesEnabled(False)
        old = np.zeros((5, 6))
        latest = old + 0.2
        release, entered = Event(), Event()
        project = display.tcp_path

        def slow(arm, rows):
            if rows is old:
                entered.set()
                release.wait(2)
            return project(arm, rows)

        display.tcp_path = slow
        display.show("left", PlanView(self.frame, ("left",), paths={"left": old}))
        self.app.processEvents()
        self.assertTrue(entered.wait(1))
        first = self.w.route_draws["left"][1]
        display.show("left", PlanView(self.frame, ("left",), paths={"left": latest}))
        display.show("right", PlanView(self.frame, ("right",), paths={"right": latest}))
        self.app.processEvents()
        for _, future in self.w.route_draws.values():
            future.result(1)
        self.wait(10)
        np.testing.assert_allclose(scene.routes["left"][0], project("left", latest))
        right = scene.parts["right轨迹"]
        display.finish("left")
        release.set()
        first.result(1)
        self.wait(10)
        self.assertEqual(set(scene.routes), {"right"})
        self.assertIs(scene.parts["right轨迹"], right)
        self.w.switch(None, None)
        self.assertFalse(scene.routes)

    def test_arms_replan_and_return_to_live_without_mixing_exposures(self):
        display = self.station()
        panel = self.w.perception
        panel.source.setCurrentIndex(panel.source.findData("auto"))

        def request(seq, arm):
            packet = self.packet(seq=seq, age=2.0)
            f = replace(packet.scene, xyz=packet.scene.xyz + seq / 1000, raw=SimpleNamespace(rgb=packet.head))
            group = SimpleNamespace(owner="", size=0.010, centers=[0.505, 0.015, seq * 0.01])
            return PlanView(f, (arm,), (group,))

        def draw():
            self.w.refresh()
            self.w.looking[1].result(2)
            self.w.refresh()

        display.show("left", request(7, "left"))
        draw()
        self.assertEqual(panel.version.text(), "左臂规划快照")
        self.assertEqual(panel.packet.scene.seq, 7)
        before = panel.scene.cloud.copy()
        display.live = self.packet(seq=12)
        self.w.refresh()
        np.testing.assert_array_equal(panel.scene.cloud, before)
        self.assertEqual(panel.scene.centers[0, 2], 0.07)
        display.show("right", request(8, "right"))
        draw()
        self.assertEqual(panel.version.text(), "右臂规划快照")
        self.assertEqual(panel.packet.scene.seq, 8)
        panel.source.setCurrentIndex(2)
        draw()
        self.assertEqual(panel.packet.scene.seq, 7)
        display.show("left", request(9, "left"))
        draw()
        self.assertEqual(panel.packet.scene.seq, 9)
        self.assertEqual(panel.scene.centers[0, 2], 0.09)
        display.finish("left")
        display.finish("right")
        panel.source.setCurrentIndex(0)
        display.live = self.packet(seq=13)
        self.w.refresh()
        self.assertIs(panel.packet, display.live)
        self.assertFalse(len(panel.scene.centers))
        self.w.switch(None, None)
        self.assertFalse(len(panel.scene.cloud))

    def test_live_routes_stay_off_snapshots_and_rejected_plans_stay_out_of_live(self):
        display = self.station()
        panel = self.w.perception
        robot = SimpleNamespace(perception=display)
        req = SimpleNamespace(voxels=[])
        paths = {"left": np.zeros((4, 6))}
        args = self.frame.row, self.frame.world, ("left",), req, paths
        with self.assertRaisesRegex(ValueError, "未通过"), planning_view(robot, self.frame, "left"):
            show_request(*args)
            raise ValueError("未通过")
        self.assertFalse(display.routes())
        with planning_view(robot, self.frame, "left"):
            show_request(*args)
            display.show("right", PlanView(self.frame, ("right",)))
        self.assertIs(display.selection("auto"), display.selection("right"))
        display.live = self.packet(seq=12)
        self.w.refresh()
        self.w.route_draws["left"][1].result(2)
        self.w.show_routes()
        self.assertIn("left", panel.scene.routes)
        panel.source.setCurrentIndex(panel.source.findData("left"))
        self.w.refresh()
        self.w.looking[1].result(2)
        self.w.refresh()
        self.assertEqual(panel.packet.source, "plan")
        self.assertFalse(panel.scene.routes)
        panel.source.setCurrentIndex(panel.source.findData("live"))
        self.w.show_routes()
        self.assertFalse(panel.scene.routes)
        self.w.refresh()
        self.assertIs(panel.packet, display.live)
        self.assertIn("left", panel.scene.routes)
        display.reset()
        self.app.processEvents()
        self.assertFalse(panel.scene.routes)

    def test_candidates_and_late_corrections_cannot_replace_the_selected_request(self):
        display = self.station()
        robot = SimpleNamespace(perception=display)
        f = self.packet(seq=18).scene
        box = fixed_box("障碍", [0.425, 0.115, 0.205], [0.01] * 3)
        world = replace(f.world, fixtures=(box,))
        empty = SimpleNamespace(voxels=[])
        group = SimpleNamespace(owner="", size=0.01, centers=[0.425, 0.115, 0.205])
        request = SimpleNamespace(voxels=[group])
        with planning_view(robot, f, "left"):
            show_request(f.row, world, ("left",), request)
        first = display.selection("auto")
        show_request(f.row, f.world, ("left",), empty)
        self.assertIs(display.selection("auto"), first)
        with (
            self.assertRaisesRegex(ValueError, "太晚"),
            planning_view(robot, replace(f, seq=19), "left", on_success=True),
        ):
            show_request(f.row, world, ("left",), empty)
            raise ValueError("修正来得太晚")
        self.assertIs(display.selection("auto"), first)
        with planning_view(robot, replace(f, seq=20), "left", on_success=True):
            show_request(f.row, world, ("left",), empty)
            self.assertIs(display.selection("auto"), first)
        updated = display.selection("auto")
        self.assertEqual(updated.frame.seq, 20)
        self.w.perception.receive(display.render_plan(updated))
        self.assertFalse(len(self.w.perception.scene.centers))  # explicit empty request takes priority
        display.finish("left")
        self.assertIsNone(display.selection("auto"))
        self.assertIs(display.selection("left"), updated)

    def test_status_bar_shows_only_what_is_measured(self):
        from x1_rua.config import GRIPPER_FULL_OPEN
        from x1_rua.l0.teleop.ros_feedback import GripperFrame
        from x1_rua.status_bar import grip

        def state(name):
            self.w.show_status()
            return self.w.status.devices[name][1]

        def frames(ratio, effort):
            return tuple(GripperFrame(ratio * GRIPPER_FULL_OPEN, i, 0.0, effort) for i in range(3))

        self.assertEqual(grip(0.4, frames(0.4, -0.25))[1:3], ("66 mm", "持物"))
        self.assertEqual(grip(0.4, frames(0.4, -0.05))[2], "张开")
        self.assertEqual(grip(0.02, frames(0.02, -0.9))[2], "闭合")
        self.assertEqual(grip(1.0, frames(1.0, 0.0))[1:3], (">110 mm", "全开"))
        self.assertEqual((state("感知"), state("GLM")), ("等深度", "未配置"))
        self.device.cameras.rates = lambda: {"head": 28.6, "left_wrist": None}
        self.assertEqual((state("头部"), state("左腕")), ("29 fps", "无画面"))
        self.assertIn("头部  29 fps", self.w.status.toolTip())
        self.assertIn("超过 1 秒没有新画面", self.w.status.toolTip())
        self.w.refresh()
        self.w.pose.result(timeout=2)
        self.w.refresh()
        self.assertEqual(state("机器人"), "已连接")
        self.assertIsNotNone(self.w.status.grips["左爪"])
        with patch.object(self.device, "state", side_effect=RuntimeError("反馈过期")):
            self.w.pose = None
            self.w.refresh()
            self.assertIsInstance(self.w.pose.exception(timeout=2), RuntimeError)
            self.w.refresh()
            self.assertEqual(state("机器人"), "无反馈")
        self.assertIn("反馈过期", self.w.status.devices["机器人"][3])
        self.assertIn("反馈过期", self.w.status.toolTip())
        self.assertIsNone(self.w.status.grips["左爪"])
        self.w.switch(None, None)
        self.assertEqual((state("机器人"), state("头部")), ("未连接", "—"))

    def test_gripper_readings_are_independent_when_collapsed(self):
        from PyQt5.QtCore import QPoint, Qt
        from PyQt5.QtTest import QTest

        from x1_rua.config import GRIPPER_FULL_OPEN
        from x1_rua.status_bar import grip

        status = self.w.status
        frame = SimpleNamespace(position=0.4 * GRIPPER_FULL_OPEN, effort=-0.25)
        held = grip(0.4, [frame] * 3)
        status.show_state(status.devices, {"左爪": None, "右爪": held})
        self.assertIn("左爪  无反馈", status.toolTip())
        self.assertIn("右爪  66 mm · 持物", status.toolTip())
        QTest.mouseClick(status, Qt.LeftButton, pos=QPoint(status.width() - 12, 22))
        self.assertFalse(status.isChecked())
        self.assertEqual(status._held_label(), "右爪持物")
        status.show_state(status.devices, {"左爪": held, "右爪": grip(1.0)})
        self.assertFalse(status.isChecked())
        self.assertEqual(status._held_label(), "左爪持物")
        self.assertIn("右爪  >110 mm · 全开", status.toolTip())
        QTest.keyClick(status, Qt.Key_Space)
        self.assertTrue(status.isChecked())

    def test_interactive_scene_accepts_astar_route(self):
        route = replace(self.routes[0], via="astar")
        view = self.open_scene()
        view.receive((self.frame, (route,), "left", ""))
        self.assertIn("A* 绕行", view.detail.text())
        self.assertTrue(view.play.isEnabled())

    def test_preview_returns_without_waiting_for_a_fresh_frame(self):
        cams = object.__new__(RosCameras)
        cams.lock = Lock()
        cams.after_motion = time.monotonic()
        cams.buf = {"head": deque()}
        self.assertIsNone(cams.preview("head"))
        rgb = self.device.cameras.frames["head"].rgb
        cams.buf["head"].append(({"time": 1}, rgb, cams.after_motion - 0.01))
        self.assertIsNone(cams.preview("head"))
        cams.buf["head"].append(({"time": 2}, rgb, time.monotonic()))
        self.assertEqual(cams.preview("head").stamp, 2)
