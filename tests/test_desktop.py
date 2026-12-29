"""Native desktop smoke tests with local fixture records only."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class DesktopTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt5.QtTest import QTest

        from x1_rua.sim import desktop

        self.wait = QTest.qWait
        self.app = desktop.W.QApplication.instance() or desktop.W.QApplication([])
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(desktop, "OUTPUT", self.root))
        self.window = desktop.Window()
        self.window.show()
        self.addCleanup(self.window.close)
        self.session = self.root / "sample"
        self.log = self.session / "logs" / "test"

    def add(self, turn):
        directory = self.log / f"round_{turn:03d}"
        directory.mkdir(parents=True, exist_ok=True)
        record = {
            "tool": "python",
            "arguments": {"code": f"print({turn})"},
            "feedback": f"result {turn}",
            "status": "completed",
            "started": f"2026-12-19T10:00:{turn:02d}",
        }
        (directory / "execution.json").write_text(json.dumps(record))

    def test_complete_input_separates_archived_messages_in_request_order(self):
        from x1_rua.sim.desktop import input_text

        row = {"system": "# 原始系统正文", "input": "[Instruction]\n本轮指令", "tools": "[]"}
        text = input_text(row)
        self.assertEqual([line for line in text.splitlines() if line.startswith("━━ ")], [
            "━━ 系统提示词 · system ━━", "━━ 当轮消息 · user ━━", "━━ 工具定义 · tools ━━",
        ])
        for original in row.values():
            self.assertEqual(text.count(original), 1)
        self.assertEqual(input_text({}), "")

    def test_new_simulation_uses_station_api(self):
        from x1_rua.sim.desktop import W

        with patch.object(self.window, "start") as start:
            with patch.object(W.QDialog, "exec", return_value=W.QDialog.Rejected):
                self.window.new_simulation()
            start.assert_not_called()
            dialog = self.window.findChild(W.QDialog)
            layouts, = dialog.findChildren(W.QComboBox)
            self.assertEqual(layouts.currentData(), "bar")
            with patch.object(W.QDialog, "exec", return_value=W.QDialog.Accepted):
                self.window.new_simulation()
            start.assert_called_once_with(
                ["--glm", "--task", "cocktail", "--experiment", "station", "--video", "--layout", "bar"]
            )

    def open_live_session(self):
        w = self.window
        w.running = self.session
        self.addCleanup(setattr, w, "running", None)
        w.policy = "scripted"
        w.active_layout = "default"
        w.open(self.session)
        return w

    def test_streamed_code_updates_in_place_and_shows_actual_projections(self):
        self.add(1)
        folder = self.log / "round_002"
        folder.mkdir()
        parts = [
            {"type": "text", "text": "任务"},
            {"type": "text", "text": "[Task Memory]"},
            {"type": "text", "text": "\n\n[3D] XY"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
        ]
        request = {"messages": [{"content": "instructions"}, {"content": parts}]}
        (folder / "request.json").write_text(json.dumps(request))
        (folder / "progress.json").write_text(json.dumps({"tool": "python", "arguments": {"code": "x=1"}}))
        w = self.open_live_session()
        self.wait(40)
        first = w.chat.messages[1]
        live = w.chat.messages[2].blocks[0]
        self.assertEqual(live.toPlainText(), "x=1")
        self.assertIn("俯视 XY", w.note.text())
        self.assertEqual([p.name for p in w.shots], ["头部", "左腕", "右腕"])
        self.assertTrue(all(p.isVisible() for p in w.shots))
        self.assertFalse(w.tabs.isTabVisible(3))
        self.add(2)
        w.refresh()
        self.assertIs(w.chat.messages[1], first)
        self.assertIs(w.chat.messages[2].blocks[0], live)
        self.assertEqual(live.toPlainText(), "print(2)")

    def test_live_views_are_not_controlled_by_model_selection(self):
        from PyQt5.QtGui import QColor, QImage

        from x1_rua.sim.chat import clock

        self.add(1)
        folder = self.log / "round_001"
        parts = [
            {"type": "text", "text": "test"},
            {"type": "text", "text": "[Task Memory]"},
            {"type": "text", "text": "[Camera] head"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
        ]
        request = {"messages": [{"content": "test"}, {"content": parts}]}
        (folder / "request.json").write_text(json.dumps(request))
        cameras = self.session / "cameras"
        cameras.mkdir()

        def save(index, offset):
            image = QImage(96, 32, QImage.Format_RGB888)
            for x in range(96):
                for y in range(32):
                    image.setPixelColor(x, y, QColor(30 + (x // 32)*55 + offset, 80, 85))
            self.assertTrue(image.save(str(cameras / f"{index:08d}.jpg")))

        save(0, 0)
        w = self.open_live_session()
        w.read_preview()
        self.assertIn("1 张 · 头部", w.note.text())
        self.assertTrue(all(s.isVisible() and s.pix.width() == 32 for s in w.shots))
        colors = [s.pix.toImage().pixelColor(16, 16).red() for s in w.shots]
        self.assertEqual(len(set(colors)), 3)
        save(105, 45)
        w.read_preview()
        self.assertEqual(w.elapsed.text(), "00:02.1")
        self.assertEqual(clock(59.99), "01:00.0")
        self.assertEqual(w.camera_index, 105)
        self.assertGreater(w.shots[0].pix.toImage().pixelColor(16, 16).red(), colors[0])
        w.tabs.setCurrentIndex(1)
        self.assertEqual(w.camera_index, 105)
        w.sync_cameras(.5)
        self.assertEqual(w.camera_index, 0)
        self.assertEqual(w.shots[0].pix.toImage().pixelColor(16, 16).red(), colors[0])
        self.assertEqual(w.camera_title.text(), "相机回放")

    def test_new_turns_preserve_chat_position_and_old_widgets(self):
        for turn in range(1, 8):
            self.add(turn)
        w = self.open_live_session()
        self.wait(80)
        w.seek_round(0)
        first = w.chat.messages[1]
        self.assertIn("result 1", first.feedback.text())
        self.assertFalse(w.follow.isChecked())
        self.add(8)
        w.refresh()
        self.wait(60)
        self.assertEqual(len(w.chat.messages), 8)
        self.assertEqual(w.index, 0)
        self.assertEqual(w.chat.verticalScrollBar().value(), 0)
        self.assertIs(w.chat.messages[1], first)
        w.follow.click()
        self.wait(40)
        bar = w.chat.verticalScrollBar()
        self.assertEqual(w.index, 7)
        self.assertGreater(bar.maximum(), 0)
        self.assertEqual(bar.value(), bar.maximum())
        self.assertIs(w.chat.messages[1], first)

    def test_fused_map_aligns_to_round_and_keeps_the_conversation(self):
        import numpy as np

        self.add(1)
        self.add(2)
        maps = self.session / "map"
        maps.mkdir()
        plans = np.array([[0.1, 1, -1, -0.2, 0.1, 0], [0.2, 1, -1, -0.2, 0.1, 0]])
        for index in (0, 48, 60):
            np.savez(
                maps / f"{index:08d}.npz",
                frame=index,
                state=np.zeros(14),
                points=np.zeros((1, 3)),
                colors=np.zeros((1, 3), np.uint8),
                left=plans,
                right=plans,
                replay=False,
            )
        w = self.window
        w.open(self.session)
        first = w.chat.messages[1]
        w.seek_round(1)
        self.wait(60)
        canvas = w.map_view.canvas
        self.assertEqual(canvas.frame.seq, 48)
        self.assertEqual(list(w.projections), ["XY", "YZ", "ISO"])
        self.assertTrue(all(s.isVisible() and s.pix and not s.pix.isNull() for s in w.projections.values()))
        self.assertIn("0.96 s", w.projection_info.text())
        w.tabs.setCurrentIndex(1)
        self.assertTrue(all(s.isVisible() for s in w.projections.values()))
        self.assertIn("暂无输入图", w.note.text())
        self.assertIn("0.96 s", w.projection_info.text())
        for side in ("left", "right"):
            expected = [canvas.planner.fk(side, q)[:3, 3] for q in plans]
            np.testing.assert_allclose(canvas.paths[side], expected, atol=1e-8)
        w.map_view.set_layer("点云", False)
        self.assertTrue(canvas.layers["路径"])
        self.assertTrue(w.screen.isVisible())
        self.assertTrue(canvas.isVisible())
        self.assertIs(first, w.chat.messages[1])

    def test_playback_focus_does_not_move_scrolled_back_chat(self):
        for turn in range(1, 8):
            self.add(turn)
        w = self.window
        w.open(self.session)
        self.wait(80)
        w.chat.scroll_by_hand(None)
        w.on_time(6.1)
        self.assertEqual(w.index, 6)
        self.assertEqual(w.chat.verticalScrollBar().value(), 0)
        self.assertEqual(len(w.chat.messages), 7)
        w.follow.click()
        self.assertGreater(w.chat.verticalScrollBar().value(), 0)
        w.seek_round(0)
        self.assertEqual(w.chat.verticalScrollBar().value(), 0)
        self.assertEqual(w.chat.messages[7].blocks[0].toPlainText(), "print(7)")

    def test_shared_map_preserves_attachment_and_static_vessel(self):
        import numpy as np
        from scipy.spatial import cKDTree

        from x1_rua.l0.geometry import World
        from x1_rua.l1.tracking import SceneFrame
        from x1_rua.sim.map_data import save_scene
        from x1_rua.sim.map_view import read_frame

        local = np.eye(4)
        local[:3, 3] = [.135, 0, .015]
        size = (.072, .072, .215)
        empty = np.empty((0, 3))
        world = World(None, (), cKDTree(empty), {"left": ("O1", local, size)})
        items = {
            "O1": {"label": "雪克壶", "visible": False, "attached": "left",
                   "size": size, "center": (.62, .2, .25)},
            "O2": {"label": "透明塑料杯", "visible": True,
                   "size": (.068, .068, .112), "center": (.73, -.25, .18)},
        }
        scene = SceneFrame(7, 0., .5, np.zeros(14), empty, empty, items, world)
        save_scene(scene, self.root, 25, {})
        obj, _, _ = read_frame(self.root / "map/00000025.npz", None)
        self.assertEqual(obj.items["shaker"]["attached"], "left")
        np.testing.assert_array_equal(obj.world.held["left"][1], local)
        self.assertEqual([box.name for box in obj.world.objects], ["cup"])
