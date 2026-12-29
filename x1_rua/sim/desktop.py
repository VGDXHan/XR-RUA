"""Native X1 simulation workbench. No SDK, HTTP server or embedded browser."""

import argparse
import base64
import json
import sys
import time
from bisect import bisect_right
from datetime import datetime
from pathlib import Path

import cv2
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from ..config import CAMS, HZ, ROOT
from ..l1.views import render
from ..view_selection import PROJECTIONS
from .chat import Transcript, clock, label, layout
from .layouts import LAYOUTS, recorded_layout, resolve_layout
from .map_view import MapView
from .workbench import CAMERA, collect, read_json

OUTPUT = ROOT / "sim-output"
VIEW_TITLES = {"XY": "俯视 XY", "YZ": "正视 YZ", "ISO": "等轴测 ISO"}

STYLE = """
QWidget { color:#20383b; font:14px 'Noto Sans CJK SC'; }
QMainWindow, QWidget#root { background:#f1f5f4; }
QFrame#panel, QWidget#header, QFrame#message { background:#fff; border:1px solid #d9e4e1; border-radius:11px; }
QWidget#header { border-radius:0; border-width:0 0 1px 0; }
QWidget#paper { background:#f5f8f7; }
QFrame#message[current=true]{ border:1px solid #70b8a7; }
QLabel {background:transparent; border:none;}
QLabel#brand { background:#087663; color:white; font:bold 20px 'DejaVu Sans'; border-radius:6px; padding:5px 9px; }
QLabel#title {font-size:18px;font-weight:bold;}
QLabel#elapsed {color:#075e50;background:#e5f5ef;padding:4px 12px;border-radius:7px;font:bold 23px "DejaVu Sans Mono";}
QLabel#section {font-size:15px;font-weight:bold;}
QLabel#muted {color:#5d7274;font-size:12px;}
QLabel#turn {color:#096d5b;font-weight:bold;font-size:15px;}
QLabel#badge {background:#e3f5ee;color:#08715e;border-radius:6px;padding:5px 10px;font-weight:bold;}
QTextEdit#code,QPlainTextEdit {background:#f3f6fa;color:#183e65;font:13px 'DejaVu Sans Mono';border-radius:7px;padding:9px;}
QLabel#feedback {font-size:13px;color:#385654;padding:6px 2px;}
QLabel#error {font-size:13px;color:#a0361a;background:#fff1ea;border-radius:7px;padding:8px;}
QPushButton,QComboBox {background:white;border:1px solid #cbdad7;border-radius:7px;padding:5px 12px;min-height:22px;}
QPushButton:hover {background:#edf8f4;border-color:#76baa9;}
QPushButton:disabled {color:#91a6a2;}
QPushButton#primary,QPushButton:checked {background:#087663;border:1px solid #087663;color:white;}
QPushButton#link{font-size:12px;color:#087663;border:none;padding:1px 5px;}
QListWidget {border:none;background:white;outline:none;}
QListWidget::item {padding:8px 9px;border-radius:7px;margin:2px 0;}
QListWidget::item:hover {background:#f1f7f5;}
QListWidget::item:selected {background:#def4ec;color:#006c58;}
QTabWidget::pane {border:none;border-top:1px solid #dce5e3;}
QTabBar::tab {padding:10px 12px;border-bottom:2px solid transparent;color:#536b6a;}
QTabBar::tab:selected {color:#087663;border-bottom-color:#087663;}
QScrollBar:vertical {background:#eff4f3;width:9px;}
QScrollBar::handle:vertical {background:#b5c7c4;min-height:32px;border-radius:4px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QSlider::groove:horizontal {height:5px;background:#dce8e4;border-radius:2px;}
QSlider::sub-page:horizontal{background:#087663;}
QSlider::handle:horizontal{width:13px;margin:-4px 0;border-radius:6px;background:#087663;}
QSplitter::handle {background:transparent;}
"""


def input_text(row):
    # The separators belong to the viewer. Replays keep the archived messages intact.
    parts = (("系统提示词 · system", "system"), ("当轮消息 · user", "input"), ("工具定义 · tools", "tools"))
    return "\n\n".join(f"━━ {title} ━━\n\n{row[key]}" for title, key in parts if row.get(key))


class InputHeadings(G.QSyntaxHighlighter):
    def highlightBlock(self, text):
        if text.startswith(("━━ ", "# ", "## ", "### ")):
            fmt = G.QTextCharFormat()
            fmt.setForeground(G.QColor("#075e50" if text.startswith("━━ ") else "#185c86"))
            fmt.setFontWeight(G.QFont.Bold)
            if text.startswith("━━ "):
                fmt.setBackground(G.QColor("#d8eee9"))
            self.setFormat(0, len(text), fmt)


class Picture(W.QWidget):
    changed = C.pyqtSignal(object)

    def __init__(self, large=False, *, projection=False):
        super().__init__()
        self.large = large
        self.projection = projection
        self.pix = None
        self.name = ""
        self.setMinimumSize(195 if large else 85, 128 if large else 65)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        if not large:
            self.setCursor(Qt.PointingHandCursor)

    def show_image(self, pix, name=""):
        self.pix, self.name = pix, name
        self.changed.emit(pix)
        self.update()

    def paintEvent(self, event):
        painter = G.QPainter(self)
        painter.setRenderHints(
            G.QPainter.Antialiasing | G.QPainter.SmoothPixmapTransform
        )
        mask = G.QPainterPath()
        mask.addRoundedRect(C.QRectF(self.rect()), 8, 8)
        painter.setClipPath(mask)
        if self.pix is None or self.pix.isNull():
            painter.fillRect(self.rect(), G.QColor("#eef3f2"))
            painter.drawText(self.rect(), Qt.AlignCenter, self.name or "等待画面")
            return
        painter.fillRect(self.rect(), G.QColor("#f7fafc" if self.projection else "#172429"))
        size = self.pix.size().scaled(self.size(), Qt.KeepAspectRatio)
        target = C.QRect(C.QPoint(), size)
        target.moveCenter(self.rect().center())
        painter.drawPixmap(target, self.pix)
        if self.name:
            painter.setPen(Qt.NoPen)
            painter.setBrush(G.QColor(14, 33, 38, 205))
            width = painter.fontMetrics().horizontalAdvance(self.name) + 16
            pill = C.QRect(8, 8, max(52, width), 25)
            painter.drawRoundedRect(pill, 5, 5)
            painter.setPen(Qt.white)
            painter.drawText(pill, Qt.AlignCenter, self.name)

    def mousePressEvent(self, event):
        if self.large or not self.pix:
            return
        dialog = W.QDialog(self)
        dialog.setWindowTitle(("三维状态 · " if self.projection else "相机画面 · ") + self.name)
        picture = Picture(large=True)
        picture.show_image(self.pix)
        self.changed.connect(picture.show_image)
        layout(dialog, margin=10).addWidget(picture)
        dialog.resize(960, 560)
        dialog.exec()
        self.changed.disconnect(picture.show_image)
        dialog.deleteLater()


class Playback(W.QWidget):
    def __init__(self, on_time):
        super().__init__()
        self.on_time = on_time
        self.capture = None
        self.timer = C.QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.play = W.QPushButton("播放")
        self.play.clicked.connect(self.toggle)
        self.seek = W.QSlider(Qt.Horizontal)
        self.seek.sliderPressed.connect(self.pause)
        self.seek.sliderMoved.connect(self.jump)
        self.seek.actionTriggered.connect(self.seek_action)
        self.time = label(role="muted")
        self.speed = W.QComboBox()
        self.speed.addItems(["0.5×", "1×", "1.5×", "2×"])
        self.speed.setCurrentIndex(1)
        self.speed.currentIndexChanged.connect(self.change_rate)
        row = layout(self, row=True)
        for widget in (self.play, self.seek, self.time, self.speed):
            row.addWidget(widget, 1 if widget is self.seek else 0)
        self.frame = 0
        self.preview_stamp = None
        self.setVisible(False)

    def reset(self):
        self.pause()
        if self.capture is not None:
            self.capture.release()
        self.capture = None
        self.preview_stamp = None
        self.setVisible(False)

    def load(self, file, canvas):
        self.reset()
        capture = cv2.VideoCapture(str(file))
        if not capture.isOpened():
            capture.release()
            return False
        self.capture = capture
        self.canvas = canvas
        self.fps = capture.get(cv2.CAP_PROP_FPS) or 25
        self.total = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        self.seek.setRange(0, self.total - 1)
        self.setVisible(True)
        self.frame = -1
        self.draw(0)
        return True

    def draw(self, frame):
        if self.capture is None:
            return
        frame = min(self.total - 1, max(0, frame))
        if frame != self.frame:
            if frame != self.frame + 1:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, bgr = self.capture.read()
            if not ok:
                self.pause()
                return
            self.frame = frame
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            im = G.QImage(rgb.data, w, h, rgb.strides[0], G.QImage.Format_RGB888)
            self.canvas.show_image(G.QPixmap.fromImage(im))
        self.seek.setValue(frame)
        self.time.setText(f"{clock(frame / self.fps)} / {clock(self.total / self.fps)}")

    def seek_action(self, action):
        if action != W.QAbstractSlider.SliderMove:
            self.jump(self.seek.sliderPosition())

    def jump(self, frame):
        self.pause()
        self.draw(frame)
        self.on_time(self.frame / self.fps)

    def pause(self):
        self.timer.stop()
        self.play.setText("播放")

    def change_rate(self):
        if self.timer.isActive():
            self.pause()
            self.toggle()

    def toggle(self):
        if self.timer.isActive():
            self.pause()
        elif self.capture:
            if self.frame >= self.total - 1:
                self.jump(0)
            self.start = time.monotonic()
            self.origin = self.frame
            self.timer.start(16)
            self.play.setText("暂停")

    def tick(self):
        speed = float(self.speed.currentText()[:-1])
        frame = self.origin + int((time.monotonic() - self.start) * self.fps * speed)
        if frame == self.frame:
            return
        self.draw(frame)
        self.on_time(self.frame / self.fps)
        if frame >= self.total - 1:
            self.pause()


class ScenePair(W.QSplitter):
    """Keep both views visible even when the user resizes the chat pane."""

    def __init__(self, camera, canvas):
        super().__init__(Qt.Horizontal)
        self.setHandleWidth(8)
        self.setChildrenCollapsible(False)
        self.addWidget(camera)
        self.addWidget(canvas)
        self.setSizes([500, 500])

    def resizeEvent(self, event):
        super().resizeEvent(event)
        stacked = self.width() < 720 and self.height() >= 326
        orientation = Qt.Vertical if stacked else Qt.Horizontal
        if self.orientation() != orientation:
            self.setOrientation(orientation)
            self.setSizes([500, 500])


class Window(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("X1 RUA · Agent 仿真工作台")
        screen = W.QApplication.primaryScreen().availableGeometry()
        self.resize(
            min(2050, int(screen.width() * 0.94)), min(1130, int(screen.height() * 0.9))
        )
        self.setMinimumSize(1024, 670)
        self.directory = None
        self.running = None
        self.data = {"rounds": []}
        self.index = -1
        self.previews = {}
        self.child = C.QProcess(self)
        self.child.setProcessChannelMode(C.QProcess.MergedChannels)
        self.child.setWorkingDirectory(str(ROOT))
        self.child.readyReadStandardOutput.connect(self.log_child)
        self.child.finished.connect(self.completed)
        self.child.errorOccurred.connect(self.process_error)
        self.tail = ""
        root = W.QWidget(objectName="root")
        self.setCentralWidget(root)
        window = layout(root, space=0)
        header = W.QWidget(objectName="header")
        top = layout(header, row=True, margin=14, space=14)
        top.addWidget(label("X1", "brand"))
        top.addWidget(label("Agent 仿真工作台", "title"))
        self.badge = label("待机", "badge")
        top.addWidget(self.badge)
        top.addStretch()
        top.addWidget(label("运行时长", "section"))
        self.elapsed = label(clock(0), "elapsed")
        top.addWidget(self.elapsed)
        top.addStretch()
        self.history = W.QComboBox()
        self.history.setMinimumWidth(285)
        self.history.setSizeAdjustPolicy(
            W.QComboBox.AdjustToMinimumContentsLengthWithIcon
        )
        self.history.activated.connect(self.choose)
        top.addWidget(label("运行记录", "muted"))
        top.addWidget(self.history)
        self.create = W.QPushButton("新建仿真", objectName="primary")
        self.create.clicked.connect(self.new_simulation)
        top.addWidget(self.create)
        window.addWidget(header)
        self.instruction = label("选择历史记录或新建仿真")
        self.instruction.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        subtitle = layout(row=True)
        subtitle.setContentsMargins(20, 12, 20, 12)
        subtitle.addWidget(label("任务", "muted"))
        subtitle.addWidget(self.instruction, 1)
        self.grasp_button = W.QPushButton("抓取规划")
        self.grasp_button.setVisible(False)
        self.grasp_button.clicked.connect(self.show_grasp_plan)
        subtitle.addWidget(self.grasp_button)
        self.summary = label("", "muted")
        subtitle.addWidget(self.summary)
        window.addLayout(subtitle)
        body = layout(margin=14)
        body.setContentsMargins(16, 0, 16, 16)
        window.addLayout(body, 1)
        split = W.QSplitter()
        split.setHandleWidth(12)
        split.setChildrenCollapsible(False)
        body.addWidget(split)

        left = W.QFrame(objectName="panel")
        left.setMinimumWidth(165)
        nav = layout(left, margin=12)
        nav.addWidget(label("决策轮次", "section"))
        self.rounds = W.QListWidget()
        self.rounds.itemClicked.connect(self.select)
        self.rounds.itemActivated.connect(self.select)
        nav.addWidget(self.rounds)
        self.prev = W.QPushButton("上一轮")
        self.next = W.QPushButton("下一轮")
        self.prev.clicked.connect(lambda: self.seek_round(self.index - 1))
        self.next.clicked.connect(lambda: self.seek_round(self.index + 1))
        buttons = layout(row=True)
        buttons.addWidget(self.prev)
        buttons.addWidget(self.next)
        nav.addLayout(buttons)
        split.addWidget(left)

        middle = W.QWidget()
        center = layout(middle, space=8)
        scene = W.QFrame(objectName="panel")
        panel = layout(scene, margin=10, space=6)
        bar = layout(row=True)
        self.scene_title = label("仿真画面", "section")
        self.model = label("", "muted")
        bar.addWidget(self.scene_title)
        bar.addWidget(label("＋  感知与规划", "section"))
        bar.addStretch()
        bar.addWidget(self.model)
        panel.addLayout(bar)
        self.screen = Picture(large=True)
        self.map_view = MapView()
        self.views = ScenePair(self.screen, self.map_view.canvas)
        panel.addWidget(self.views, 5)
        panel.addWidget(self.map_view)
        # These views track the map clock, independent of the images requested by the agent.
        self.projection_source = None
        self.projection_info = label("等待感知地图", "muted")
        header_3d = layout(row=True)
        header_3d.addWidget(label("三维状态", "section"))
        header_3d.addStretch()
        header_3d.addWidget(self.projection_info)
        panel.addLayout(header_3d)
        strip = layout(row=True, space=6)
        self.projections = {}
        for name in PROJECTIONS:
            shot = Picture(projection=True)
            shot.show_image(None, VIEW_TITLES[name])
            self.projections[name] = shot
            strip.addWidget(shot, 1)
        panel.addLayout(strip, 4)
        self.player = Playback(self.on_time)
        panel.addWidget(self.player)
        center.addWidget(scene, 3)
        inputs = W.QFrame(objectName="panel")
        pictures = layout(inputs, margin=10, space=6)
        sources = layout(row=True)
        self.camera_title = label("实时相机", "section")
        self.camera_time = label("", "muted")
        sources.addWidget(self.camera_title)
        sources.addWidget(self.camera_time)
        sources.addStretch()
        sources.addWidget(label("点击放大", "muted"))
        pictures.addLayout(sources)
        row = layout(row=True)
        self.shots = [Picture() for _ in CAMS]
        for shot in self.shots:
            row.addWidget(shot, 1)
        pictures.addLayout(row, 1)
        self.note = label("", "muted")
        self.note.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        pictures.addWidget(self.note)
        center.addWidget(inputs, 1)
        split.addWidget(middle)

        right = W.QFrame(objectName="panel")
        right.setMinimumWidth(370)
        right_layout = layout(right, margin=10, space=4)
        bar = layout(row=True)
        self.current = label("决策记录", "section")
        bar.addWidget(self.current)
        bar.addStretch()
        self.follow = W.QPushButton("跟随最新")
        self.follow.setCheckable(True)
        self.follow.clicked.connect(self.resume)
        bar.addWidget(self.follow)
        right_layout.addLayout(bar)
        self.tabs = W.QTabWidget()
        self.chat = Transcript()
        self.chat.manual.connect(self.stop_follow)
        self.tabs.addTab(self.chat, "模型输出")
        self.details = []
        for title in ("完整输入", "执行明细", "提前请求"):
            view = W.QPlainTextEdit(readOnly=True)
            view.setLineWrapMode(W.QPlainTextEdit.WidgetWidth)
            self.tabs.addTab(view, title)
            self.details.append(view)
        self.input_headings = InputHeadings(self.details[0].document())
        self.tabs.currentChanged.connect(self.show_shots)
        right_layout.addWidget(self.tabs, 1)
        split.addWidget(right)
        split.setSizes([190, 900, 470])
        self.poll = C.QTimer(self)
        self.poll.timeout.connect(self.refresh)
        self.frames = C.QTimer(self)
        self.frames.timeout.connect(self.read_preview)
        self.builder = C.QProcess(self)
        self.builder.setWorkingDirectory(str(ROOT))
        self.builder.finished.connect(self.map_ready)
        self.building = None
        self.map_timer = C.QTimer(self)
        self.map_timer.timeout.connect(self.sync_map)
        self.populate()

    def load_map(self):
        self.map_timer.stop()
        if not self.directory:
            return
        self.sync_map()
        if self.directory == self.running:
            self.map_timer.start(200)
        elif (
            self.map_view.loaded is None
            or self.camera_index is None
            or (self.directory / "cameras/.rebuilding").exists()
            or (self.directory / "map/.rebuilding").exists()
        ):
            if not (self.directory / "trajectory.npz").is_file():
                self.map_view.info.setText("此记录未保存地图或轨迹")
            elif self.building is None:
                self.building = self.directory
                self.map_view.info.setText("正在重建相机与点云…")
                self.builder.start(
                    str(ROOT / "sim.sh"),
                    ["--python", "-m", "x1_rua.sim.map_data", str(self.directory)],
                )
                self.map_timer.start(300)

    def map_ready(self, code):
        built, self.building = self.building, None
        if self.directory != self.running:
            self.map_timer.stop()
        if self.directory == built and code:
            self.map_view.info.setText("历史地图重建失败")
        elif self.directory == built:
            self.sync_map()
        elif self.directory is not None:
            self.load_map()

    def sync_map(self):
        if self.running == self.directory:
            seconds = None
        elif self.player.capture:
            seconds = self.player.frame / self.player.fps
        elif self.index >= 0:
            seconds = self.data["rounds"][self.index]["start"]
        else:
            seconds = 0
        if seconds is not None:
            self.sync_cameras(seconds)
        self.map_view.seek(seconds)
        canvas = self.map_view.canvas
        frame = canvas.frame
        if frame is None or self.projection_source == self.map_view.loaded:
            return
        for name, shot in self.projections.items():
            rgb = render(frame, canvas.planner.kin, name, heading=False)
            height, width = rgb.shape[:2]
            image = G.QImage(rgb.data, width, height, rgb.strides[0], G.QImage.Format_RGB888)
            shot.show_image(G.QPixmap.fromImage(image), VIEW_TITLES[name])
        self.projection_source = self.map_view.loaded
        self.projection_info.setText(f"随地图更新   ·   {frame.stamp:.2f} s   ·   每格 0.1 m")

    def populate(self):
        choices = [
            p
            for p in OUTPUT.iterdir()
            if p.is_dir() and not p.is_symlink() and (p / "logs").is_dir()
        ]
        self.history.clear()
        for folder in sorted(choices, key=lambda p: p.stat().st_mtime_ns, reverse=True):
            self.history.addItem(folder.name, folder)

    def choose(self, index):
        self.open(self.history.itemData(index))

    def open(self, directory):
        if not directory or directory == self.directory:
            return
        self.directory = directory
        self.camera_index = self.camera_revision = None
        self.camera_indices = []
        self.camera_title.setText("实时相机" if self.running == directory else "相机回放")
        self.camera_time.setText("")
        self.elapsed.setText(clock(0))
        for cam, shot in zip(CAMS, self.shots, strict=True):
            shot.show_image(None, CAMERA[cam])
        self.map_view.open(directory)
        self.projection_source = None
        for name, shot in self.projections.items():
            shot.show_image(None, VIEW_TITLES[name])
        self.projection_info.setText("等待感知地图")
        row = self.history.findText(directory.name)
        if row < 0:
            self.history.insertItem(0, directory.name, directory)
            row = 0
        self.history.setCurrentIndex(row)
        self.player.reset()
        self.scene_title.setText(
            "实时仿真" if self.running == directory else "输入预览"
        )
        self.screen.show_image(None, "等待仿真画面")
        self.rounds.clear()
        self.previews = {}
        self.index = -1
        self.data = {"rounds": []}
        # A different session has a different conversation. Round changes never replace this widget.
        old = self.chat
        self.tabs.removeTab(0)
        self.chat = Transcript()
        self.chat.manual.connect(self.stop_follow)
        self.tabs.insertTab(0, self.chat, "模型输出")
        self.tabs.setCurrentIndex(0)
        old.deleteLater()
        for view in self.details:
            view.clear()
        self.follow.setText("跟随最新" if self.running == directory else "跟随播放")
        self.follow.setChecked(True)
        self.chat.pinned = self.running == directory
        self.poll.stop()
        self.frames.stop()
        self.refresh()
        if self.running == directory:
            self.poll.start(300)
            self.frames.start(85)
        else:
            self.attach_video()
        self.load_map()

    def attach_video(self):
        video = self.directory / "cocktail.mp4"
        if (
            video.is_file()
            and not video.is_symlink()
            and self.player.load(video, self.screen)
        ):
            self.scene_title.setText("仿真回放")
        else:
            self.read_preview()

    def sync_cameras(self, seconds=None):
        folder = self.directory / "cameras"
        try:
            if folder.is_symlink() or not folder.is_dir():
                return
            revision = folder.stat().st_mtime_ns
            if self.camera_revision != revision:
                self.camera_indices = sorted(
                    int(p.stem) for p in folder.glob("*.jpg")
                    if p.stem.isdigit() and not p.is_symlink()
                )
                self.camera_revision = revision
            if not self.camera_indices:
                return
            frames = self.camera_indices
            slot = -1 if seconds is None else max(0, bisect_right(frames, round(seconds * HZ)) - 1)
            index = frames[slot]
            if index == self.camera_index:
                return
            path = folder / f"{index:08d}.jpg"
            if path.is_symlink():
                return
            strip = G.QImage.fromData(path.read_bytes())
        except OSError:
            return
        if strip.isNull() or strip.width() % len(CAMS):
            return
        width = strip.width() // len(CAMS)
        for i, (name, shot) in enumerate(zip(CAMS, self.shots, strict=True)):
            pix = G.QPixmap.fromImage(strip.copy(i * width, 0, width, strip.height()))
            shot.show_image(pix, CAMERA[name])
        self.camera_index = index
        self.camera_title.setText("实时相机" if seconds is None else "相机回放")
        self.camera_time.setText(f"{index/HZ:.2f} s")
        if seconds is None and not self.data.get("elapsed"):
            self.elapsed.setText(clock(index / HZ))

    def read_preview(self):
        if self.running == self.directory:
            self.sync_cameras()
        path = self.directory / "preview.jpg"
        try:
            stamp = path.stat().st_mtime_ns
            if self.player.preview_stamp != stamp and not path.is_symlink():
                pix = G.QPixmap.fromImage(G.QImage.fromData(path.read_bytes()))
                if not pix.isNull():
                    self.screen.show_image(pix)
                    self.player.preview_stamp = stamp
        except OSError:
            pass

    def show_grasp_plan(self):
        plan = self.map_view.canvas.grasp_plan
        dialog = W.QDialog(self)
        dialog.setWindowTitle("双臂抓取规划")
        body = layout(dialog, margin=16, space=10)
        text = W.QPlainTextEdit()
        text.setReadOnly(True)
        lines = [
            "夹持后任务预演" if plan.get("phase") == "held" else
            f"完整预检通过 {plan['feasible']} / {plan['tested']} 组   ·   搜索 {plan.get('elapsed_s', 0):.2f} 秒",
            "三维图中虚线表示进爪方向，实线表示夹爪姿态。",
        ]
        for arm, name in (("left", "左手 · 雪克壶"), ("right", "右手 · 杯")):
            if arm in plan.get("poses", {}):
                x, y, z, pitch, yaw, roll = plan["poses"][arm]
                entry = "  ".join(f"{v * 1000:.1f}" for v in plan["entries"][arm])
                lines.extend(
                    [
                        "",
                        name,
                        f"预抓取 XYZ   {entry} mm",
                        f"抓取 XYZ   {x * 1000:.1f}  {y * 1000:.1f}  {z * 1000:.1f} mm",
                        f"俯仰 {pitch:.2f}°    偏航 {yaw:.2f}°    滚转 {roll:.2f}°",
                    ]
                )
        if plan.get("durations"):
            lines.extend(
                [
                    "",
                    f"摇酒横移 {plan.get('lateral_mm', '未确认')} mm    轨迹代价 {plan['score']}",
                    "各段运动预估（秒）",
                    "  ".join(f"{k} {v:g}" for k, v in plan["durations"].items() if v),
                ]
            )
        if plan.get("rejected"):
            lines.extend(["", "淘汰阶段、次数与原因示例"])
            for stage, reason in plan["rejected"].items():
                lines.append(f"{stage} ×{reason['count']}    {reason['example']}")
        for key in ("error", "recheck_error"):
            if key in plan:
                lines.extend(["", plan[key]])
        text.setPlainText("\n".join(lines))
        body.addWidget(text)
        dialog.resize(660, 510)
        dialog.exec()
        dialog.deleteLater()

    def refresh(self):
        live = self.running == self.directory
        data = collect(self.directory, policy=self.policy if live else "", live=live)
        rows = data["rounds"]
        grasp_plan = data.get("grasp_plan", {})
        self.grasp_button.setVisible(bool(grasp_plan))
        if grasp_plan != self.map_view.canvas.grasp_plan:
            self.map_view.canvas.grasp_plan = grasp_plan
            self.map_view.canvas.update()
        self.badge.setText(
            "运行中"
            if data["live"]
            else "验收通过"
            if data["result"]
            else "未通过"
            if data["result"] is False
            else "历史记录"
        )
        self.model.setText(
            "离线脚本" if data["policy"] == "scripted" else (data["policy"] or "")
        )
        report = read_json(self.directory / "report.json")
        preset = self.active_layout if live else recorded_layout(report, self.directory)
        try:
            title = resolve_layout(preset, replay=not live).title if data["task"] == "cocktail" and preset else ""
            if title and report and not report.get("obstacle_style") and preset not in ("default", "offset"):
                title = f"历史挡块 · {preset}"
        except ValueError:
            title = ""
        self.summary.setText(f"{title}   {len(rows)} 轮")
        if data.get("elapsed") is not None:
            self.elapsed.setText(clock(data["elapsed"]))
        self.instruction.setText(
            (
                rows[0]["input"].split("\n\n")[0].removeprefix("[Instruction]\n")
                if rows
                else ""
            )
            or "等待任务输入…"
        )
        if not rows:
            if not self.data["rounds"]:
                self.current.setText("等待模型决策")
                self.scene_title.setText("实时仿真" if live else "输入预览")
                self.note.setText("等待模型输入")
            return
        previous = self.data["rounds"]
        self.data = data
        self.chat.sync(rows)
        for i, item in enumerate(rows):
            if i == self.rounds.count():
                self.rounds.addItem(W.QListWidgetItem())
            text = (
                f"{item['turn']:02}   {item['title']}\n        {clock(item['start'])}"
            )
            if self.rounds.item(i).text() != text:
                self.rounds.item(i).setText(text)
        target = (
            len(rows) - 1 if self.follow.isChecked() and live else max(0, self.index)
        )
        if (
            target != self.index
            or target >= len(previous)
            or previous[target] != rows[target]
        ):
            self.highlight(target)
        if self.follow.isChecked() and live:
            self.chat.pin()

    def highlight(self, i, jump=False):
        rows = self.data["rounds"]
        if not 0 <= i < len(rows):
            return
        self.index = i
        row = rows[i]
        self.current.setText(f"第 {row['turn']} 轮 · {row['title']}")
        self.rounds.setCurrentRow(i)
        self.prev.setEnabled(i > 0)
        self.next.setEnabled(i + 1 < len(rows))
        self.chat.focus_turn(row["turn"], jump=jump)
        self.map_view.feedback(row)
        self.sync_map()
        ahead = row.get("ahead")
        if not ahead and self.tabs.currentIndex() == 3:
            self.tabs.setCurrentIndex(0)
        self.tabs.setTabVisible(3, bool(ahead))
        full_input = input_text(row)
        if self.details[0].toPlainText() != full_input:
            self.details[0].setPlainText(full_input)
        self.details[1].setPlainText(
            json.dumps(
                {
                    k: row[k]
                    for k in ("status", "actions", "statements", "feedback", "error", "next_views")
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        self.details[2].setPlainText(
            ""
            if not ahead
            else "\n\n".join(
                [ahead["status"], *(b["body"] for b in ahead["output"]), input_text(ahead)]
            )
        )
        self.show_shots()

    def preview_pixmap(self, item):
        uri = self.data["images"][item["key"]]
        if uri not in self.previews:
            pix = G.QPixmap()
            pix.loadFromData(base64.b64decode(uri.split(",", 1)[1]))
            self.previews[uri] = pix
        return self.previews[uri]

    def show_shots(self):
        if self.index < 0:
            return
        row = self.data["rounds"][self.index]
        if self.tabs.currentIndex() == 3 and row.get("ahead"):
            row = row["ahead"]
        images = row["images"]
        sent = {im["view"]: im for im in images if im.get("view")}
        if self.map_view.canvas.frame is None:
            for name, shot in self.projections.items():
                pix = self.preview_pixmap(sent[name]) if name in sent else None
                shot.show_image(pix, VIEW_TITLES[name])
            self.projection_info.setText("本轮归档投影" if sent else "等待感知地图")
        names = [("起点 " if im["initial"] else "") + im["label"] for im in images]
        turn = row.get("turn", self.index + 1)
        title = f"第 {turn} 轮" if "turn" in row else f"第 {turn} 轮的提前请求"
        text = f"{title}模型输入 · {len(names)} 张 · " + "、".join(names) if names else f"{title} · 暂无输入图"
        self.note.setText(text)
        self.note.setToolTip(text)
        if self.running != self.directory and self.camera_index is None and not self.player.capture:
            # Legacy still-image sessions have neither a timeline nor a camera recording.
            self.camera_title.setText("归档相机")
            saved = {im["camera"]: im for im in images if im.get("camera")}
            for cam, shot in zip(CAMS, self.shots, strict=True):
                shot.show_image(self.preview_pixmap(saved[cam]) if cam in saved else None, CAMERA[cam])
            if not (self.directory / "preview.jpg").exists():
                self.scene_title.setText("输入预览")
                self.screen.show_image(self.preview_pixmap(images[0]) if images else None)

    def select(self, item):
        self.seek_round(self.rounds.row(item))

    def stop_follow(self):
        self.follow.setChecked(False)
        self.chat.pinned = False

    def resume(self):
        if self.follow.isChecked() and self.data["rounds"]:
            if self.running != self.directory:
                self.highlight(self.index, jump=True)
                return
            self.chat.pinned = True
            self.highlight(len(self.data["rounds"]) - 1)
            self.chat.pin()
        else:
            self.stop_follow()

    def seek_round(self, i):
        if not 0 <= i < len(self.data["rounds"]):
            return
        if self.running == self.directory:
            self.stop_follow()
        if self.player.capture:
            self.player.pause()
            self.player.draw(round(self.data["rounds"][i]["start"] * self.player.fps))
        self.highlight(i, jump=True)

    def on_time(self, seconds):
        self.sync_map()
        i = max(
            (n for n, row in enumerate(self.data["rounds"]) if row["start"] <= seconds),
            default=0,
        )
        if i != self.index:
            self.highlight(i, jump=self.follow.isChecked())

    def new_simulation(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("新建仿真")
        body = layout(dialog, margin=18, space=12)
        body.addWidget(label("三维工位 · 摇酒倒酒 · GLM-5.3-Flash", "section"))
        choices = W.QComboBox()
        for rank, (key, preset) in enumerate(LAYOUTS.items(), start=1):
            choices.addItem(f"{rank:02d}  {preset.title}", key)
        choices.addItem("随机酒具 · 难度随种子变化", "random")
        choices.setCurrentIndex(choices.findData("bar"))
        body.addWidget(label("桌面场景（由易到难）"))
        body.addWidget(choices)
        seed = W.QSpinBox()
        seed.setPrefix("随机种子   ")
        seed.setRange(0, 999999999)
        seed.hide()
        choices.currentIndexChanged.connect(lambda: seed.setVisible(choices.currentData() == "random"))
        body.addWidget(seed)
        body.addWidget(label("仿真画面和反馈将发给智谱，按用量计费。", "muted"))
        buttons = layout(row=True)
        buttons.addStretch()
        cancel = W.QPushButton("取消")
        start = W.QPushButton("开始仿真", objectName="primary")
        cancel.clicked.connect(dialog.reject)
        start.clicked.connect(dialog.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(start)
        body.addLayout(buttons)
        if dialog.exec() == W.QDialog.Accepted:
            name = choices.currentData()
            if name == "random":
                name = f"random-{seed.value()}"
            self.start(["--glm", "--task", "cocktail", "--experiment", "station", "--video", "--layout", name])

    def start(self, args):
        if self.running is not None:
            return
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument("--output", type=Path)
        opts, args = parser.parse_known_args(args)
        self.policy = "glm-5.3-flash" if "--glm" in args else "scripted"
        path = (
            opts.output
            or OUTPUT / datetime.now().strftime(self.policy + "-%Y%m%d-%H%M%S-%f")
        ).resolve()
        if not path.is_relative_to(ROOT) or (
            path.exists() and (not path.is_dir() or any(path.iterdir()))
        ):
            W.QMessageBox.warning(self, "无法启动", "请选择 RUA 项目内的空输出目录。")
            return
        self.active_layout = args[args.index("--layout") + 1] if "--layout" in args else (
            "single" if "--obstacles" in args else "default"
        )
        self.running = path
        self.tail = ""
        self.create.setEnabled(False)
        self.open(path)
        self.child.start(
            str(ROOT / "sim.sh"), [*args, "--preview-frames", "--output", str(path)]
        )

    def log_child(self):
        text = bytes(self.child.readAllStandardOutput()).decode("utf-8", "replace")
        self.tail = (self.tail + text)[-3000:]
        print(text, end="", flush=True)

    def process_error(self, error):
        if error == C.QProcess.FailedToStart:
            self.tail = self.child.errorString()
            self.completed(-1)

    def completed(self, code):
        self.log_child()
        directory, self.running = self.running, None
        self.create.setEnabled(True)
        self.frames.stop()
        self.poll.stop()
        if self.directory == directory:
            self.camera_title.setText("相机回放")
            followed = self.follow.isChecked()
            self.refresh()
            self.attach_video()
            self.chat.pinned = False
            self.follow.setText("跟随播放")
            if followed and self.data["rounds"]:
                self.highlight(len(self.data["rounds"]) - 1, jump=True)
            if self.player.capture and self.index >= 0:
                self.player.draw(
                    round(self.data["rounds"][self.index]["start"] * self.player.fps)
                )
            self.load_map()
        if code and not read_json(directory / "report.json"):
            W.QMessageBox.warning(self, "仿真未完成", self.tail[-800:])

    def closeEvent(self, event):
        if self.running:
            if (
                W.QMessageBox.question(
                    self,
                    "结束仿真",
                    "当前仿真仍在运行，确定停止并关闭工作台？",
                    W.QMessageBox.Yes | W.QMessageBox.No,
                    W.QMessageBox.No,
                )
                != W.QMessageBox.Yes
            ):
                event.ignore()
                return
            self.child.finished.disconnect(self.completed)
            self.child.terminate()
            if not self.child.waitForFinished(2000):
                self.child.kill()
                self.child.waitForFinished(1000)
        if self.building is not None:
            self.builder.finished.disconnect(self.map_ready)
            self.builder.terminate()
            self.builder.waitForFinished(1000)
        self.player.reset()
        event.accept()


def main():
    app = W.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    win = Window()
    args = sys.argv[1:]
    if args[:1] == ["--replay"]:
        win.open(Path(args[1]))
    elif not args and win.history.count():
        win.choose(0)
    win.show()
    if args and args[0] != "--replay":
        win.start(args)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
