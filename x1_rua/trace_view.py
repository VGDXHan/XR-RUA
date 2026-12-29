"""Read stored decisions without contacting the device or the model."""

from typing import ClassVar

from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W

from .agent.events import format_timeline
from .live_views import STATES, Selector
from .trace_perception import (
    local_file,
    local_folder,
    read_perception,
    read_record,
    request_folder,
)


class ImagePane(W.QWidget):
    def __init__(self):
        super().__init__()
        self.pix = None
        self.setMinimumSize(180, 125)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)

    def set_image(self, rgb, message=""):
        self.pix = None
        self.message = message
        if rgb is not None:
            h, w = rgb.shape[:2]
            im = G.QImage(rgb.tobytes(), w, h, w * 3, G.QImage.Format_RGB888)
            self.pix = G.QPixmap.fromImage(im)
        self.update()

    def paintEvent(self, event):
        painter = G.QPainter(self)
        painter.fillRect(self.rect(), G.QColor("#f0f5f4"))
        if self.pix:
            size = self.pix.size().scaled(self.size(), C.Qt.KeepAspectRatio)
            rect = C.QRect(C.QPoint(), size)
            rect.moveCenter(self.rect().center())
            painter.setRenderHint(G.QPainter.SmoothPixmapTransform)
            painter.drawPixmap(rect, self.pix)
        else:
            painter.setPen(G.QColor("#536e6a"))
            painter.drawText(self.rect(), C.Qt.AlignCenter | C.Qt.TextWordWrap, self.message)


def _label(text=""):
    widget = W.QLabel(text)
    widget.setTextFormat(C.Qt.PlainText)
    return widget


class PerceptionTab(W.QWidget):
    cameras: ClassVar = {"head": "头部相机", "left_wrist": "左腕相机", "right_wrist": "右腕相机"}
    projections: ClassVar = {"ISO": "等轴测 ISO", "XY": "俯视 XY", "YZ": "正视 YZ"}

    def __init__(self):
        super().__init__()
        self.setStyleSheet("""
            QTableWidget { border:1px solid #dae6e3; alternate-background-color:#f7faf9;
                           background:white; selection-background-color:#d6f0e9; selection-color:#0b594b; }
            QHeaderView::section { padding:5px 2px; font-weight:bold; color:#446861;
                                   background:#edf4f2; border:none; }
        """)
        layout = W.QGridLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(8)
        left, right = W.QHBoxLayout(), W.QHBoxLayout()
        self.camera, self.overlay, self.projection = (Selector() for _ in range(3))
        for box in (self.camera, self.overlay, self.projection):
            box.setSizeAdjustPolicy(W.QComboBox.AdjustToContents)
            box.setMinimumContentsLength(7)
            box.setMinimumWidth(120)
        self.overlay.setMinimumWidth(195)
        self.camera.setAccessibleName("归档相机")
        self.overlay.setAccessibleName("候选显示")
        self.projection.setAccessibleName("三维投影")
        left.addWidget(self.camera)
        left.addWidget(self.overlay)
        left.addStretch()
        self.sample = _label()
        left.addWidget(self.sample)
        right.addWidget(_label("三维投影"))
        right.addStretch()
        right.addWidget(self.projection)
        layout.addLayout(left, 0, 0)
        layout.addLayout(right, 0, 1)
        self.photo, self.plot = ImagePane(), ImagePane()
        layout.addWidget(self.photo, 1, 0)
        layout.addWidget(self.plot, 1, 1)
        self.status = _label()
        self.status.setStyleSheet("color:#40655f; padding:4px 0")
        layout.addWidget(self.status, 2, 0, 1, 2)
        self.table = W.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["目标", "候选", "分数", "原图框 (px)", "像素中心", "三维中心 (mm)", "尺寸 (mm)"]
        )
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(29)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setMinimumHeight(145)
        header = self.table.horizontalHeader()
        header.setMinimumSectionSize(78)
        header.setSectionResizeMode(W.QHeaderView.ResizeToContents)
        for col in (0, 3, 5, 6):
            header.setSectionResizeMode(col, W.QHeaderView.Stretch)
        layout.addWidget(self.table, 3, 0, 1, 2)
        layout.setColumnStretch(0, 3)
        layout.setColumnStretch(1, 2)
        layout.setRowStretch(1, 3)
        layout.setRowStretch(3, 2)
        self.camera.currentIndexChanged.connect(self.change_camera)
        self.overlay.currentIndexChanged.connect(self.draw)
        self.projection.currentIndexChanged.connect(self.draw_projection)
        self.load(None)

    def load(self, folder):
        self.data = None
        try:
            if folder:
                self.data = read_perception(folder)
            views = self.data.images if self.data else {}
            for box, choices in ((self.camera, self.cameras), (self.projection, self.projections)):
                last = box.currentData()
                with C.QSignalBlocker(box):
                    box.clear()
                    for name, title in choices.items():
                        if name in views:
                            box.addItem(title, name)
                    if last in views:
                        box.setCurrentIndex(box.findData(last))
                    box.setVisible(bool(box.count()))
            self.change_camera()
            self.draw_projection()
        except (
            AttributeError,
            IndexError,
            KeyError,
            OSError,
            TypeError,
            ValueError,
            OverflowError,
            RecursionError,
        ):
            if folder:
                self.load(None)
                self.status.setText("本轮感知归档不完整，可查看原始执行结果。")

    def draw_projection(self):
        key = self.projection.currentData()
        self.plot.set_image(self.data.images.get(key) if self.data else None, "本轮未归档三维投影")

    def change_camera(self):
        camera = self.camera.currentData()
        self.found = self.data.detections.get(camera, []) if self.data else []
        with C.QSignalBlocker(self.overlay):
            self.overlay.clear()
            if self.found:
                if any(event.get("selected_rank") for event in self.found):
                    self.overlay.addItem("已选目标", -1)
                for i, event in enumerate(self.found):
                    self.overlay.addItem(f"{event['label']} · 全部候选", i)
            self.overlay.addItem("原图", -2)
            self.overlay.setEnabled(bool(self.found))
            self.overlay.setVisible(camera is not None)
        self.draw()

    def draw(self):
        camera = self.camera.currentData()
        rgb = self.data.images.get(camera) if self.data else None
        meta = self.data.geometry.get(camera, {}) if self.data else {}
        objects = self.data.objects if self.data else {}
        geometry = meta.get("source_size_px")
        self.sample.setText(
            f"原图 {geometry[0]}×{geometry[1]}   ·   输入 {rgb.shape[1]}×{rgb.shape[0]}"
            if geometry
            else ""
        )
        index = self.overlay.currentData()
        events = self.found if index < 0 else [self.found[index]]
        if events and index != -2:
            from .l1.perception_view import render_overlay

            visible = [e for e in events if index >= 0 or e.get("selected_rank")]
            rgb = render_overlay(rgb, visible, show_all=index >= 0)
        self.photo.set_image(rgb, "本轮未归档相机图")
        status = [f"同帧检测 {len(events)} 项" if events else "本轮未归档同步框"]
        if self.data and self.data.ahead:
            status.insert(0, "采用提前请求")
        if "stamp" in meta:
            status.append(f"相机时间 {meta['stamp']:.3f} s")
        status.append("三维坐标系 lift_link   ·   X / Y / Z" if objects else "缺少本轮物体三维尺寸")
        self.status.setText("   ·   ".join(status))
        self.table.setRowCount(0)
        for event in events:
            label = event["label"]
            if not event["candidates"]:
                self._row(
                    label, {}, objects.get(label), False, empty=STATES.get(event.get("status"), "未检出")
                )
            for candidate in event.get("candidates", []):
                chosen = candidate.get("rank") == event.get("selected_rank")
                self._row(label, candidate, objects.get(label) if chosen else None, chosen)
        if index < 0:
            for label, item in objects.items():
                if not any(e["label"] == label for e in events):
                    self._row(label, {}, item, False)

    def _row(self, label, candidate, obj, chosen, *, empty="未归档"):
        index = self.table.rowCount()
        self.table.insertRow(index)
        rank, score = candidate.get("rank"), candidate.get("score")
        state = ("已选" if chosen else "备选") + f" {rank}" if rank else empty
        bounds = candidate.get("bbox_px")
        xy = candidate.get("centroid_px")

        def mm(key):
            sep = " × " if key == "size" else ",  "
            return sep.join(str(round(v * 1000)) for v in obj[key]) if obj else "—"

        values = [
            f"#{obj['num']}  {label}" if obj else label,
            state,
            f"{score:.3f}" if score is not None else "—",
            f"{bounds[0]}, {bounds[1]} – {bounds[2]}, {bounds[3]}" if bounds else "—",
            f"{xy[0]:.0f}, {xy[1]:.0f}" if xy else "—",
            mm("center"),
            mm("size"),
        ]
        for col, value in enumerate(values):
            entry = W.QTableWidgetItem(value)
            entry.setTextAlignment(C.Qt.AlignCenter)
            if chosen:
                entry.setForeground(G.QColor("#036650"))
                entry.setBackground(G.QColor("#e8f6f0"))
            self.table.setItem(index, col, entry)


class TraceView(W.QDialog):
    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = root
        self.setWindowTitle("模型日志")
        self.setStyleSheet("""
            QComboBox#selector { border:1px solid #ccdbd8; border-radius:5px; padding:4px 25px 4px 9px;
                                 background:white; }
            QComboBox#selector:hover { border-color:#39907c; background:#f6fcf9; }
            QComboBox#selector::drop-down { width:0; border:none; }
        """)
        self.resize(1140, 780)
        layout = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        layout.addLayout(bar)
        self.sessions = Selector()
        self.rounds = Selector()
        bar.addWidget(self.sessions, 2)
        bar.addWidget(self.rounds, 1)
        refresh = W.QPushButton("刷新到最新")
        refresh.clicked.connect(self.refresh)
        bar.addWidget(refresh)
        self.open_dir = W.QPushButton("打开原始文件夹")
        self.open_dir.clicked.connect(self.open_folder)
        bar.addWidget(self.open_dir)
        self.tabs = W.QTabWidget()
        layout.addWidget(self.tabs)
        self.perception = PerceptionTab()
        self.tabs.addTab(self.perception, "感知与三维")
        self.views = {}
        for title, filename in (
            ("任务时间线", "events.jsonl"),
            ("提示词", "prompt.txt"),
            ("模型输出", "output.txt"),
            ("原始响应", "response.json"),
            ("执行结果", "execution.json"),
        ):
            view = W.QPlainTextEdit(readOnly=True)
            self.tabs.addTab(view, title)
            self.views[filename] = view
        self.sessions.currentIndexChanged.connect(self.list_rounds)
        self.rounds.currentIndexChanged.connect(self.display)
        self.refresh()

    def refresh(self):
        sessions = {p.parent.parent for p in self.root.glob("*/round_001/request.json")}
        sessions.update(p.parent for p in self.root.glob("*/events.jsonl"))
        sim = self.root.parent / "sim-output"
        sessions.update(p.parent for p in sim.glob("*/logs/*/events.jsonl"))
        sessions.update(p.parent.parent for p in sim.glob("*/logs/*/round_001/request.json"))
        with C.QSignalBlocker(self.sessions):
            self.sessions.clear()
            for folder in sorted(sessions, key=lambda path: path.name, reverse=True):
                if not local_folder(folder):
                    continue
                label = (
                    folder.name
                    if folder.parent == self.root
                    else f"仿真 · {folder.parent.parent.name} · {folder.name}"
                )
                self.sessions.addItem(label, folder)
        self.list_rounds()

    def list_rounds(self):
        folder = self.sessions.currentData()
        with C.QSignalBlocker(self.rounds):
            self.rounds.clear()
            if folder:
                for path in sorted(folder.glob("round_*"), reverse=True):
                    number = path.name[6:]
                    if local_folder(path) and number.isdecimal() and len(number) <= 9:
                        self.rounds.addItem(f"第 {int(number)} 轮", path)
        self.display()

    def display(self):
        folder = self.rounds.currentData()
        self.open_dir.setEnabled(bool(folder))
        self.perception.load(folder)
        if folder:
            source = request_folder(folder, read_record(folder / "execution.json"))
        for filename, view in self.views.items():
            session = self.sessions.currentData()
            if filename == "events.jsonl" and session:
                path = session / filename
                try:
                    text = (
                        format_timeline(path)
                        if local_file(path)
                        else "本次任务没有时间线，请查看逐轮执行结果。"
                    )
                except (TypeError, ValueError, KeyError, RecursionError):
                    text = "时间线记录不完整。"
                if session.parent != self.root:
                    report = read_record(session.parent.parent / "report.json")
                    if "success" in report:
                        verdict = "通过" if report["success"] else "未通过"
                        text += f"\n仿真验收 · {verdict} · 详见 report.json"
                view.setPlainText(text)
                continue
            if not folder:
                view.setPlainText("暂无逐轮日志。新任务发出模型请求后，点击「刷新到最新」。")
                continue
            try:
                path = (folder if filename == "execution.json" else source) / filename
                if filename == "response.json" and not path.exists():
                    path = source / "response.bin"
                if not local_file(path):
                    raise OSError()
                text = path.read_text(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                text = "暂无记录。可刷新或查看「执行结果」中的请求状态。"
            view.setPlainText(text)

    def open_folder(self):
        path = self.rounds.currentData()
        if path and local_folder(path):
            G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(path)))
