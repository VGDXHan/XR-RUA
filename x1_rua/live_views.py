"""Qt presentation of the latest detached perception packet. No robot or model access."""

from html import escape
from time import monotonic

import numpy as np
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .chat_icons import icon
from .l1.perception_view import PALETTE
from .l1.scene import MAX_AGE
from .scene_gl import BACKGROUND, SceneGL

STATES = {
    "tracked": "跟踪",
    "target_pending": "等待跟踪",
    "segment_pending": "等待分割",
    "depth_pending": "等待补深",
    "flow": "光流",
    "attached": "持有",
    "lost": "丢失",
    "fit_failed": "拟合失败",
    "ambiguous": "待选点",
    "no_hit": "未命中",
    "out_of_bounds": "越界",
    "no_candidates": "未检出",
    "multiple_hits": "多目标",
}


class Selector(W.QComboBox):
    """Keep the indicator legible with the desktop theme and the offscreen Fusion style."""

    def __init__(self):
        super().__init__(objectName="selector")

    def paintEvent(self, event):
        super().paintEvent(event)
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(G.QPen(G.QColor("#436660" if self.isEnabled() else "#92a29e"), 1.7))
        p.translate(self.width() - 15, self.height() // 2)
        p.drawPolyline(G.QPolygon([C.QPoint(-4, -2), C.QPoint(0, 2), C.QPoint(4, -2)]))


class Picture(W.QWidget):
    clicked = C.pyqtSignal()

    def __init__(self, name, *, interactive=True):
        super().__init__()
        self.name = self.caption = name
        self.interactive = interactive
        self.pix = self.stamp = None
        self.overlay_until = 0
        self.scene_seq = None
        self.setMinimumSize(96, 62)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.setAttribute(Qt.WA_Hover, interactive)

    def display(self, rgb, stamp=None, *, caption=None, overlay=False, scene_seq=None):
        caption = caption or self.name
        if rgb is not None and not overlay and self.overlay_until > monotonic():
            return
        if stamp is not None and self.stamp is not None:
            same_frame = stamp == self.stamp and scene_seq == self.scene_seq
            if stamp < self.stamp or (same_frame and caption == self.caption):
                return
        pix = None
        if rgb is not None:
            rgb = np.ascontiguousarray(rgb)
            h, w = rgb.shape[:2]
            image = G.QImage(rgb.data, w, h, rgb.strides[0], G.QImage.Format_RGB888)
            pix = G.QPixmap.fromImage(image)
        self.pix, self.stamp, self.caption = pix, stamp, caption
        self.scene_seq = scene_seq
        self.overlay_until = monotonic() + MAX_AGE if overlay else 0
        if self.interactive:
            self.setCursor(Qt.PointingHandCursor if self.pix else Qt.ArrowCursor)
            self.setToolTip(self.caption + "，点击放大当前帧" if self.pix else "")
        self.update()

    def expire(self):
        caption = self.name + "  ·  画面已过期"
        if self.pix and self.caption != caption:
            self.caption = caption
            self.setToolTip(caption + "，点击放大当前帧")
            self.update()

    def show_scene(self, packet, after_motion):
        """Keep the image and annotations of one exposure together across gaps in the scene feed."""
        now = monotonic()
        if (packet and packet.overlay is not None and packet.received > after_motion
                and now - packet.received <= MAX_AGE):
            caption = self.name if packet.source == "scene" else f"{self.name}  ·  T{packet.turn} 快照"
            self.display(packet.overlay, packet.stamp, caption=caption, scene_seq=packet.scene.seq)
            return True
        # An unannotated exposure must not displace the last matching scene and RGB pair.
        if self.scene_seq is not None:
            self.expire()
            return True
        return False

    def enlarge(self):
        if not self.pix:
            return
        dialog = W.QDialog(self)
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.setWindowTitle("静态快照  ·  " + self.caption)
        image = Picture(self.caption, interactive=False)
        image.pix = self.pix
        layout = W.QVBoxLayout(dialog)
        layout.addWidget(image)
        dialog.resize(self.pix.size().scaled(1024, 680, Qt.KeepAspectRatio))
        dialog.show()

    def mouseReleaseEvent(self, event):
        if self.interactive and self.pix and event.button() == Qt.LeftButton:
            self.clicked.emit()

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHints(G.QPainter.Antialiasing | G.QPainter.SmoothPixmapTransform)
        path = G.QPainterPath()
        path.addRoundedRect(C.QRectF(self.rect()), 8, 8)
        p.setClipPath(path)
        p.fillRect(self.rect(), G.QColor("#18201f"))
        if self.pix:
            size = self.pix.size().scaled(self.size(), Qt.KeepAspectRatio)
            target = C.QRect(C.QPoint(), size)
            target.moveCenter(self.rect().center())
            p.drawPixmap(target, self.pix)
            if not self.interactive:
                return
            fade = G.QLinearGradient(0, self.height(), 0, self.height() - 58)
            fade.setColorAt(0, G.QColor(8, 17, 19, 176))
            fade.setColorAt(1, G.QColor(8, 17, 19, 0))
            p.fillRect(self.rect(), fade)
            if self.underMouse():
                button = C.QRect(self.width() - 38, 10, 28, 28)
                p.setPen(Qt.NoPen)
                p.setBrush(G.QColor(16, 24, 24, 155))
                p.drawRoundedRect(button, 7, 7)
                icon("expand", "#ffffff").paint(p, button.adjusted(6, 6, -6, -6))
        else:
            p.setPen(G.QColor("#aab7b5"))
            p.drawText(self.rect(), Qt.AlignCenter, "等待实时画面")
        font = p.font()
        font.setPixelSize(13 if self.width() >= 180 else 12)
        p.setFont(font)
        caption = self.caption.replace("相机", "", 1)
        inset = 14 if self.width() >= 300 else 10
        line = C.QRect(inset, self.height() - inset - 18, self.width() - inset * 2, 20)
        icon("camera", "#ffffff").paint(p, line.x(), line.y() + 2, 15, 15)
        line.adjust(21, 0, 0, 0)
        p.setPen(Qt.white)
        text = p.fontMetrics().elidedText(caption, Qt.ElideRight, line.width())
        p.drawText(line, Qt.AlignLeft | Qt.AlignVCenter, text)


def _mm(values, separator):
    return separator.join(f"{v * 1000:.0f}" for v in values) + " mm"


def _facts(item, live):
    state = STATES.get(item["status"], "待确认")
    if not live and item["status"] == "tracked":
        state = "已定位"
    if item.get("attached"):
        state = "左手持有" if item["attached"] == "left" else "右手持有"
    parts = [("状态", state)]
    if item.get("center") is not None:
        parts.append(("中心 XYZ", _mm(item["center"], ", ")))
    if item.get("size") is not None:
        parts.append(("尺寸", _mm(item["size"], "×")))
    if missing := item.get("geometry_missing"):
        labels = {"top": "顶部", "bottom": "底部", "width": "宽度", "grasp": "可夹区域"}
        parts.append(("未确认", "、".join(labels[k] for k in missing)))
    if item.get("score") is not None:
        parts.append(("得分", f"{item['score']:.2f}"))
    if (item.get("candidate_count") or 0) > 1:
        parts.append(("候选", f"{item.get('selected_rank') or '–'}/{item['candidate_count']}"))
    return parts


class ObjectLegend(W.QFrame):
    """Short live readings; the selected object's details follow the displayed frame."""

    def __init__(self, scene):
        super().__init__(scene)
        self.move(12, 4)
        self.setStyleSheet("""
            QPushButton { color:#243331; background:rgba(245,247,249,215); border:none;
              font-size:13px; font-weight:normal; text-align:left; padding:3px 24px 3px 8px; border-radius:5px; }
            QPushButton:hover, QPushButton:checked { background:#e3ebe9; }
            QLabel#objectInfo { color:#344540; background:rgba(255,255,255,238);
              border-left:1px solid #cbd6d3; padding:6px 10px; font-size:12px; }
        """)
        layout = W.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSizeConstraint(W.QLayout.SetFixedSize)
        self.listing = W.QVBoxLayout()
        self.listing.setSpacing(2)
        self.listing.setAlignment(Qt.AlignTop)
        layout.addLayout(self.listing)
        self.details = W.QLabel(textFormat=Qt.RichText, objectName="objectInfo")
        layout.addWidget(self.details, 0, Qt.AlignTop)
        self.buttons = {}

    def receive(self, detections, facts):
        keys = [item["target"] for item in detections]
        if keys != list(self.buttons):
            for button in self.buttons.values():
                button.deleteLater()
                self.listing.removeWidget(button)
            self.buttons.clear()
            for i, key in enumerate(keys):
                color = G.QColor(*PALETTE[i % len(PALETTE)]).darker(195).name()
                button = W.QPushButton(icon("cube", color), "", checkable=True)
                arrow = W.QLabel(button)
                arrow.setAttribute(Qt.WA_TransparentForMouseEvents)
                arrow.setPixmap(icon("chevron", "#65706e").pixmap(12, 12))
                layout = W.QHBoxLayout(button)
                layout.setContentsMargins(0, 0, 5, 0)
                layout.addWidget(arrow, 0, Qt.AlignRight | Qt.AlignVCenter)
                button.setCursor(Qt.PointingHandCursor)
                button.clicked.connect(self._select)
                self.buttons[key] = button
                self.listing.addWidget(button)
        self.facts = dict(zip(keys, facts))
        self.setVisible(bool(keys))
        for item, row in zip(detections, facts):
            button = self.buttons[item["target"]]
            name = button.fontMetrics().elidedText(item["label"], Qt.ElideRight, 76)
            suffix = f"{item['score']:.0%}" if item.get("score") is not None else row[0][1]
            button.setText(f" {name}   {suffix}")
            button.setToolTip(item["label"] + " · 点击查看详情")
        self._display()

    def _select(self):
        for button in self.buttons.values():
            if button is not self.sender():
                button.setChecked(False)
        self._display()

    def _display(self):
        for key, button in self.buttons.items():
            if button.isChecked():
                rows = "".join(
                    f'<tr><td>{label}</td><td align="right">{escape(value)}</td></tr>'
                    for label, value in self.facts[key]
                )
                self.details.setText(f'<table cellspacing="3" width="210">{rows}</table>')
                self.details.show()
                return
        self.details.hide()


class PerceptionPanel(W.QFrame):
    """The scene in 3D with everything known about it written on the view, from one sensor sample."""

    def __init__(self, kin):
        super().__init__()
        self.packet = None
        self.row = None
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        bar = W.QFrame(objectName="layers")
        bar.setStyleSheet(f"#layers {{ background: {BACKGROUND}; }}" """
            #layers QLabel { color: #53615f; font-size: 12px; }
            #layers QLabel#sceneTitle { color: #202928; font-size: 15px; font-weight: bold; }
            #layers QPushButton, #layers QComboBox {
                color: #394744; background: transparent; border: none; font-weight: normal;
                border-radius: 7px; font-size: 12px; min-height: 22px; padding: 4px 7px;
            }
            #layers QComboBox { padding-right: 21px; }
            #layers QComboBox::drop-down { border: none; width: 0; }
            #layers QPushButton#sceneZoom { padding: 4px; }
            #layers QPushButton:hover, #layers QComboBox:hover { background: #e4ebe9; }
            #layers QPushButton#obstacles:checked { color: #91540f; background: #fbedd9; }
        """)
        tools = W.QHBoxLayout(bar)
        tools.setSpacing(5)
        tools.setContentsMargins(14, 10, 10, 4)
        cube = W.QLabel()
        cube.setPixmap(icon("cube", "#202928").pixmap(19, 19))
        tools.addWidget(cube)
        tools.addWidget(W.QLabel("三维场景", objectName="sceneTitle"))
        self.meta = W.QBoxLayout(W.QBoxLayout.LeftToRight)
        tools.addLayout(self.meta)
        self.version = W.QLabel()
        self.meta.addWidget(self.version)
        obstacles = W.QHBoxLayout()
        obstacles.setSpacing(5)
        self.meta.addLayout(obstacles)
        marker = W.QLabel()
        marker.setPixmap(icon("cube", "#b45c17").pixmap(15, 15))
        obstacles.addWidget(marker)
        self.count = W.QLabel()
        self.count.setToolTip("亮橙色方块表示环境障碍体素。桌面、目标和手持物单独显示。")
        obstacles.addWidget(self.count, 1)
        tools.addStretch()
        self.source = Selector()
        self.source.addItem("实时", "live")
        self.source.addItem("跟随规划", "auto")
        self.source.addItem("左臂规划", "left")
        self.source.addItem("右臂规划", "right")
        self.source.setToolTip(
            "实时显示点云和规划路径，左臂蓝青色，右臂蓝紫色，已走过的部分变淡。\n"
            "跟随规划显示当前动作的规划快照，也可单独选择各臂最近的快照。"
        )
        self.source.hide()
        tools.addWidget(self.source)
        self.only = W.QPushButton(icon("layers"), "仅看障碍", checkable=True, objectName="obstacles")
        self.only.setToolTip("隐藏原色点云，保留障碍体素、机器人、桌面和物体")
        tools.addWidget(self.only)
        self.zoom = W.QPushButton(checkable=True, objectName="sceneZoom")
        self.zoom.toggled.connect(self._zoom)
        self._zoom(False)
        tools.addWidget(self.zoom)
        for widget in (self.only, self.source, self.zoom):
            widget.setCursor(Qt.PointingHandCursor)
        layout.addWidget(bar)
        self.scene = SceneGL(kin)
        self.legend = ObjectLegend(self.scene)
        self.only.toggled.connect(self.scene.set_only_obstacles)
        layout.addWidget(self.scene, 1)
        self.receive(None)

    def _zoom(self, enlarged):
        self.zoom.setIcon(icon("shrink" if enlarged else "expand"))
        self.zoom.setToolTip("恢复相机画面" if enlarged else "放大三维场景")
        self.zoom.setAccessibleName(self.zoom.toolTip())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = self.width() < 565
        self.meta.setDirection(W.QBoxLayout.TopToBottom if narrow else W.QBoxLayout.LeftToRight)
        self.meta.setSpacing(0 if narrow else 12)
        corners = G.QPainterPath()
        corners.addRoundedRect(C.QRectF(self.rect()), 14, 14)
        self.setMask(G.QRegion(corners.toFillPolygon().toPolygon()))

    def show_robot(self, row):
        """Still show feedback while waiting for an up-to-date scene."""
        if not self.frozen and self.packet is None and (self.row is None or np.abs(row - self.row).max() > 1e-3):
            self.row = row
            self.scene.show_robot(row)

    def refresh_frame(self, packet, after_motion):
        # Reject late arrivals before touching any geometry or annotations.
        if packet is None or packet.received <= after_motion or (
            packet.source == "scene" and monotonic() - packet.received > MAX_AGE
        ):
            if self.packet or (packet is not None and self.row is None):
                self.receive(None, expired=True)
        elif packet is not self.packet:
            self.receive(packet)
        else:
            self.tick()

    def receive(self, packet, *, expired=False):
        if expired and self.frozen:
            return
        if expired and self.packet and self.packet.source == "scene":
            # Keep the drawn frame, never a live packet. Don't mix in newer joints or paths.
            self.frozen = True
            self.version.setText("上帧")
            self.packet = None
            self.count.setText("障碍图已过期")
            self.scene.status = "已过期 · 保留上一帧"
            self.scene.annotations.update()
            return
        self.frozen = False
        self.packet = packet
        self.version.setVisible(packet is not None)
        self.row = None
        scene = self.scene
        if not packet:
            self.count.setText("障碍图已过期" if expired else "等待障碍图")
            self.version.clear()
            self.version.setToolTip("")
            self.legend.receive((), ())
            scene.clear("等待新的感知结果" if expired else "等待机器人画面")
            return
        scene.show_scene(packet)
        live = packet.source == "scene"
        if live or packet.source == "plan":
            self.count.setText(f"{len(scene.centers):,} 个体素")
        else:
            self.count.setText("快照无障碍图")
        facts = [_facts(item, live) for item in packet.detections]
        details = [
            item["label"] + "   " + "   ".join(f"{label} {value}" for label, value in row)
            for item, row in zip(packet.detections, facts)
        ]
        compact = live and not self.source.isHidden()
        self.version.setToolTip("\n".join(details) if compact else "")
        scene.lines = [] if compact else [
            ("●  " + text, PALETTE[i % len(PALETTE)]) for i, text in enumerate(details)
        ]
        if hit := packet.collision:
            scene.lines.append((f"拦截   {hit.reason}   {hit.location}", (255, 107, 115)))
        elif packet.reason:
            scene.lines.append((f"拦截   {packet.reason}", (255, 107, 115)))
        self.legend.receive(packet.detections if compact and not scene.lines else (), facts)
        self.tick()

    def tick(self):
        shown = self.packet
        if not shown:
            return
        age = max(0, monotonic() - shown.received)
        if shown.source == "scene" and age > MAX_AGE:
            self.receive(None, expired=True)
            return
        elapsed = f"{age * 1000:.0f} ms" if age < 1 else f"{age:.1f} s"
        if shown.source == "plan":
            label = f"{shown.plan_label}规划快照"
        elif shown.source == "scene":
            label = "实时"
        else:
            label = "决策快照"
        self.version.setText(label)
        self.scene.status = f"{elapsed} 前"
        self.scene.annotations.update()
