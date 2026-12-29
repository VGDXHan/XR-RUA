"""CPU-rendered orthographic scene inspector. No command or SDK access."""

from math import cos, sin
from time import monotonic

import cv2
import numpy as np
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .l0.aperture import planned_ratio
from .l0.geometry import arm_boxes, body_boxes, mesh
from .l0.planner import Planner
from .l1.scene import MAX_AGE
from .l1.tracking import robot_boxes
from .l1.views import wireframe


class Canvas(W.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(580, 380)
        self.planner = Planner()
        self.frame = None
        self.routes = ()
        self.path = None
        self.light = False
        self.selected = 0
        self.step = 0
        self.layers = {"背景几何体": True, "目标": True, "双臂": True, "碰撞体": False, "抓取": True}
        self.reset()

    def reset(self):
        self.az = 0.55
        self.el = 0.81
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self.update()

    def mousePressEvent(self, event):
        self.last = event.pos()

    def mouseMoveEvent(self, event):
        delta = event.pos() - self.last
        self.last = event.pos()
        if event.buttons() & Qt.LeftButton:
            self.az -= delta.x() * 0.008
            self.el = np.clip(self.el + delta.y() * 0.008, -1.5, 1.57)
        else:
            self.pan += np.array([delta.x(), delta.y()])
        self.update()

    def wheelEvent(self, event):
        self.zoom = np.clip(self.zoom * 1.15 ** (event.angleDelta().y() / 120), 0.35, 5)
        self.update()

    def project(self, xyz):
        return (np.asarray(xyz) - self.center) @ self.projection + self.offset

    def line(self, p, start, end, color, width=1):
        u, v = self.project([start, end])
        p.setPen(G.QPen(G.QColor(color), width))
        p.drawLine(C.QPointF(*u), C.QPointF(*v))

    def draw_box(self, p, box, color, i=0, fill=False):
        vertices, edges = wireframe(box, i)
        corners = self.project(vertices)
        if fill:
            hull = cv2.convexHull(corners.astype(np.float32)).reshape(-1, 2)
            c = G.QColor(color)
            c.setAlpha(34)
            p.setBrush(c)
            p.setPen(Qt.NoPen)
            p.drawPolygon(G.QPolygonF([C.QPointF(*xy) for xy in hull]))
            p.setBrush(Qt.NoBrush)
        p.setPen(G.QPen(G.QColor(color), 1.15))
        p.drawLines([C.QLineF(C.QPointF(*corners[a]), C.QPointF(*corners[b])) for a, b in edges])

    def draw_robot(self, p, boxes):
        # Stable depth order, diffuse lighting, and no OpenGL context required.
        triangles = [mesh("lift_link").reshape(-1, 3, 3)]
        colors = [np.tile([125, 151, 167], (len(triangles[0]), 1))]
        for b in boxes:
            if b.surface is None:
                continue
            tri = b.triangles()
            triangles.append(tri)
            base = [105, 175, 254] if b.name.startswith("left.") else [240, 174, 105]
            colors.append(np.tile(base, (len(tri), 1)))
        tri = np.vstack(triangles)
        norm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        norm /= np.maximum(np.linalg.norm(norm, axis=1, keepdims=True), 1e-10)
        lighting = 0.44 + 0.55 * np.abs(norm @ np.array([-0.38, -0.27, 0.88]))
        view = np.cross(self.projection[:, 0], self.projection[:, 1])
        order = (tri.mean(1) @ view).argsort()[::-1]
        pixels = np.rint(self.project(tri)).astype(np.int32)
        colors = (np.vstack(colors) * lighting[:, None]).astype(np.uint8)
        image = np.zeros((self.height(), self.width(), 4), np.uint8)
        for face, col in zip(pixels[order], colors[order].tolist()):
            cv2.fillConvexPoly(image, face, (*col, 255))
        p.drawImage(
            0,
            0,
            G.QImage(image.data, self.width(), self.height(), image.strides[0], G.QImage.Format_RGBA8888),
        )

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.fillRect(self.rect(), G.QColor("#f0f5f6" if self.light else "#101e29"))
        if not self.frame:
            p.setPen(G.QColor("#52696b" if self.light else "#b3cbd5"))
            p.drawText(self.rect(), Qt.AlignCenter, "等待场景  ·  任务中调用 robot.scene() 后显示")
            return
        f = self.frame
        w, h = self.width(), self.height()
        self.center = np.array([0.47, 0, 0.18])
        self.offset = np.array([w * 0.5, h * 0.50]) + self.pan
        a, e = self.az, self.el
        self.projection = np.array([[sin(a), -cos(a), 0], [-cos(a) * sin(e), -sin(a) * sin(e), -cos(e)]]).T
        self.projection *= min(w / 1.48, h / 1.02) * self.zoom
        p.setRenderHint(G.QPainter.Antialiasing)
        t = f.world.table
        z = t.center[0, 2] + t.half[2] if t else 0.0
        grid = "#d9e5e7" if self.light else "#243946"
        for v in range(-7, 8):
            self.line(p, [-0.2, v * 0.1, z], [1.2, v * 0.1, z], grid)
            self.line(p, [0.5 + v * 0.1, -0.7, z], [0.5 + v * 0.1, 0.7, z], grid)
        if self.layers.get("背景几何体"):
            if t:
                self.draw_box(p, t, "#66818d")
            for b in f.world.fixtures:
                self.draw_box(p, b, "#8397a0", fill=True)
        if self.layers.get("点云") and len(f.xyz):
            xy = self.project(f.xyz).round().astype(int)
            valid = ((xy > 0) & (xy < [w - 1, h - 1])).all(1)
            x, y = xy[valid].T
            image = np.zeros((h, w, 4), np.uint8)
            image[y, x, :3] = f.colors[valid]
            image[y, x, 3] = 205
            image[y + 1, x] = image[y, x]
            pix = G.QImage(image.data, w, h, w * 4, G.QImage.Format_RGBA8888)
            p.drawImage(0, 0, pix)
        boxes = robot_boxes(self.planner.kin, f.row, f.world.held, stroke=f.world.stroke)
        if self.layers["双臂"]:
            self.draw_robot(p, boxes)
            for b in boxes:
                if b.link == 8:
                    self.draw_box(p, b, "#57e2ae", fill=True)
        if self.layers["碰撞体"]:
            if t:
                self.draw_box(p, t, "#67848e")
            for b in body_boxes() + boxes:
                color = (
                    "#6ba9f7"
                    if b.name.startswith("left")
                    else "#e4b282"
                    if b.name.startswith("right")
                    else "#8397a0"
                )
                self.draw_box(p, b, color, fill=True)
        if self.layers.get("目标", True):
            for b in f.world.objects:
                self.draw_box(p, b, "#008061" if self.light else "#54d7b8", fill=True)
        for key, item in f.items.items() if self.layers.get("目标", True) else ():
            if "center" not in item:
                continue
            anchor = np.asarray(item["center"]) + [0, 0, item["size"][2] / 2 + 0.032]
            point = C.QPointF(*self.project(anchor))
            if self.light:
                text = item["label"]
                width = p.fontMetrics().horizontalAdvance(text) + 12
                rect = C.QRectF(np.clip(point.x() + 7, 2, w - width - 2),
                                np.clip(point.y() - 19, 2, h - 27), width, 25)
                p.fillRect(rect, G.QColor("#f4ffffff"))
                p.setPen(G.QColor("#006348"))
                p.drawText(rect, Qt.AlignCenter, text)
            else:
                p.setPen(G.QColor("#e1ffef"))
                p.drawText(point, f"{key}  {item['label']}")
        if self.routes and self.layers["抓取"]:
            for j, route in enumerate(self.routes):
                g = route.grasp
                c = np.array(g.position)
                color = "#57e2ae" if route.rows is not None else "#f38578"
                self.line(p, g.pregrasp, c, color, 3 if j == self.selected else 1)
                if j == self.selected:
                    base = c - 0.068 * np.array(g.approach)
                    d = np.array(g.closing) * (g.width / 2 + 0.008)
                    self.line(p, base - d, base + d, color, 4)
                    for off in (d, -d):
                        self.line(p, base + off, c + off + 0.02 * np.array(g.approach), color, 4)
                        self.line(p, c + off, c + off * 0.45, "#fff5ba", 2)
            if self.path is not None:
                p.setPen(G.QPen(G.QColor("#5de3fa"), 3))
                p.drawPolyline(G.QPolygonF([C.QPointF(*v) for v in self.project(self.path)]))
                for b in self.ghost:
                    if b.link > 0 and not b.name.endswith(".mount"):
                        self.draw_box(p, b, "#72dcca", self.step)
        if 0 <= self.selected < len(self.routes):
            hit = self.routes[self.selected].collision
            if hit and hit.point:
                x, y = self.project(hit.point)
                for color, weight in (("#ffffff", 5), ("#df203d", 3)):
                    p.setPen(G.QPen(G.QColor(color), weight))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(C.QPointF(x, y), 11, 11)
                    p.drawLine(C.QPointF(x - 17, y), C.QPointF(x + 17, y))
                    p.drawLine(C.QPointF(x, y - 17), C.QPointF(x, y + 17))
        for direction, c, label in zip(np.eye(3), ["#fa8370", "#79d697", "#76baff"], "XYZ"):
            point = np.array([48.0, h - 48])
            end = point + direction @ self.projection * (0.065 / self.zoom)
            p.setPen(G.QPen(G.QColor(c), 2))
            p.drawLine(C.QPointF(*point), C.QPointF(*end))
            p.drawText(C.QPointF(*(end + [1, -3])), label)


class SceneView(W.QDialog):
    def __init__(self, parent=None, *, demo=False, canvas=None):
        super().__init__(parent)
        self.setWindowTitle("三维场景 · X1 RUA")
        self.resize(1030, 710)
        self.demo = demo
        self.setStyleSheet("""
          QDialog {background:#f5f8f7} QLabel,QCheckBox,QComboBox,QPushButton {font: 14px 'Noto Sans CJK SC'; color:#233d42}
          QPushButton,QComboBox {background:white;border:1px solid #c7d8d5;border-radius:6px;padding:5px 10px}
          QPushButton:hover {background:#dff3ee} QPushButton:disabled {color:#9eaead}
          QSlider::groove:horizontal {height:5px;background:#cbdad9;border-radius:2px}
          QSlider::handle:horizontal {background:#087961;width:14px;margin:-5px 0;border-radius:7px}
        """)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(16, 15, 16, 14)
        bar = W.QHBoxLayout()
        self.status = W.QLabel("三维场景")
        bar.addWidget(self.status, 1)
        self.canvas = canvas if canvas is not None else Canvas()
        for label in self.canvas.layers:
            option = W.QCheckBox(label)
            option.setChecked(self.canvas.layers[label])
            option.toggled.connect(lambda checked, k=label: self.toggle(k, checked))
            bar.addWidget(option)
        reset = W.QPushButton("复位视角")
        reset.clicked.connect(self.canvas.reset)
        bar.addWidget(reset)
        root.addLayout(bar)
        root.addWidget(self.canvas, 1)
        bottom = W.QHBoxLayout()
        self.choice = W.QComboBox()
        self.choice.setMinimumWidth(170)
        self.choice.currentIndexChanged.connect(self.select)
        self.slider = W.QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.seek)
        self.play = W.QPushButton("预演")
        self.play.clicked.connect(self.playback)
        self.clock = C.QTimer(self)
        self.clock.timeout.connect(self.advance)
        self.counter = W.QLabel("—")
        for widget in (self.choice, self.play, self.slider, self.counter):
            bottom.addWidget(widget, 1 if widget == self.slider else 0)
        root.addLayout(bottom)
        self.detail = W.QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setWordWrap(True)
        root.addWidget(self.detail)
        self.legend = W.QLabel(
            "蓝  左臂     橙  右臂     绿  可用候选     红  未通过     青  规划轨迹     ·     左键旋转   右键平移   滚轮缩放"
        )
        self.legend.setStyleSheet("color:#61777b;font-size:13px")
        root.addWidget(self.legend)
        self.refresh = C.QTimer(self)
        self.refresh.timeout.connect(self.header)
        self.refresh.start(300)
        self.receive(None)

    def header(self):
        f = self.canvas.frame
        if f is None:
            self.status.setText("等待场景")
            return
        status = (
            "离线示例"
            if self.demo
            else ("已过期" if self.error or monotonic() - f.received > MAX_AGE else "实时")
        )
        self.status.setText(
            f"{status}    ·    lift_link    /    {len(f.world.fixtures)} 个背景几何体    /    网格 0.1 m"
        )

    def toggle(self, key, on):
        self.canvas.layers[key] = on
        self.canvas.update()

    def receive(self, packet):
        f, routes, arm, self.error = packet or (None, (), None, "")
        c = self.canvas
        c.frame = f
        if routes is not c.routes or not packet:
            self.clock.stop()
            self.play.setText("预演")
            c.routes = routes
            c.arm = arm
            self.choice.blockSignals(True)
            self.choice.clear()
            self.choice.addItems(
                [
                    f"G{i}  ·  {arm}  ·  " + ("可用" if r.rows is not None else "未通过")
                    for i, r in enumerate(routes, 1)
                ]
            )
            self.choice.blockSignals(False)
            self.select(0)
        self.header()
        c.update()

    def select(self, index):
        c = self.canvas
        c.path = None
        c.selected = index
        self.clock.stop()
        self.play.setText("预演")
        route = c.routes[index] if index >= 0 and c.routes else None
        valid = route is not None and route.rows is not None
        self.play.setEnabled(valid)
        self.slider.setEnabled(valid)
        if valid:
            opening = c.frame.row[6 if c.arm == "left" else 13]
            if route.opening is not None:
                opening = np.full(len(route.rows), opening)
                opening[route.open_at:] = planned_ratio(route.opening)
            c.ghost = arm_boxes(c.planner.kin, c.arm, route.rows, opening, stroke=c.frame.world.stroke)
            flange = c.ghost[6]
            c.path = flange.center + flange.axes @ [0.136, 0, 0]
            self.slider.setRange(0, len(c.path) - 1)
            self.slider.setValue(len(c.path) - 1)
            self.seek(self.slider.value())
            via = {
                "direct": "直接接近", "astar": "A* 绕行", "joint": "关节规划", "above": "上方绕行",
                "left": "左侧绕行", "right": "右侧绕行",
            }.get(route.via, "接近路径")
            stage = "预抓取位" if route.open_at else "起点"
            action = f"{stage}张爪至 {route.opening:.3f}" if route.opening is not None else "保持开度"
            lift = {None: "", True: "    ·    试提可行", False: "    ·    试提受阻"}[route.lift_clear]
            self.detail.setText(
                f"{action}    ·    {via}    ·    物宽 {route.grasp.width * 1000:.0f} mm    ·    采样净距下界 {route.clearance * 1000:.2f} mm{lift}"
            )
        else:
            self.counter.setText("—")
            detail = route.reason if route else "暂无候选路径"
            if route and route.collision and route.collision.point:
                detail += "    ·    " + route.collision.location
            self.detail.setText(detail)
        c.update()

    def seek(self, value):
        self.canvas.step = value
        self.counter.setText(f"{value + 1} / {self.slider.maximum() + 1}")
        self.canvas.update()

    def advance(self):
        if self.slider.value() == self.slider.maximum():
            self.playback()
        else:
            self.slider.setValue(self.slider.value() + 1)

    def playback(self):
        if self.clock.isActive():
            self.clock.stop()
            self.play.setText("预演")
        else:
            if self.slider.value() == self.slider.maximum():
                self.slider.setValue(0)
            self.clock.start(20)
            self.play.setText("暂停预演")
