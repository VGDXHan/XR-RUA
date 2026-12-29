"""SceneView replay of a measured X1 scene and plan-only trajectories. No ROS or device access."""

import os
from dataclasses import replace
from datetime import datetime
from time import monotonic

import numpy as np
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .config import ARMS
from .l0 import aperture
from .scene_view import Canvas, SceneView

INK = "#e8f2f9"
MUTED = "#a5bace"
ALERT = "#ff7774"
GREEN = "#5de2ba"
SIDE = {"left": "左臂", "right": "右臂"}
COLOR = {"left": "#65c2ff", "right": "#ffb55e"}


def text(p, x, y, value, size=15, color=INK, bold=False):
    font = G.QFont("Noto Sans CJK SC")
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(G.QColor(color))
    p.drawText(C.QPointF(x, y), value)


class GraspCanvas(Canvas):
    def __init__(self, frame, rows, info):
        super().__init__()
        self.source, self.rows, self.info = frame, rows, info
        self.layers = {
            "点云": True,
            "背景几何体": False,
            "目标": True,
            "双臂": True,
            "碰撞体": False,
            "抓取": True,
        }
        self.paths = {}
        for arm, detail in info["arms"].items():
            if "error" not in detail:
                j = 7 * ARMS.index(arm)
                self.paths[arm] = np.array([self.planner.fk(arm, q)[:3, 3] for q in rows[:, j : j + 6]])

    def reset(self):
        super().reset()
        self.el = 1.05
        self.az = 0.35
        self.zoom = 0.87

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.frame:
            return
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        if self.layers["抓取"]:
            for arm, path in self.paths.items():
                detail = self.info["arms"][arm]
                color = G.QColor(COLOR[arm])
                projected = [C.QPointF(*xy) for xy in self.project(path)]
                for stop, ink, weight, style in (
                    (len(path), G.QColor("#d5101d2b"), 6, Qt.SolidLine),
                    (len(path), color, 3, Qt.DashLine),
                    (self.step + 1, color, 3, Qt.SolidLine),
                ):
                    p.setPen(G.QPen(ink, weight, style))
                    p.drawPolyline(G.QPolygonF(projected[:stop]))
                p.setBrush(G.QColor("#101e29"))
                p.setPen(G.QPen(color, 2))
                p.drawEllipse(projected[0], 5, 5)
                p.setBrush(color)
                p.setPen(G.QPen(Qt.white, 1.5))
                p.drawEllipse(projected[self.step], 5, 5)
                # Draw both final pad axes from the actual plan, with the measured object's width.
                center = path[-1]
                forward, across = np.asarray(detail["rotation"]).T[:2]
                for sign in (-1, 1):
                    pad = center + sign * across * detail["width_mm"] / 2000
                    for ink, width in (("#0d202d", 6), (COLOR[arm], 3)):
                        self.line(p, pad - 0.025 * forward, pad + 0.025 * forward, ink, width)
                self.line(p, center - 0.066 * forward, center, COLOR[arm], 2)
                event = detail.get("witness")
                if event:
                    x, y = self.project(event["point_m"])
                    r = 14 if abs(self.step - event["tick"]) < 0.1 * self.info["hz"] else 9
                    p.setBrush(G.QColor("#bb311c28"))
                    p.setPen(G.QPen(G.QColor(ALERT), 2))
                    p.drawEllipse(C.QPointF(x, y), r, r)
                    p.drawLine(C.QLineF(x - 4, y, x + 4, y))
                    p.drawLine(C.QLineF(x, y - 4, x, y + 4))
                    dx = -1 if arm == "left" else 1
                    xx, yy = x + dx * 118, y + (9 if dx > 0 else -38)
                    p.drawLine(C.QLineF(x + dx * 9, y, xx, yy))
                    left = xx - (96 if dx < 0 else 0)
                    p.fillRect(C.QRectF(left, yy - 14, 96, 28), G.QColor("#ee351f2b"))
                    text(p, left + 9, yy + 5, f"{SIDE[arm]} {event['time_s']:.2f} s", 14, ALERT, True)
        p.fillRect(0, 0, self.width(), 52, G.QColor("#f0101e29"))
        text(p, 22, 33, "场景状态    /    双臂抓取预览", 20, INK, True)
        text(p, self.width() - 285, 32, "X1     ·     只读快照     ·     未下发动作", 16, GREEN, True)
        p.fillRect(0, self.height() - 45, self.width(), 45, G.QColor("#ed101e29"))
        text(
            p,
            96,
            self.height() - 16,
            "空心圆  起点       实心圆  当前 TCP       双线  目标指垫       "
            + ("MoveIt  ·  URDF 相机外壳" if self.info.get("checker") else "红圈  局部重叠估计"),
            14,
            MUTED,
        )
        p.end()


class Summary(W.QWidget):
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        self.setFixedWidth(344)
        self.setMinimumHeight(676)

    def paintEvent(self, event):
        c = self.canvas
        info = c.info
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.fillRect(self.rect(), G.QColor("#152937"))
        hz = info["hz"]
        t = c.step / hz
        total = (len(c.rows) - 1) / hz
        text(p, 22, 34, "MoveIt 2     /     GRASP", 16, MUTED, True)
        text(p, 22, 79, f"{t:.2f} s", 32, INK, True)
        text(p, 157, 79, f"/  {total:.2f} s", 18, MUTED)
        p.fillRect(22, 99, 300, 5, G.QColor("#364f5e"))
        p.fillRect(22, 99, round(300 * c.step / max(1, len(c.rows) - 1)), 5, G.QColor(GREEN))
        for d in info["arms"].values():
            if hit := d.get("witness"):
                p.fillRect(
                    22 + round(300 * hit["tick"] / max(1, len(c.rows) - 1)), 95, 3, 13, G.QColor(ALERT)
                )
        status = {
            "passed": "双臂互碰复核通过",
            "partial": "仅单臂有路径",
            "no_path": "未生成路径",
            "blocked": "双臂复核未通过",
        }
        ok = info["coordination"] == "passed"
        text(p, 22, 139, status[info["coordination"]], 18, GREEN if ok else ALERT, True)
        mode = "同帧规划   ·   同时起步" if len(c.paths) == 2 else "单帧规划"
        environment = info.get("environment")
        if environment:
            state = "环境采样通过" if environment["passed"] else "环境采样未通过"
            text(
                p,
                22,
                165,
                f"{state}   ·   {environment['samples']} 个采样点",
                15,
                GREEN if environment["passed"] else ALERT,
                True,
            )
        else:
            text(p, 22, 165, f"{mode}   ·   {hz} Hz 采样", 14, MUTED)
        extra = min(34, (self.height() - 676) // 2)
        for k, (arm, d) in enumerate(info["arms"].items()):
            y = 188 + k * (181 + extra)
            p.fillRect(22, y, 300, 1, G.QColor("#385060"))
            p.fillRect(22, y + 20, 4, 19, G.QColor(COLOR[arm]))
            text(p, 35, y + 36, f"{SIDE[arm]}  /  {info['labels'][arm]}", 18, COLOR[arm], True)
            if "error" in d:
                text(p, 22, y + 64, "未生成路径", 16, ALERT)
                p.drawText(C.QRect(22, y + 74, 300, 96), Qt.TextWordWrap, d["error"])
                continue
            if c.step == 0:
                phase = "实测起点"
            elif c.step < d["start"]:
                phase = "张爪"
            elif c.step < d["arrival"]:
                phase = "接近"
            elif c.step < d["end"]:
                phase = "合爪"
            else:
                phase = "预览终点"
            text(p, 245, y + 36, phase, 15, INK, True)
            opening = aperture.width(c.rows[c.step, ARMS.index(arm) * 7 + 6]) * 1000
            text(p, 22, y + 66, f"接近 {d['approach_s']:.2f} s    ·    图中爪距 {opening:.1f} mm", 15)
            xyz = "   ".join(f"{x * 1000:.0f}" for x in d["tcp_m"])
            text(p, 22, y + 95, f"目标 TCP     {xyz}   mm", 15)
            if extra >= 23:
                x, y_axis, z = np.asarray(d["rotation"])[:, 0]
                yaw = np.degrees(np.arctan2(y_axis, x))
                pitch = np.degrees(np.arctan2(-z, np.hypot(x, y_axis)))
                text(p, 22, y + 121, f"进爪偏航 {yaw:+.1f}°    ·    下俯 {pitch:.1f}°", 15)
            if info.get("checker"):
                if hit := d.get("witness"):
                    text(p, 22, y + 127 + extra, f"MoveIt 接触   {hit['time_s']:.2f} s", 15, ALERT, True)
                    text(p, 22, y + 153 + extra, " / ".join(hit["pair"]), 13, ALERT)
                else:
                    mm = d["clearance_mm"]
                    gap = f"{mm:.3f}" if mm < 60 else "≥ 60"
                    text(p, 22, y + 127 + extra, f"接近段环境采样净距   {gap} mm", 15, COLOR[arm], True)
                    pair = (
                        d["closest"]
                        .replace(f"{arm}_arm_", "")
                        .replace("gripper_base_link", "夹爪本体")
                        .replace("gripper_claw_link", "辅助爪")
                        .replace("gripper_left_link", "左指")
                        .replace("gripper_right_link", "右指")
                    )
                    text(p, 22, y + 153 + extra, pair, 14, MUTED)
            elif hit := d.get("witness"):
                text(
                    p,
                    22,
                    y + 127 + extra,
                    f"{hit['time_s']:.2f} s   ·   腕部相机 / {hit['pair'][1]}"
                    if hit["pair"][0].endswith(".camera")
                    else f"{hit['time_s']:.2f} s   ·   {d['closest']}",
                    15,
                    ALERT,
                    True,
                )
                text(p, 22, y + 153 + extra, f"局部几何估计重叠 {abs(d['clearance_mm']):.2f} mm", 15, ALERT)
        p.fillRect(22, 552 + 2 * extra, 300, 1, G.QColor("#385060"))
        text(p, 22, 587 + 2 * extra, "夹爪开合为模型示意，未验证夹持。", 15, INK)
        note = (
            "保留相机外壳，线缆未纳入碰撞模型。"
            if info.get("checker")
            else "红圈为模型估计，尚未核实实际间距。"
        )
        text(p, 22, 615 + 2 * extra, note, 15, MUTED)
        text(
            p,
            22,
            645 + 2 * extra,
            datetime.fromtimestamp(info["stamp"]).strftime("%m-%d  %H:%M:%S")
            + "    ·    lift_link    ·    网格 0.1 m",
            14,
            MUTED,
        )
        p.end()


class GraspView(SceneView):
    def __init__(self, frame, rows, info):
        super().__init__(canvas=GraspCanvas(frame, rows, info))
        self.setWindowTitle("X1 RUA · 抓取规划回放 · 只读")
        self.resize(1400, 870)
        self.panel = W.QWidget()
        layout = W.QHBoxLayout(self.panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.layout().removeWidget(self.canvas)
        layout.addWidget(self.canvas, 1)
        self.summary = Summary(self.canvas)
        layout.addWidget(self.summary)
        self.layout().insertWidget(1, self.panel, 1)
        self.refresh.stop()
        self.status.setText(
            "真机快照   /   LingBot-Depth   /   MoveIt 2" + ("   /   URDF" if info.get("checker") else "")
        )
        self.legend.setText("鼠标左键旋转，右键平移，滚轮缩放。下拉菜单可跳到对应检查点。")
        self.detail.setText(info.get("reason", "只读回放，按同一时刻起步。模型净距不能作为实机间距。"))
        self.choice.currentIndexChanged.disconnect(self.select)
        self.choice.addItem("实测起点", 0)
        for arm, d in info["arms"].items():
            if hit := d.get("witness"):
                self.choice.addItem(f"{SIDE[arm]}重叠估计   {hit['time_s']:.2f} s", hit["tick"])
            if "arrival" in d:
                self.choice.addItem(f"{SIDE[arm]}到位   {d['arrival'] / info['hz']:.2f} s", d["arrival"])
        self.choice.addItem("预览终点", len(rows) - 1)
        self.choice.setCurrentIndex(self.choice.count() - 1)
        self.choice.activated.connect(lambda i: self.slider.setValue(self.choice.itemData(i)))
        self.slider.setRange(0, len(rows) - 1)
        self.slider.setEnabled(len(rows) > 1)
        self.play.setEnabled(len(rows) > 1)
        self.slider.setValue(len(rows) - 1)
        self.seek(self.slider.value())

    def seek(self, value):
        super().seek(value)
        self.canvas.frame = replace(self.canvas.source, row=self.canvas.rows[value])
        self.summary.update()
        self.choice.setCurrentIndex(self.choice.findData(value))
        if self.clock.isActive():
            self.origin = monotonic() - value / self.canvas.info["hz"]

    def playback(self):
        super().playback()
        self.origin = monotonic() - self.slider.value() / self.canvas.info["hz"]

    def advance(self):
        origin = self.origin
        tick = round((monotonic() - origin) * self.canvas.info["hz"])
        self.slider.setValue(min(self.slider.maximum(), tick))
        self.origin = origin
        if self.slider.value() == self.slider.maximum():
            self.playback()

    def export(self, folder):
        import av

        c = self.canvas
        self.panel.setFixedSize(1440, 810)
        self.layout().activate()
        self.panel.layout().activate()

        def snapshot(i):
            self.slider.setValue(i)
            return self.panel.grab()

        snapshot(0).save(str(folder / "start.png"))
        snapshot(len(c.rows) - 1).save(str(folder / "grasp.png"))
        for arm, d in c.info["arms"].items():
            if hit := d.get("witness"):
                snapshot(hit["tick"]).save(str(folder / f"{arm}-check.png"))
        if len(c.rows) == 1:
            return
        with av.open(str(folder / "grasp.mp4"), "w", options={"movflags": "+faststart"}) as out:
            video = out.add_stream("libx264", rate=c.info["hz"])
            video.width, video.height = self.panel.width(), self.panel.height()
            video.pix_fmt = "yuv420p"
            video.options = {"crf": "17", "preset": "fast"}
            for tick in range(len(c.rows)):
                img = snapshot(tick).toImage().convertToFormat(G.QImage.Format_RGBA8888)
                rgba = np.frombuffer(img.bits().asstring(img.byteCount()), np.uint8).reshape(
                    img.height(), img.width(), 4
                )
                frame = av.VideoFrame.from_ndarray(rgba, format="rgba")
                for packet in video.encode(frame):
                    out.mux(packet)
            for packet in video.encode():
                out.mux(packet)


def show(folder, frame, rows, info, *, export):
    if export:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = W.QApplication([])
    app.setStyle("Fusion")
    view = GraspView(frame, rows, info)
    if export:
        view.export(folder)
    else:
        view.show()
        app.exec_()
