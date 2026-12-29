"""One lift_link viewport for perception and the two gripper paths."""

from bisect import bisect_right

import numpy as np
from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..config import ARMS, HZ
from ..l0.geometry import World, fixed_box
from ..l0.kinematics import DEFAULT_TCP_OFFSET
from ..l1.tracking import SceneFrame
from ..scene_view import Canvas
from ..l0.aperture import SIM_STROKE
from .chat import label, layout

COLORS = {"left": "#075ece", "right": "#dc6206"}
SOURCE_NAMES = {"head": "头部", "left_wrist": "左腕", "right_wrist": "右腕",
                "attached": "持物", "memory": "遮挡记忆", "lost": "丢失"}


def tcp_path(chain, rows):
    """Batched equivalent of the planner's TCP forward kinematics."""
    pos = chain.base_in_lift[:3, 3]
    axes = chain.base_in_lift[:3, :3]
    for i, (origin, axis) in enumerate(zip(chain.origins, chain.axes)):
        pos = pos + axes @ origin[:3, 3]
        axes = (
            axes
            @ origin[:3, :3]
            @ Rotation.from_rotvec(rows[:, i, None] * axis).as_matrix()
        )
    return pos + axes @ DEFAULT_TCP_OFFSET


def read_frame(path, kin):
    with np.load(path, allow_pickle=False) as data:
        index = int(data["frame"])
        table = fixed_box("table", data["table"][:3], data["table"][3:]) if "table" in data else None
        items, boxes, held = {}, [], {}
        for key, name in (("shaker", "雪克壶"), ("cup", "透明杯")):
            source = str(data.get(f"{key}_source", ""))
            if source == "lost":
                items[key] = {"label": name, "visible": False, "source": source}
            if key in data:
                center, size = data[key][:3], data[key][3:]
                attached = f"{key}_arm" in data
                items[key] = {
                    "label": name,
                    "center": center,
                    "size": size,
                    "visible": not attached and source != "memory",
                    "source": source,
                    "remembered": source == "memory",
                    "sources": tuple(filter(None, str(data.get(f"{key}_sources", "")).split(","))),
                }
                if attached:
                    arm = str(data[f"{key}_arm"])
                    items[key]["attached"] = arm
                    held[arm] = (key, data[f"{key}_local"], size)
                else:
                    boxes.append(fixed_box(key, center, data.get(f"{key}_obstacle", size)))
        world = World(table, tuple(boxes), cKDTree(np.empty((0, 3))), held, stroke=SIM_STROKE)
        frame = SceneFrame(
            index,
            0,
            index / HZ,
            data["state"],
            data["points"],
            data["colors"],
            items,
            world,
        )
        paths = {
            arm: tcp_path(kin.chains[arm], data[arm]) for arm in ARMS if arm in data
        }
        return frame, paths, bool(data["replay"])


class FusionCanvas(Canvas):
    def __init__(self):
        super().__init__()
        self.light = True
        self.setMinimumSize(195, 128)
        self.layers = {
            "点云": True,
            "目标": True,
            "双臂": True,
            "碰撞体": True,
            "路径": True,
            "抓取": True,
        }
        self.paths = {}
        self.grasp_plan = {}
        self.setToolTip(
            "左键旋转，右键平移，滚轮缩放。圆点为当前指尖位置，方框为路径末端。"
        )

    def reset(self):
        super().reset()
        self.az = 0.45
        self.el = 0.68
        self.zoom = 0.81

    def draw_grasps(self):
        """Show selected insertion (dashed) and jaws (solid) at the pickup site."""
        plan = self.grasp_plan
        if not plan.get("axes"):
            return
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        for arm in ARMS:
            forward, closing, _ = np.asarray(plan["axes"][arm])
            center = np.asarray(plan["poses"][arm][:3])
            start = np.asarray(plan["entries"][arm])
            color = G.QColor(COLORS[arm])
            p.setPen(G.QPen(color, 2, Qt.DashLine))
            p.drawLine(C.QPointF(*self.project(start)), C.QPointF(*self.project(center)))
            back = center - 0.072 * forward
            self.line(p, back - 0.05 * closing, back + 0.05 * closing, color, 3)
            for sign in (-1, 1):
                offset = sign * 0.05 * closing
                self.line(p, back + offset, center + offset, color, 3)
            p.setPen(G.QPen(Qt.white, 1))
            p.setBrush(color)
            p.drawEllipse(C.QPointF(*self.project(center)), 4, 4)
        p.end()

    def paintEvent(self, event):
        if self.frame is None:
            p = G.QPainter(self)
            p.drawText(self.rect(), Qt.AlignCenter, "等待地图数据")
            return
        super().paintEvent(event)
        if self.layers["抓取"]:
            self.draw_grasps()
        if not self.layers["路径"]:
            return
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        for i, arm in enumerate(ARMS):
            color = G.QColor(COLORS[arm])
            path = self.paths.get(arm)
            if path is not None and len(path):
                line = G.QPolygonF([C.QPointF(*xy) for xy in self.project(path)])
                for ink, width in ((Qt.white, 5), (color, 2.7)):
                    p.setPen(G.QPen(ink, width))
                    p.drawPolyline(line)
                tip = line.last()
                p.fillRect(C.QRectF(tip.x() - 4, tip.y() - 4, 8, 8), Qt.white)
                p.drawRect(C.QRectF(tip.x() - 4, tip.y() - 4, 8, 8))
            tip = self.planner.fk(arm, self.frame.row[i * 7 : i * 7 + 6])[:3, 3]
            p.setBrush(color)
            p.setPen(G.QPen(Qt.white, 1.8))
            p.drawEllipse(C.QPointF(*self.project(tip)), 5, 5)
            p.setBrush(Qt.NoBrush)


class MapView(W.QWidget):
    def __init__(self):
        super().__init__()
        self.canvas = FusionCanvas()
        self.info = label("", "muted")
        self.directory = None
        self.loaded = None
        self.files = []
        self.indices = []
        self.modified = None
        root = layout(self, space=4)
        controls = layout(row=True, space=5)
        for key, checked in self.canvas.layers.items():
            toggle = W.QCheckBox(key)
            toggle.setChecked(checked)
            toggle.toggled.connect(lambda on, name=key: self.set_layer(name, on))
            controls.addWidget(toggle)
        controls.addStretch()
        reset = W.QPushButton("复位视角", objectName="link")
        reset.clicked.connect(self.canvas.reset)
        controls.addWidget(reset)
        root.addLayout(controls)
        legend = layout(row=True)
        for side, title in zip(ARMS, ("左臂", "右臂")):
            item = label("● " + title, "muted")
            item.setStyleSheet(f"color:{COLORS[side]}")
            legend.addWidget(item)
        legend.addStretch()
        legend.addWidget(self.info)
        root.addLayout(legend)
        self.reason = label(role="error", wrap=True)
        self.reason.hide()
        root.addWidget(self.reason)

    def set_layer(self, name, on):
        self.canvas.layers[name] = on
        self.canvas.update()

    def open(self, directory):
        self.directory = directory
        self.canvas.frame = self.loaded = self.modified = None
        self.canvas.paths = {}
        self.canvas.grasp_plan = {}
        self.files = []
        self.indices = []
        self.info.setText("等待点云")
        self.reason.hide()
        self.canvas.update()

    def seek(self, seconds=None):
        if not self.directory:
            return
        folder = self.directory / "map"
        if not folder.is_dir() or folder.is_symlink():
            return
        if self.modified != folder.stat().st_mtime_ns:
            self.modified = folder.stat().st_mtime_ns
            self.files = sorted(
                f
                for f in folder.glob("*.npz")
                if f.stem.isdigit() and not f.is_symlink()
            )
            self.indices = [int(f.stem) for f in self.files]
        if not self.files:
            return
        n = (
            -1
            if seconds is None
            else max(0, bisect_right(self.indices, round(seconds * HZ)) - 1)
        )
        path = self.files[n]
        if path == self.loaded:
            return
        try:
            frame, paths, replay = read_frame(path, self.canvas.planner.kin)
        except (ValueError, KeyError, OSError):
            self.info.setText("读取地图失败")
            return
        self.loaded = path
        self.canvas.frame, self.canvas.paths = frame, paths
        description = (
            "重建 · 指令轨迹" if replay else "最近规划" if paths else "暂无规划"
        )
        sources = []
        for token, item in frame.items.items():
            primary = SOURCE_NAMES.get(item.get("source"))
            if primary:
                title = "壶" if token == "shaker" else "杯"
                other = [SOURCE_NAMES[s] for s in item.get("sources", ())
                         if s in SOURCE_NAMES and s != item["source"]]
                sources.append(title + " " + "+".join([primary, *other]))
        suffix = "  ·  ".join(sources) or "lift_link"
        self.info.setText(f"{description}   ·   {frame.stamp:.2f} s   ·   {suffix}")
        self.canvas.update()

    def feedback(self, row):
        reason = row.get("error") or ""
        if not reason:
            reason = next(
                (
                    a["result"]
                    for a in row["actions"]
                    if "reached=False" in a.get("result", "")
                ),
                "",
            )
        self.reason.setText(reason.strip().splitlines()[-1] if reason.strip() else "")
        self.reason.setVisible(bool(reason.strip()))
