"""Manual gripper calibration. No camera, model, joint path or automatic sweep."""

import csv
import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from queue import Empty, Queue
from threading import Event

from PyQt5 import QtCore as C
from PyQt5 import QtWidgets as W

from .config import ARMS, GRIPPER_FULL_OPEN, ROOT
from .constraints.base import Constraint
from .constraints.manager import ConstraintManager
from .l0.device import X1, Paused, checkpoint

NAMES = {"left": "左爪", "right": "右爪"}
MAX_AGE = 0.65
STABLE_RANGE = 0.006  # fraction of nominal stroke, only for qualifying samples


class CalibrationSpeed(Constraint):
    """Ramp both opening and closing at up to half a nominal stroke per second."""

    def gripper_target(self, arm, previous, target, elapsed_s):
        step = 0.5 * elapsed_s
        return min(previous + step, max(previous - step, target))


@dataclass(frozen=True)
class Reading:
    sdk: float
    ros: float
    effort: float | None
    stamp: int

    @property
    def ratio(self):
        return self.sdk / GRIPPER_FULL_OPEN


def sample(device):
    readings = {}
    for arm in ARMS:
        raw = float(device.grippers[arm].get_position(timeout=1.5).position)
        frame = device.feedback.read_gripper_frames(arm)[-1]
        if not math.isfinite(raw) or not math.isfinite(frame.position):
            raise ValueError(f"{NAMES[arm]}位置反馈无效")
        readings[arm] = Reading(raw, frame.position, frame.effort, frame.stamp)
    return readings


def stable(history):
    if len(history) < 4 or history[-1][0] - history[0][0] < 0.35:
        return False
    for arm in ARMS:
        values = [data[arm] for _, data in history]
        if any(a.stamp >= b.stamp for a, b in pairwise(values)):
            return False
        for series in ([v.sdk for v in values], [v.ros for v in values]):
            if max(series) - min(series) > STABLE_RANGE * GRIPPER_FULL_OPEN:
                return False
    return True


class Session(C.QThread):
    # A single worker owns all device calls. A revision separates pre-command
    # packets still in the Qt queue from the next settled measurement.
    packet = C.pyqtSignal(int, float, object, bool)
    failed = C.pyqtSignal(str)

    def __init__(self, factory=X1):
        super().__init__()
        self.factory = factory
        self.cancel = Event()
        self.commands = Queue(maxsize=1)

    def run(self):
        try:
            device = self.factory(self.cancel, with_cameras=False)
            try:
                device.begin(self.cancel, constraints=ConstraintManager((CalibrationSpeed(),)))
                device.activate()
                self.poll(device)
            finally:
                device.close()
        except Paused:
            pass
        except Exception as exc:  # noqa: BLE001 - report SDK failures after releasing control.
            self.failed.emit(str(exc) or type(exc).__name__)

    def poll(self, device):
        history = deque(maxlen=4)
        revision = 0
        while not self.cancel.is_set():
            start = time.monotonic()
            data = sample(device)
            if time.monotonic() - start > MAX_AGE or (history and start - history[-1][0] > MAX_AGE):
                history.clear()
            history.append((start, data))
            ready = stable(history) and time.monotonic() - start < MAX_AGE
            self.packet.emit(revision, start, data, ready)
            try:
                next_revision, arm, goal = self.commands.get(timeout=0.15)
            except Empty:
                continue
            checkpoint(self.cancel)
            if not ready or time.monotonic() - start >= MAX_AGE:
                raise RuntimeError("反馈已变化或过期，未下发指令")
            if arm not in ARMS or not 0 <= goal <= 1:
                raise ValueError("夹爪或目标开度无效")
            history.clear()
            last = time.monotonic()

            def verify(command=next_revision):
                nonlocal last
                checkpoint(self.cancel)
                if time.monotonic() - last >= 0.15:
                    last = time.monotonic()
                    self.packet.emit(command, last, sample(device), False)
                    checkpoint(self.cancel)
                    if time.monotonic() - last > MAX_AGE:
                        raise TimeoutError("位置反馈超时，停止后续下发")

            device.command_grippers({arm: goal}, verify=verify)
            revision = next_revision


def save_measurement(path, arm, target, reading, width):
    if not 0 <= width <= 200:
        raise ValueError("请输入 0 至 200 mm 的实测宽度")
    now = datetime.now().astimezone()
    row = [now.isoformat(timespec="milliseconds"), arm, target, reading.sdk, reading.ratio,
           reading.ros, reading.effort, reading.stamp, width]
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(["time", "arm", "command_ratio", "sdk_position", "sdk_ratio",
                             "ros_position", "ros_effort", "ros_stamp_ns", "measured_mm"])
        writer.writerow(row)
    return now.strftime("%H:%M:%S")


STYLE = """
QWidget {font:14px 'Noto Sans CJK SC'; color:#213c40;}
QWidget#window {background:#f1f5f4;}
QFrame#card {background:white; border:1px solid #d5e3df; border-radius:12px;}
QLabel#title {font-size:22px; font-weight:bold;}
QLabel#side {font-size:18px; font-weight:bold;}
QLabel#info {color:#526d70; font-size:13px;}
QLabel#metric {font:bold 26px 'DejaVu Sans Mono'; color:#087462;}
QLabel#status {color:#087462; font-weight:bold;}
QLabel#warning {color:#924422; background:#fff3e7; padding:8px; border-radius:6px;}
QDoubleSpinBox, QLineEdit, QPushButton {border:1px solid #c7d9d6; background:white;
    border-radius:6px; padding:5px 10px; min-height:22px;}
QPushButton:hover {background:#e7f4ef;}
QPushButton#primary {background:#08765f; color:white; border-color:#08765f; font-weight:bold;}
QPushButton#primary:hover {background:#04634f;}
QPushButton#stop {background:#fff3ee; color:#b4361d; border-color:#e5ada1;}
QPushButton:disabled, QPushButton#primary:disabled, QPushButton#stop:disabled {background:#edf2f1;
    color:#879a99; border-color:#d6e1df;}
QTableWidget {background:white; border:none; selection-background-color:#d6eee7; selection-color:#193d39;}
QHeaderView::section {background:#eff5f3; padding:6px; border:none; color:#41605d;}
"""


class Panel(W.QFrame):
    def __init__(self, arm):
        super().__init__(objectName="card")
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)
        head = W.QHBoxLayout()
        head.addWidget(W.QLabel(NAMES[arm], objectName="side"))
        self.sent = W.QLabel("本次未下发", objectName="info")
        head.addStretch()
        head.addWidget(self.sent)
        layout.addLayout(head)
        grid = W.QGridLayout()
        self.raw = W.QLabel("—", objectName="metric")
        self.ratio = W.QLabel("—", objectName="metric")
        for i, (text, widget) in enumerate((("SDK 原始位置", self.raw), ("反馈开度比例", self.ratio))):
            grid.addWidget(W.QLabel(text, objectName="info"), 0, i)
            grid.addWidget(widget, 1, i)
            grid.setColumnStretch(i, 1)
        layout.addLayout(grid)
        self.ros = W.QLabel(objectName="info")
        layout.addWidget(self.ros)
        line = W.QHBoxLayout()
        line.addWidget(W.QLabel("目标开度"))
        self.goal = W.QDoubleSpinBox()
        self.goal.setRange(0, 1)
        self.goal.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
        self.goal.setDecimals(3)
        self.goal.setSingleStep(0.01)
        self.goal.setLocale(C.QLocale.c())
        self.goal.setValue(0.5)
        self.goal.setAlignment(C.Qt.AlignCenter)
        line.addWidget(self.goal, 1)
        self.send = W.QPushButton(f"下发到{NAMES[arm]}", objectName="primary")
        line.addWidget(self.send)
        layout.addLayout(line)
        presets = W.QHBoxLayout()
        for value in (0, 0.25, 0.5, 0.75, 1):
            button = W.QPushButton(f"{value:.2f}")
            button.clicked.connect(lambda checked, x=value: self.goal.setValue(x))
            presets.addWidget(button)
        layout.addLayout(presets)
        self.record = W.QPushButton(f"记录{NAMES[arm]}实测宽度")
        layout.addWidget(self.record)
        self.display(None, None)

    def display(self, reading, sent):
        self.sent.setText("本次未下发" if sent is None else f"上次下发   {sent:.3f}")
        self.raw.setText("—" if reading is None else f"{reading.sdk:.5f}")
        self.ratio.setText("—" if reading is None else f"{reading.ratio:.4f}")
        position = "—" if reading is None else f"{reading.ros:.5f}"
        effort = "—" if reading is None or reading.effort is None else f"{reading.effort:.4f}"
        self.ros.setText(f"ROS 位置   {position}         effort   {effort}")


class Window(W.QWidget):
    def __init__(self, factory=X1, folder=ROOT / "logs"):
        super().__init__(objectName="window")
        self.setWindowTitle("X1 RUA · 夹爪开度标定")
        self.setStyleSheet(STYLE)
        self.resize(900, 720)
        self.factory = factory
        self.path = folder / f"gripper-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
        self.session = self.last = self.pending = None
        self.sent = {}
        self.revision = 0
        self.closing = False
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        bar = W.QHBoxLayout()
        bar.addWidget(W.QLabel("夹爪开度标定", objectName="title"))
        bar.addStretch()
        self.connect_btn = W.QPushButton("连接并接管 X1", objectName="primary")
        self.connect_btn.clicked.connect(self.start)
        self.stop = W.QPushButton("停止并断开   Esc", objectName="stop")
        self.stop.clicked.connect(self.disconnect_device)
        W.QShortcut("Esc", self, activated=self.disconnect_device)
        bar.addWidget(self.connect_btn)
        bar.addWidget(self.stop)
        layout.addLayout(bar)
        layout.addWidget(W.QLabel(
            "仅空爪操作，无自动避障。下发前移开手和量具。Esc 停止后续下发，无法撤回已接收的指令。",
            objectName="warning",
        ))
        self.status = W.QLabel("未连接", objectName="status")
        self.status.setTextFormat(C.Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        cards = W.QHBoxLayout()
        cards.setSpacing(14)
        self.panels = {}
        for arm in ARMS:
            panel = self.panels[arm] = Panel(arm)
            panel.send.clicked.connect(lambda checked, side=arm: self.move(side))
            panel.record.clicked.connect(lambda checked, side=arm: self.measure(side))
            cards.addWidget(panel)
        layout.addLayout(cards)
        layout.addWidget(W.QLabel(
            f"预设按钮只填入目标，可手动输入 0 到 1。0 全闭，1 全开。反馈开度比例 = SDK 原始位置 ÷ {GRIPPER_FULL_OPEN}。",
            objectName="info",
        ))
        layout.addWidget(W.QLabel("测量记录", objectName="side"))
        self.table = W.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ["记录时间", "夹爪", "指令比例", "SDK 原值", "反馈比例", "ROS effort", "手测 (mm)"]
        )
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        layout.addWidget(self.table, 1)
        file_label = W.QLabel(f"逐条保存至  {self.path}", objectName="info")
        file_label.setTextInteractionFlags(C.Qt.TextSelectableByMouse)
        layout.addWidget(file_label)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)
        self.refresh()

    def start(self):
        if self.session or W.QMessageBox.question(
            self, "接管 X1", "将申请独占控制并切换到 SDK 控制模式。请确认双爪空载，周围已清空。\n"
            "连接时不会发送位置指令。是否继续？", W.QMessageBox.Yes | W.QMessageBox.No, W.QMessageBox.No,
        ) != W.QMessageBox.Yes:
            return
        self.revision = 0
        self.status.setText("连接中，等待 SDK 控制权和双爪反馈…")
        self.session = Session(self.factory)
        self.session.packet.connect(self.receive)
        self.session.failed.connect(self.error)
        self.session.finished.connect(self.ended)
        self.refresh()
        self.session.start()

    def error(self, message):
        self.status.setText(f"连接或控制异常，已停止后续下发。{message[:300]}")
        self.session.cancel.set()
        self.refresh()

    def disconnect_device(self):
        if self.session:
            self.session.cancel.set()
            self.status.setText("正在停止后续下发并断开…")
            self.refresh()

    def ended(self):
        self.session.deleteLater()
        self.session = self.last = self.pending = None
        self.sent.clear()
        if self.status.text().startswith("正在停止"):
            self.status.setText("已断开")
        self.refresh()
        if self.closing:
            self.close()

    def receive(self, revision, stamp, data, ready):
        if revision != self.revision or not self.session or self.session.cancel.is_set():
            return
        self.last = (stamp, data, ready)
        if ready and self.pending:
            arm, goal = self.pending
            self.sent[arm] = goal
            self.pending = None
        self.refresh()

    def fresh(self):
        return bool(self.session and not self.session.cancel.is_set() and self.last
                    and time.monotonic() - self.last[0] <= MAX_AGE)

    def ready(self):
        return self.fresh() and self.last[2] and not self.pending

    def refresh(self):
        self.connect_btn.setEnabled(self.session is None)
        self.stop.setEnabled(bool(self.session and not self.session.cancel.is_set()))
        fresh = self.fresh()
        ready = self.ready()
        if self.session and not self.session.cancel.is_set() and self.last:
            if not fresh:
                self.status.setText("反馈已过期，等待新数据…")
            elif self.pending:
                self.status.setText(f"{NAMES[self.pending[0]]}调节至 {self.pending[1]:.3f}，等待反馈稳定…")
            elif ready:
                self.status.setText("已接管  ·  反馈稳定，请核对实物停稳后再测量")
            else:
                self.status.setText("已接管  ·  等待双爪反馈稳定…")
        for arm, panel in self.panels.items():
            panel.display(self.last[1][arm] if fresh else None, self.sent.get(arm))
            panel.send.setEnabled(ready)
            panel.record.setEnabled(ready and arm in self.sent)

    def move(self, arm):
        if not self.ready():
            return
        goal = self.panels[arm].goal.value()
        if W.QMessageBox.question(
            self, f"确认调节{NAMES[arm]}", f"将{NAMES[arm]}开度设为 {goal:.3f}。\n"
            "请确认空爪，手、量具和其他物品已离开夹爪行程。", W.QMessageBox.Yes | W.QMessageBox.No,
            W.QMessageBox.No,
        ) != W.QMessageBox.Yes or not self.ready():
            return
        self.revision += 1
        self.pending = (arm, goal)
        self.refresh()
        self.session.commands.put_nowait((self.revision, arm, goal))

    def measure(self, arm):
        if not self.ready() or arm not in self.sent:
            return
        before = self.last[1][arm]
        target = self.sent[arm]
        value, ok = W.QInputDialog.getText(
            self, f"{NAMES[arm]} · 记录测量", f"指令 {target:.3f}    SDK {before.sdk:.5f}\n"
            "确认夹爪停稳后，输入指垫内侧净宽 (mm)",
        )
        if not ok:
            return
        if not self.ready() or abs(self.last[1][arm].ratio - before.ratio) > STABLE_RANGE:
            W.QMessageBox.warning(self, "未保存", "反馈已变化或过期，请重新测量。")
            return
        reading = self.last[1][arm]
        try:
            width = float(value)
            stamp = save_measurement(self.path, arm, target, reading, width)
        except (ValueError, OSError) as exc:
            W.QMessageBox.warning(self, "未保存", str(exc))
            return
        self.table.insertRow(0)
        effort = "—" if reading.effort is None else f"{reading.effort:.4f}"
        for i, text in enumerate((stamp, NAMES[arm], f"{target:.3f}", f"{reading.sdk:.5f}",
                                  f"{reading.ratio:.4f}", effort, f"{width:.2f}")):
            item = W.QTableWidgetItem(text)
            item.setTextAlignment(C.Qt.AlignCenter)
            self.table.setItem(0, i, item)
        self.table.scrollToTop()

    def closeEvent(self, event):
        if self.session:
            self.closing = True
            self.disconnect_device()
            event.ignore()
        else:
            event.accept()


def launch():
    app = W.QApplication([])
    app.setStyle("Fusion")
    window = Window()
    window.show()
    app.exec()
