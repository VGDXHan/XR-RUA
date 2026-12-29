"""Single-window task console. Qt owns painting, the worker owns each robot session."""

import faulthandler
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .agent.inbox import Inbox
from .chat_icons import icon
from .config import ARMS, CAMS, LIFT_REFERENCE_M, ROOT
from .conversation import Conversation
from .execution_panel import (
    ExecutionPanel,
    Line,
    Prompt,
    read_history,
)
from .l0.device import X1, Paused, checkpoint
from .l0.geometry import MARGIN
from .l0.kinematics import X1BimanualKinematics
from .l1.scene import MAX_AGE
from .live_views import PerceptionPanel, Picture, Selector
from .manual import (
    GRIP_NAMES,
    HOME_DELAY_S,
    RELEASE_DELAY_S,
    delayed_release,
    home,
    release_then_home,
)
from .model import MODEL_LABELS, configured_key, is_gpt, selected_model
from .restore import restore_session
from .runtime import Engines, run
from .status_bar import BAD, OFF, OK, SLOW, StatusBar, grip
from .task_state import STATE_FILE
from .tasks.catalog import COCKTAIL
from .trace_view import TraceView

STYLE = """
QWidget { color:#202928; font-family:'Noto Sans CJK SC'; font-size:14px;
          selection-background-color:#cde8dd; selection-color:#16382c; }
QMainWindow, QWidget#sidebar, QFrame#terminal { background:#fcfcfa; }
QFrame#vision { background:qlineargradient(x1:0,y1:0,x2:1,y2:0.6,stop:0 #f3f5f4,stop:0.62 #e3e7e6,stop:1 #e8ebea); }
QSplitter#workbench::handle { background:#cbd2cf; }
QSplitter#workbench::handle:hover, QSplitter#workbench::handle:pressed { background:#116857; }
QFrame#cameras { background:qlineargradient(x1:0,y1:0,x2:0.5,y2:1,stop:0 #37403f,stop:1 #1c2020);
                 border:1px solid #141c1b; border-radius:16px; }
QFrame#conversationHead { border-bottom:1px solid #e6e8e6; }
QLabel#agentTitle { font-size:19px; font-weight:bold; }
QLabel#brand { font-size:17px; font-weight:bold; }
QLabel#sub { color:#586460; font-size:13px; }
QLabel#foot, QLabel#status[idle=true] { color:#586460; font-size:16px; }
QLabel#status, QLabel#spinner { color:#116857; font-size:16px; }
QPushButton, QComboBox { background:white; border:1px solid #cbd3d1; border-radius:7px;
                         padding:5px 10px; font-size:13px; min-height:22px; }
QPushButton:hover { background:#edf3f1; }
QPushButton:pressed { background:#e2ece8; }
QPushButton:disabled { color:#87918e; background:#eff1f0; border-color:#d8dcda; }
QPushButton:focus { border-color:#458c7c; }
QPushButton::menu-indicator { width:0; height:0; }
QComboBox#selector { padding-right:23px; }
QComboBox#selector::drop-down { border:none; width:0; }
QComboBox QAbstractItemView { background:white; selection-background-color:#e2f2ed; selection-color:#153e34; }
QFrame#panel QPushButton { border-radius:9px; padding:6px 12px; min-height:24px; }
QFrame#panel QPushButton#hardware {
    background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 white,stop:0.7 #f9faf9,stop:1 #f0f2f1);
}
QFrame#panel QPushButton#hardware:hover { background:white; border-color:#93a6a0; }
QFrame#panel QPushButton#hardware:pressed { background:#e2ece8; }
QFrame#panel QPushButton#hardware:disabled { background:#f1f3f2; color:#88928f; }
QFrame#panel QPushButton#pause { color:#9d3826; border-color:#d8a595;
    background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #fff9f6,stop:1 #f9e5dc); }
QFrame#panel QPushButton#pause:hover { background:#ffe0d5; }
QFrame#panel QPushButton#pause[active=true] { color:white; background:#ba402b; border-color:#9e3320; }
QFrame#panel QPushButton#pause[active=true]:hover { background:#a93019; }
QFrame#panel QPushButton#plain { color:#475452; background:transparent; padding:6px 4px; border:none; }
QFrame#panel QPushButton#plain:disabled { color:#88928f; }
QFrame#panel QPushButton#plain:hover { background:#d9e1de; }
QPlainTextEdit { font:13px 'DejaVu Sans Mono'; background:white; color:#334c49; border:none; }
QScrollBar:vertical { background:transparent; width:7px; }
QScrollBar::handle:vertical { background:#c2cbc8; border-radius:3px; min-height:26px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical { height:0px; }
QFrame#composer { background:white; border:1px solid #d6dcd9; border-radius:15px; }
QFrame#composer[editing=true] { border-color:#7eb3a6; }
QTextEdit#prompt { background:transparent; border:none; padding:0; font-size:18px; color:#202928; }
QPushButton#tool, QPushButton#new, QPushButton#add { border:none; background:transparent;
    padding:4px; border-radius:8px; min-height:24px; color:#475452; font-size:16px; }
QPushButton#new { padding:4px 8px; }
QPushButton#add { border:1px solid #d8dddb; border-radius:16px; min-height:30px; padding:0; }
QPushButton#tool:hover, QPushButton#new:hover, QPushButton#add:hover { background:#edf1ef; }
QPushButton#tool:checked { background:#e1efea; }
QPushButton#new:disabled { color:#a9b3b7; }
QPushButton#send { background:#116857; border:none; border-radius:18px; min-height:36px; padding:0; }
QPushButton#send:hover { background:#157e69; }
QPushButton#send[stopping=true] { background:#ba402b; }
QPushButton#send:disabled { background:#e8eeeb; }
QFrame#composer QComboBox#selector { background:white; border:none; font-size:16px; color:#475452; }
QFrame#composer QComboBox#selector:hover { background:#edf1ef; }
QMenu { background:white; border:1px solid #dce5e4; padding:6px; }
QMenu::item { padding:8px 20px; border-radius:6px; }
QMenu::item:selected { background:#eaf6f2; }
QMenu::item:disabled { color:#a9b3b7; }
"""
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
# run.sh gives the ROS environment its own data folders, which hides the fonts of the user.
FONTS = Path.home() / ".local/share/fonts/MapleMono-NF-CN"


def label(text, style="sub"):
    w = W.QLabel(text)
    w.setObjectName(style)
    w.setTextFormat(Qt.PlainText)
    return w


def measure(device):
    """Joints with the recent gripper frames, where the device has them."""
    read = getattr(device, "state_with_grippers", None)
    return read() if read else (device.state(), {})


def set_property(widget, name, value):
    """Change a property that the style sheet looks at."""
    if widget.property(name) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


def log_error():
    """A logging failure must not prevent a worker signalling completion to Qt."""
    try:
        with (ROOT / "logs/errors.log").open("a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
    except OSError:
        traceback.print_exc()


def box(parent, margin=0, spacing=12, horizontal=False):
    layout = (W.QHBoxLayout if horizontal else W.QVBoxLayout)(parent)
    layout.setContentsMargins(margin, margin, margin, margin)
    layout.setSpacing(spacing)
    return layout


def load_conversation(root, session_id):
    conversation = Conversation(root, session_id)
    return conversation, read_history(conversation)


class SessionPicker(W.QDialog):
    """Read the index and then only the chosen conversation on the transcript worker."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("历史对话")
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)
        self.setStyleSheet("QDialog { background:#fcfcfa; border:1px solid #d6dcd9; }")
        self.resize(min(parent.talk.width(), 520), parent.talk.height())
        self.move(parent.talk.mapToGlobal(C.QPoint()))
        self.reader = parent.records.reader
        self.current = parent.conversation.id
        self.loaded = None
        self.items = W.QTreeWidget()
        self.items.setStyleSheet("""
            QTreeWidget { background:#fcfcfa; border:none; font-size:13px; }
            QHeaderView::section { color:#65706e; background:#fcfcfa; padding:8px;
                                   border:none; border-bottom:1px solid #dce3df; font-size:12px; }
            QTreeWidget::item { padding:11px 8px; }
            QTreeWidget::item:hover { background:#edf1ef; }
            QTreeWidget::item:selected { background:#d7f1e4; color:#16382c; }
        """)
        self.items.setRootIsDecorated(False)
        self.items.setHeaderLabels(["会话", "任务数", "最近更新"])
        header = self.items.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, W.QHeaderView.Stretch)
        for col in (1, 2):
            header.setSectionResizeMode(col, W.QHeaderView.ResizeToContents)
        self.hint = label("正在读取会话列表…")
        self.hint.setWordWrap(True)
        self.open_btn = W.QPushButton("打开")
        self.open_btn.setEnabled(False)
        cancel = W.QPushButton("取消")
        cancel.clicked.connect(self.reject)
        self.open_btn.clicked.connect(self.open_selected)
        self.items.itemActivated.connect(self.open_selected)
        self.items.currentItemChanged.connect(
            lambda item: self.open_btn.setEnabled(bool(item and item.data(0, Qt.UserRole) != self.current))
        )
        body = box(self, 14)
        body.addWidget(label("历史对话", "agentTitle"))
        body.addWidget(self.items)
        buttons = box(None, horizontal=True)
        buttons.addWidget(self.hint, 1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.open_btn)
        body.addLayout(buttons)
        self.job = self.reader.submit(Conversation.list_sessions, ROOT / "logs")
        self.timer = C.QTimer(self, interval=30)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()

    def refresh(self):
        if not self.job.done():
            return
        self.timer.stop()
        if error := self.job.exception():
            self.hint.setText(f"读取失败，{error}")
            return
        if not self.items.isEnabled():
            self.loaded = self.job.result()
            self.accept()
            return
        for session in self.job.result():
            name = ("当前 · " if session["id"] == self.current else "") + session["title"]
            updated = session["updated"].replace("T", " ")[:19]
            item = W.QTreeWidgetItem([name, str(session["task_count"]), updated])
            item.setTextAlignment(1, Qt.AlignCenter)
            item.setToolTip(0, name)
            item.setData(0, Qt.UserRole, session["id"])
            self.items.addTopLevelItem(item)
        self.hint.setText("打开会话会保留当前机器人状态。" if self.items.topLevelItemCount() else "还没有历史对话。")

    def open_selected(self):
        if not self.open_btn.isEnabled():
            return
        self.items.setEnabled(False)
        self.open_btn.setEnabled(False)
        self.hint.setText("正在读取对话记录…")
        session_id = self.items.currentItem().data(0, Qt.UserRole)
        self.job = self.reader.submit(load_conversation, ROOT / "logs", session_id)
        self.timer.start()


class Window(W.QMainWindow):
    session_started = C.pyqtSignal(object)
    note = C.pyqtSignal(str)
    overlay = C.pyqtSignal(str, object)
    connected = C.pyqtSignal(object, object)
    height_changed = C.pyqtSignal(float)
    release_status = C.pyqtSignal(str)
    check_height = C.pyqtSignal(float)
    failed = C.pyqtSignal(str)
    finished = C.pyqtSignal(str)
    holding_notice = C.pyqtSignal(object, str)
    routes_changed = C.pyqtSignal()

    def __init__(self, *, preload=True, auto_connect=True):
        super().__init__()
        # Dispose of the GL widget with its window, not during a later window's paint.
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.device = None
        self.connecting = False
        self.engines = Engines()
        self.model_name = selected_model()
        self.session_keys = {}
        self.cancel = threading.Event()
        self.closing = self.busy = False
        self.inbox = None  # to the running task
        self.conversation = Conversation(ROOT / "logs")
        self.spec = COCKTAIL
        self.height_m = None
        self.setWindowTitle(f"X1 调酒师 · 碰撞阈值 {MARGIN * 1000:g} mm")
        screen = W.QApplication.primaryScreen().availableGeometry()
        self.resize(min(1640, max(970, screen.width() - 60)), min(1000, max(650, screen.height() - 76)))
        self.setMinimumSize(970, 650)
        self.incoming = deque(maxlen=1)
        self.poses = ThreadPoolExecutor(max_workers=2, thread_name_prefix="x1-pose")
        self.route_draws = {}
        self.pose = self.looking = self.viewing = None
        self.display = None
        self.measured = None  # joints and gripper frames, or why there are none
        self.splitter = W.QSplitter(Qt.Horizontal, objectName="workbench")
        self.splitter.setHandleWidth(1)
        self.splitter.setChildrenCollapsible(False)
        self.setCentralWidget(self.splitter)
        self.vision = W.QFrame(objectName="vision")
        views = box(self.vision, spacing=0)
        views.setContentsMargins(16, 0, 16, 0)
        self.brand = box(None, spacing=9, horizontal=True)
        self.brand.setContentsMargins(4, 10, 0, 10)
        badge = label("")
        mark = G.QIcon(str(Path(__file__).with_name("assets") / "wordmark.svg"))
        badge.setPixmap(mark.pixmap(72, 30))
        badge.setAccessibleName("X1")
        self.brand.addWidget(badge)
        self.brand.addWidget(label("调酒工作台", "brand"))
        self.status = StatusBar()
        self.status.setMinimumWidth(270)
        self.brand.addWidget(self.status, 1)
        views.addLayout(self.brand)

        self.camera_frame = W.QFrame(objectName="cameras")
        cameras = box(self.camera_frame, 4, 5, horizontal=True)
        self.panes = dict(zip(CAMS, map(Picture, ("头部相机", "左腕相机", "右腕相机"))))
        for pane in self.panes.values():
            pane.clicked.connect(pane.enlarge)
        cameras.addWidget(self.panes["head"], 70)
        wrists = box(None, spacing=5)
        for c in CAMS[1:]:
            wrists.addWidget(self.panes[c])
        cameras.addLayout(wrists, 30)
        stage = box(None, spacing=14)
        stage.addWidget(self.camera_frame, 44)
        self.perception = PerceptionPanel(X1BimanualKinematics())
        self.perception.zoom.toggled.connect(self.camera_frame.setHidden)
        stage.addWidget(self.perception, 56)
        views.addLayout(stage, 1)
        self.manual = self.build_controls()
        views.addWidget(self.manual)
        self.talk = self.build_conversation()
        self.talk.setMinimumWidth(380)
        self.sidebar = W.QWidget(objectName="sidebar")
        box(self.sidebar, spacing=0).addWidget(self.talk)
        self.splitter.addWidget(self.vision)
        self.splitter.addWidget(self.sidebar)
        self.splitter.setSizes([self.width() * 55 // 100, self.width() * 45 // 100])
        self.splitter.handle(1).setToolTip("拖动调整左右宽度")
        W.QApplication.instance().installEventFilter(self)
        self.note.connect(self.log)
        self.overlay.connect(self.draw_result)
        self.connected.connect(self.switch)
        self.height_changed.connect(self.show_height)
        self.release_status.connect(self.show_release_status)
        self.check_height.connect(self.confirm_height, Qt.BlockingQueuedConnection)
        self.failed.connect(self.records.problem)
        self.finished.connect(self.done)
        self.holding_notice.connect(self.show_notice)
        self.routes_changed.connect(self.show_routes, Qt.QueuedConnection)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.timeout.connect(self.show_elapsed)
        self.slow = C.QTimer(self)
        self.slow.timeout.connect(self.show_status)
        self.slow.start(300)
        self.show_status()
        self.timer.start(90)
        if preload:
            self.change_model()
        if auto_connect:
            self.toggle()

    def build_controls(self):
        """What the user does to the robot by hand, below what the robot sees."""
        panel = W.QFrame(objectName="panel")
        row = box(panel, spacing=8, horizontal=True)
        row.setContentsMargins(1, 16, 1, 17)
        lift = label("")
        lift.setPixmap(icon("lift").pixmap(16, 16))
        self.hint = label("升降台 —")
        self.lift_reference_btn = W.QPushButton("调整", objectName="plain")
        self.lift_reference_btn.setToolTip(f"升降柱回到使用高度 {LIFT_REFERENCE_M:.3f} m，双臂和夹爪不动。")
        self.lift_reference_btn.clicked.connect(self.move_lift)
        self.lift_reference_btn.hide()
        self.connect_btn = W.QPushButton(icon("power"), "连接", objectName="plain")
        self.connect_btn.clicked.connect(self.toggle)
        self.home_btn = W.QPushButton(icon("home"), "归位", objectName="hardware")
        self.home_btn.setToolTip(f"Home · 双臂归位、闭合空爪，再回到使用高度 {LIFT_REFERENCE_M:.3f} m。")
        self.home_btn.clicked.connect(self.move_home)
        self.release_btn = W.QPushButton(icon("grip"), "松爪", objectName="hardware")
        self.release_btn.setToolTip(
            f"选择左爪、右爪或双爪，{RELEASE_DELAY_S} 秒倒计时结束后张开，可选自动 Home。按 Esc 可取消。"
        )
        self.release_btn.clicked.connect(self.choose_release)
        self.pause = W.QPushButton(icon("pause", BAD), "暂停  Esc", objectName="pause")
        self.pause.clicked.connect(self.stop)
        self.pause.setToolTip("取消当前操作，丢弃待发送动作。已下发的指令无法撤回。")
        for item in (lift, self.hint, self.lift_reference_btn, self.connect_btn):
            row.addWidget(item)
        row.addStretch(1)
        for btn in (self.home_btn, self.release_btn, self.pause):
            row.addWidget(btn)
        for btn in (self.lift_reference_btn, self.home_btn, self.release_btn):
            btn.setEnabled(False)
        return panel

    def build_conversation(self):
        """The conversation, the state of the work, the text box and the small print."""
        panel = W.QFrame(objectName="terminal")
        layout = box(panel, spacing=0)
        bar = W.QFrame(objectName="conversationHead")
        bar.setFixedHeight(64)
        head = self.header = box(bar, spacing=6, horizontal=True)
        head.setContentsMargins(20, 0, 20, 0)

        def button(name, tip, text=""):
            btn = W.QPushButton(icon(name), text, objectName="new" if text else "tool")
            size = 16 if text else 18
            btn.setIconSize(C.QSize(size, size))
            btn.setMinimumWidth(34)
            btn.setToolTip(tip)
            btn.setAccessibleName(tip or text)
            btn.setCursor(Qt.PointingHandCursor)
            return btn

        self.history_btn = button("history", "", "历史对话")
        self.history_btn.clicked.connect(self.choose_conversation)
        head.addWidget(self.history_btn)
        head.addStretch(1)
        self.new_btn = button("plus", "新建空白会话，保留当前机器人状态", "新会话")
        self.new_btn.clicked.connect(self.new_conversation)
        head.addWidget(self.new_btn)
        self.focus_btn = button("focus", "切换专注模式")
        self.focus_btn.setCheckable(True)
        self.focus_btn.toggled.connect(self.focus_mode)
        head.addWidget(self.focus_btn)
        settings = button("settings", "设置与日志")
        head.addWidget(settings)
        layout.addWidget(bar)
        body = box(None, spacing=8)
        body.setContentsMargins(24, 0, 24, 18)
        layout.addLayout(body, 1)
        self.records = ExecutionPanel()
        self.records.setMaximumBlockCount(420)
        self.session_started.connect(self.records.open_session)
        self.records.settled.connect(self.done)
        body.addWidget(self.records, 1)
        line = box(None, spacing=0, horizontal=True)
        self.spinner = label("", "spinner")
        self.spinner.hide()
        self.state = label("未连接", "status")
        self.state.setProperty("idle", True)
        self.elapsed = Line("foot")
        line.addWidget(self.spinner)
        line.addWidget(self.state)
        line.addWidget(self.elapsed, 1)
        body.addLayout(line)
        self.composer = W.QFrame(objectName="composer")
        entry = box(self.composer, 13, 8)
        self.prompt = Prompt()
        self.prompt.setPlaceholderText("输入指令…")
        self.prompt.setToolTip("回车发送，Shift + 回车换行")
        self.prompt.textChanged.connect(self.update_send)
        entry.addWidget(self.prompt)
        models = box(None, spacing=8, horizontal=True)
        more = button("plus", "更多操作")
        more.setObjectName("add")
        more.setFixedSize(33, 33)
        menu = W.QMenu(more)
        more.setMenu(menu)
        for text in self.records.examples:
            menu.addAction(text, partial(self.draft, text))
        self.records.draft.connect(self.draft)
        models.addWidget(more)
        self.model_selector = Selector()
        self.model_selector.setAccessibleName("选择模型")
        for model, name in MODEL_LABELS.items():
            self.model_selector.addItem(name, model)
        self.model_selector.setCurrentIndex(self.model_selector.findData(self.model_name))
        self.model_selector.currentIndexChanged.connect(self.change_model)
        models.addWidget(self.model_selector)
        models.addStretch()
        self.send_btn = W.QPushButton(objectName="send")
        self.send_btn.setFixedSize(36, 36)
        self.send_btn.setIconSize(C.QSize(19, 19))
        self.send_btn.setCursor(Qt.PointingHandCursor)
        self.send_btn.clicked.connect(self.send_or_stop)
        self.update_send()
        models.addWidget(self.send_btn)
        entry.addLayout(models)
        body.addWidget(self.composer)
        options = W.QMenu(settings)
        settings.setMenu(options)
        self.key_btn = W.QPushButton("API Key", objectName="tool")
        self.key_btn.clicked.connect(options.close)
        self.key_btn.clicked.connect(self.edit_key)
        key = W.QWidgetAction(options)
        key.setDefaultWidget(self.key_btn)
        options.addAction(key)
        code = options.addAction("显示工具代码")
        code.setCheckable(True)
        code.setChecked(self.records.code_visible)
        code.triggered.connect(self.records.show_code)
        self.records.code_changed.connect(code.setChecked)
        readings = options.addAction("展开双臂实测")
        readings.setCheckable(True)
        readings.toggled.connect(self.records.show_measurements)
        raw = options.addAction("原始日志")
        raw.setCheckable(True)
        raw.triggered.connect(self.records.show_raw)
        self.records.pages.currentChanged.connect(lambda i: raw.setChecked(i == 1))
        options.addAction("模型日志", self.show_traces)
        self.back = W.QPushButton("返回对话", objectName="tool")
        self.back.clicked.connect(lambda: self.records.show_raw(False))
        self.back.hide()
        self.records.pages.currentChanged.connect(lambda i: self.back.setVisible(i == 1))
        line.addWidget(self.back)
        return panel

    def focus_mode(self, enabled):
        if enabled:
            self.header.insertWidget(self.header.indexOf(self.new_btn), self.status, 2)
            self.talk.layout().addWidget(self.manual)
        else:
            self.brand.addWidget(self.status, 1)
            self.vision.layout().addWidget(self.manual)
        self.vision.setVisible(not enabled)
        self.talk.setMinimumWidth(806 if enabled else 380)
        self.talk.setMaximumWidth(806 if enabled else W.QWIDGETSIZE_MAX)
        self.sidebar.layout().setAlignment(self.talk, Qt.AlignHCenter if enabled else Qt.Alignment())

    def draft(self, text):
        self.prompt.insertPlainText(text)
        self.prompt.setFocus()

    def update_send(self):
        has_text = bool(self.prompt.toPlainText().strip())
        stopping = self.busy and (self.inbox is None or not has_text or self.cancel.is_set())
        self.stopping = stopping
        self.send_btn.setEnabled(stopping or has_text)
        set_property(self.send_btn, "stopping", stopping)
        color = "white" if self.send_btn.isEnabled() else "#697c76"
        self.send_btn.setIcon(icon("stop" if stopping else "send", color))
        tip = "暂停当前操作 (Esc)" if stopping else "发送 (Enter)"
        self.send_btn.setToolTip(tip)
        self.send_btn.setAccessibleName(tip)

    def send_or_stop(self):
        if self.stopping:
            self.stop()
        else:
            self.submit_text()

    def new_conversation(self):
        if not (self.busy or self.closing):
            self.replace_conversation(Conversation(ROOT / "logs"), [])

    def choose_conversation(self):
        if self.busy or self.closing:
            return
        picker = SessionPicker(self)
        if picker.exec():
            self.replace_conversation(*picker.loaded)
        picker.deleteLater()

    def replace_conversation(self, conversation, history):
        """Only the dialogue changes. The live device and its measurements stay attached."""
        if self.busy or self.closing:
            return
        self.save_scene()
        self.conversation.close()
        self.conversation = conversation
        self.prompt.reset(self.records.restore(history))
        self.converse()
        self.state.setText("就绪" if self.device else "未连接")
        if physical := getattr(self.device, "physical", None):
            for alert in physical.alerts():
                self.records.write(alert, "error")
        self.prompt.setFocus()
        self.review_selected()

    def save_scene(self):
        physical = getattr(self.device, "physical", None)
        if getattr(physical, "scene", None) is not None:
            self.conversation.checkpoint(physical)

    def review_selected(self):
        chat, device = self.conversation, self.device
        if self.busy or self.closing or not chat.needs_review or device is None:
            return
        model = self.engines.policy
        if model is None:
            self.log(f"历史记录已打开。配置 {self.model_name} 后复核上次现场。")
            return

        def review():
            result = restore_session(chat, device, model, self.cancel, self.note.emit)
            self.note.emit(result)
            return "就绪"

        self.submit(review, "正在恢复会话")

    def show_notice(self, device, text):
        if device is self.device and not self.closing:
            self.records.log(text)
            self.records.write(text, "error")
            self.records.show_raw(False)
            self.records.follow.setChecked(True)
            W.QApplication.alert(self)

    def submit_text(self):
        """The one text box holds the instruction, and remarks while it is carried out."""
        text = self.prompt.toPlainText().strip()
        if not text:
            return
        if reason := self.held():
            self.records.write(reason)
            return
        self.prompt.clear()
        self.prompt.keep(text)
        if self.inbox is None:
            return self.start(text)
        self.records.say(text)
        self.inbox.send(text)

    def held(self):
        """Why a message cannot be sent now. Empty when it can."""
        if self.inbox is not None:
            return "正在暂停，结束后再发送。" if self.cancel.is_set() else ""
        if self.busy or self.closing:
            return "等当前操作结束后再发送。"
        if self.device is None or not self.device.live:
            return "请先连接机器人，再发送指令。"
        if self.engines.policy is None:
            return f"请先点右上角设置中的 API Key 配置{self.provider}密钥，再发送指令。"
        return ""

    def converse(self):
        """Turn the text box over to remarks on this instruction, or back to a new one."""
        self.prompt.setPlaceholderText("输入指令…" if self.inbox is None else "补充一句，回车发送")

    @property
    def provider(self):
        return "OpenAI" if is_gpt(self.model_name) else "智谱"

    def change_model(self):
        self.model_name = self.model_selector.currentData()
        variable = "OPENAI_API_KEY" if is_gpt(self.model_name) else "BIGMODEL_API_KEY"
        self.key_btn.setToolTip(f"设置本次工作台的 {self.provider} 密钥，启动时可读取 {variable}。")
        key = self.session_keys.get(self.provider)
        self.apply_key(configured_key(self.model_name) if key is None else key)

    def apply_key(self, key):
        try:
            self.engines.configure(key, model=self.model_name)
        except ValueError as exc:
            self.records.problem(str(exc))
            key = ""
        self.session_keys[self.provider] = key
        ready = self.engines.policy is not None
        if physical := getattr(self.device, "physical", None):
            physical.model = self.engines.policy
        if ready:
            self.log(f"已配置 {self.model_name}。")
        else:
            self.log(f"点击 API Key 配置{self.provider}密钥。连接和手动操作无需密钥。")
        self.controls(self.busy)
        self.review_selected()

    def edit_key(self):
        if self.busy or self.closing:
            return
        key, ok = W.QInputDialog.getText(
            self, self.model_name, f"{self.provider} API Key（仅本次有效，留空清除）", W.QLineEdit.Password
        )
        if ok:
            self.apply_key(key)

    def draw_result(self, cam, rgb):
        if self.device is not None and self.busy and not self.cancel.is_set():
            pane = self.panes[cam]
            pane.display(rgb, overlay=True, caption=pane.name + "  ·  工具快照")

    def clear_views(self, *, reset_cameras=False):
        # Rotate the mailbox: a delayed callback from the old session cannot enter a new one.
        self.incoming = deque(maxlen=1)
        self.looking = self.viewing = None
        self.route_draws.clear()
        self.perception.source.setCurrentIndex(0)
        if reset_cameras or self.perception.packet is not None:
            self.perception.receive(None, expired=not reset_cameras)
        for pane in self.panes.values():
            pane.overlay_until = 0
            if reset_cameras:
                pane.display(None)

    def update_perception(self, cameras):
        panel = self.perception
        if self.display is not None:
            packet = self.display.live
            self.show_station(cameras, packet)
            return packet
        packet = self.incoming.pop() if self.incoming else panel.packet
        panel.refresh_frame(packet, getattr(cameras, "after_motion", 0.0))
        return panel.packet

    def show_pose(self):
        """The arms and grippers. Reading a gripper can wait for a sample, so it stays off the Qt thread."""
        if self.pose is not None:
            if not self.pose.done():
                return
            self.measured = self.pose.result() if self.pose.exception() is None else self.pose.exception()
            if isinstance(self.measured, tuple):
                self.perception.show_robot(self.measured[0])
        self.pose = self.poses.submit(measure, self.device)

    def show_station(self, cameras, packet):
        """Select a whole snapshot. A late draw from another arm or an old plan cannot replace it."""
        panel, display = self.perception, self.display
        picker = panel.source
        for i, arm in enumerate(ARMS, 2):
            picker.model().item(i).setEnabled(display.selection(arm) is not None)
        mode = picker.currentData()
        plan = display.selection(mode)
        if plan is None and mode in ARMS:
            picker.setCurrentIndex(0)
        if self.looking and self.looking[1].done():
            drawn, future = self.looking
            self.looking = None
            if drawn is plan:
                panel.receive(future.result())
                self.viewing = plan
        if plan is not None:
            if self.viewing is not plan and not self.looking:
                self.looking = plan, self.poses.submit(display.render_plan, plan)
            panel.tick()
            return
        self.viewing = None
        panel.refresh_frame(packet, cameras.after_motion)

    def show_routes(self):
        """Plan arrivals and completed projections wake Qt independently of the camera timer."""
        panel = self.perception
        if panel.frozen:
            return
        if self.display is None or panel.source.currentData() != "live" or self.viewing is not None:
            panel.scene.show_routes({})
            return
        draws, visible = {}, {}
        for arm, (rows, progress) in self.display.routes().items():
            previous, future = self.route_draws.get(arm, (None, None))
            if rows is not previous:
                future = self.poses.submit(self.display.tcp_path, arm, rows)
                future.add_done_callback(lambda _: self.routes_changed.emit())
            draws[arm] = rows, future
            if future.done():
                visible[arm] = future.result(), progress
        self.route_draws = draws
        panel.scene.show_routes(visible)

    def show_status(self):
        """What the task depends on, as far as it is measured. Nothing is shown as good by assumption."""
        measured, device = self.measured, self.device
        if device is None:
            robot = ("连接中", SLOW, "") if self.connecting else ("未连接", OFF, "")
        elif isinstance(measured, Exception):
            robot = ("无反馈", BAD, str(measured))
        else:
            robot = ("已连接", OK, "关节和夹爪反馈正常") if measured else ("等反馈", SLOW, "")
        states = {"机器人": ("arm", *robot)}
        rates = getattr(device.cameras, "rates", dict)() if device else {}
        for cam, name in zip(CAMS, ("头部", "左腕", "右腕")):
            rate = rates.get(cam)
            seen = ("—", OFF, "") if device is None else ("无画面", BAD, "超过 1 秒没有新画面")
            states[name] = ("camera", *((f"{rate:.0f} fps", OK, "") if rate else seen))
        shown = self.display.live if self.display is not None else self.perception.packet
        if self.perception.frozen:
            sight = ("已过期", SLOW, "画面保留上一帧，等待新的感知结果")
        elif shown:
            age = time.monotonic() - shown.received
            about = "最近一次实时场景距今"
            sight = (f"{age * 1000:.0f} ms" if age < 1 else f"{age:.1f} s", OK if age <= MAX_AGE else SLOW, about)
        elif device is None:
            sight = ("—", OFF, "")
        else:
            sight = ("等深度", SLOW, getattr(device.cameras, "error", "") or "还没有新的 LingBot-Depth 结果")
        states["感知"] = ("cube", *sight)
        ready = self.engines.policy is not None
        family = "GPT" if is_gpt(self.model_name) else "GLM"
        states[family] = ("chat", *(("已配置", OK, f"{self.model_name}，密钥已填，未验证服务") if ready else ("未配置", BAD, "点右上角设置中的 API Key")))
        grips = dict.fromkeys(("左爪", "右爪"))
        if device is not None and isinstance(measured, tuple):
            row, frames = measured
            for i, (name, arm) in enumerate(zip(grips, ARMS)):
                grips[name] = grip(float(row[i * 7 + 6]), frames.get(arm, ()))
        self.status.show_state(states, grips)

    def refresh(self):
        if self.device is None:
            return
        cameras = self.device.cameras
        try:
            packet = self.update_perception(cameras)
        except Exception:  # noqa: BLE001 - a malformed preview must not disable pause or live video
            packet = None
            self.perception.receive(None, expired=True)
            self.perception.scene.status = "感知预览暂不可用"
        self.show_pose()
        self.show_routes()
        preview = getattr(cameras, "preview", None)
        for cam, pane in self.panes.items():
            try:
                if cam == "head" and pane.show_scene(packet, getattr(cameras, "after_motion", 0.0)):
                    continue
                frame = preview(cam) if preview else cameras.frame(cam, False)
                if frame is not None:
                    pane.display(frame.rgb, frame.stamp)
                    continue
            except (RuntimeError, ValueError):
                pass
            pane.expire()

    def show_traces(self):
        view = self.findChild(TraceView)
        if view is None:
            view = TraceView(ROOT / "logs", self)
        else:
            view.refresh()
        for index in range(view.sessions.count()):
            if view.sessions.itemData(index) == self.records.folder:
                view.sessions.setCurrentIndex(index)
                break
        view.show()
        view.raise_()
        view.activateWindow()

    def show_elapsed(self):
        """How long the current work has been going on, what it has used, and how to stop it."""
        set_property(self.state, "idle", not self.busy)
        self.state.setVisible(self.busy or self.state.text() not in ("未连接", "就绪", "已结束"))
        self.elapsed.setVisible(self.busy)
        if not self.busy:
            self.spinner.hide()
            self.elapsed.setText("")
            return
        self.spinner.show()
        passed = time.monotonic() - self.began
        minutes, seconds = divmod(int(passed), 60)
        parts = [f"{minutes}m {seconds}s" if minutes else f"{seconds}s"]
        if self.records.live and (tokens := self.records.tokens):
            parts.append(f"{tokens / 1000:.1f}k tokens")
        self.spinner.setText(SPINNER[int(passed * 10) % len(SPINNER)] + " ")
        self.elapsed.setText(f"… ({' · '.join(parts)} · Esc 暂停)")

    def log(self, text):
        if self.busy and not self.cancel.is_set():
            for start, state in (("第 ", "模型决策"), ("回放 ·", "回放中"), ("倾倒 ·", "倾倒中")):
                if text.startswith(start):
                    self.state.setText(state)
        self.records.log(text)

    def controls(self, busy):
        self.busy = busy
        self.update_send()
        idle = not busy and not self.closing
        ready = idle and self.device is not None and self.device.live
        self.connect_btn.setEnabled(idle)
        set_property(self.pause, "active", busy)
        self.pause.setIcon(icon("pause", "white" if busy else BAD))
        self.show_status()
        self.key_btn.setEnabled(idle)
        self.model_selector.setEnabled(idle)
        self.new_btn.setEnabled(idle)
        self.history_btn.setEnabled(idle)
        for btn in (self.lift_reference_btn, self.home_btn, self.release_btn):
            btn.setEnabled(ready)
        self.prompt.setReadOnly(busy and not self.connecting and self.inbox is None)

    def switch(self, device, height):
        if device is not None and self.connecting and (self.closing or self.cancel.is_set()):
            device.close()
            return
        self.device = device
        self.pose = self.measured = None  # a late reading of the old device is dropped
        if self.display is not None:
            self.display.routes_changed = lambda: None
        self.display = getattr(getattr(device, "physical", None), "display", None)
        if self.display is not None:
            self.display.routes_changed = self.routes_changed.emit
        self.perception.source.setVisible(self.display is not None)
        self.height_m = height
        self.clear_views(reset_cameras=True)
        if device is not None:
            if physical := getattr(device, "physical", None):
                physical.notify = lambda text: self.holding_notice.emit(device, text)
                physical.model = self.engines.policy
            self.connect_btn.setText("断开")
            self.show_height(height)
            self.log("X1 已连接，当前只读观测。")
        else:
            self.connect_btn.setText("连接")
            self.hint.setText("升降台 —")
            self.hint.setStyleSheet("")
            self.lift_reference_btn.hide()
        self.refresh()

    def show_height(self, height):
        self.height_m = height
        off = abs(height - LIFT_REFERENCE_M) > 0.005
        self.hint.setText(f"升降台 {height:.3f} m")
        self.hint.setToolTip(f"使用高度 {LIFT_REFERENCE_M:.3f} m")
        self.hint.setStyleSheet("color:#a8530a;font-weight:bold" if off else "")
        self.lift_reference_btn.setVisible(off)

    def move_lift(self):
        if self.busy or self.device is None or not self.device.live:
            return
        answer = W.QMessageBox.question(
            self,
            "回到使用高度",
            f"仅将升降柱移至 {LIFT_REFERENCE_M:.3f} m。双臂和夹爪会随升降柱移动，不会自动收回。\n"
            "请确认整个行程内不会碰到桌面、物品或人员。按 Esc 可暂停。是否继续？",
            W.QMessageBox.Yes | W.QMessageBox.No,
            W.QMessageBox.No,
        )
        if answer == W.QMessageBox.Yes:
            self.log(f"正在核对升降柱反馈，按需调整到 {LIFT_REFERENCE_M:.3f} m。")
            self.submit(
                lambda: self.device.move_lift_to_reference(self.cancel, self.height_changed.emit),
                "升降中",
            )

    def move_home(self):
        if self.busy or self.device is None or not self.device.live:
            return
        answer = W.QMessageBox.question(
            self,
            "Home · 回到初始状态",
            f"双臂回到预设关节位，停稳后闭合双爪，再将升降柱移至 {LIFT_REFERENCE_M:.3f} m。\n"
            "请确认双爪空载，双臂归位和升降路径内无人员、桌面或物品阻挡。无自动避障。"
            "按 Esc 可暂停。是否继续？",
            W.QMessageBox.Yes | W.QMessageBox.No,
            W.QMessageBox.No,
        )
        if answer == W.QMessageBox.Yes:
            self.submit(
                lambda: home(self.device, self.cancel, self.height_changed.emit, self.note.emit),
                "回到初始状态",
            )

    def show_release_status(self, text):
        if self.busy and not self.cancel.is_set():
            self.state.setText(text)

    def choose_release(self):
        if self.busy or self.device is None or not self.device.live:
            return
        dialog = W.QMessageBox(self)
        dialog.setWindowTitle(f"延迟 {RELEASE_DELAY_S} 秒松爪")
        dialog.setText("请选择要张开的夹爪")
        dialog.setInformativeText(
            f"控制就绪 {RELEASE_DELAY_S} 秒后松爪。请先支撑好物体，手和身体远离夹爪。"
            "按 Esc 可取消后续动作，已下发的指令无法撤回。\n\n"
            f"若勾选自动 Home，确认张开 {HOME_DELAY_S} 秒后双臂归位、双爪闭合，升降柱回到 {LIFT_REFERENCE_M:.3f} m。"
            "请确认松爪后双爪均空载，双臂和升降路径无人、无障碍。无自动避障。"
        )
        auto_home = W.QCheckBox("松爪完成后自动 Home")
        dialog.setCheckBox(auto_home)
        options = {dialog.addButton(name, W.QMessageBox.ActionRole): key for key, name in GRIP_NAMES.items()}
        cancel = dialog.addButton("取消", W.QMessageBox.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        self.activateWindow()
        choice = options.get(dialog.clickedButton())
        if choice is None:
            return
        name = GRIP_NAMES[choice]
        then_home = auto_home.isChecked()
        action = "松爪后自动 Home" if then_home else "仅松爪"
        self.log(f"已选择{name}，{action}。控制就绪后倒计时 {RELEASE_DELAY_S} 秒，按 Esc 可取消。")

        def countdown(seconds):
            text = f"{name}松开 · {seconds} 秒" if seconds else f"正在松开{name}"
            self.release_status.emit(text + " → Home" if then_home else text)

        def work():
            if not then_home:
                return delayed_release(self.device, self.cancel, choice, countdown)
            return release_then_home(
                self.device, self.cancel, choice, countdown,
                self.release_status.emit, self.height_changed.emit, self.note.emit,
            )

        self.submit(work, "准备松爪 → Home" if then_home else "准备松爪")

    def toggle(self):
        if self.busy or self.closing:
            return
        old = self.device
        if old is not None:
            self.save_scene()
            self.conversation.store.flush()
            self.conversation.needs_review = bool(self.conversation.store.snapshot)
        self.connecting = old is None
        if self.connecting:
            self.hint.setText("连接中…")
            self.log("正在连接 X1，仅订阅反馈并查询高度。按 Esc 取消。")

        def work():
            if old is not None:
                try:
                    old.close()
                finally:
                    self.connected.emit(None, None)
                return "已断开"
            new = X1(cancel=self.cancel)
            try:
                checkpoint(self.cancel)
                height = new.height()
                checkpoint(self.cancel)
                if start := getattr(new, "start_perception", None):
                    start(self.cancel,self.note.emit)
                checkpoint(self.cancel)
            except Exception:
                new.close()
                raise
            self.connected.emit(new, height)
            return "就绪"

        self.submit(work, "连接中" if self.connecting else "断开中")

    def submit(self, work, status):
        if self.busy:
            return
        self.cancel = threading.Event()
        self.began = time.monotonic()
        self.controls(True)
        self.state.setText(status)
        self.clear_views()
        self.refresh()

        def worker():
            try:
                checkpoint(self.cancel)
                text = work()
                checkpoint(self.cancel)
            except Paused:
                text = "已暂停"
            except Exception as exc:  # noqa: BLE001 - restore the controls on worker failure
                text = "执行失败"
                self.failed.emit(str(exc))
                log_error()
            self.finished.emit(text)

        threading.Thread(target=worker, daemon=False).start()

    @C.pyqtSlot(float)
    def confirm_height(self, height):
        self.show_height(height)
        if self.cancel.is_set() or abs(height - LIFT_REFERENCE_M) <= 0.005:
            return
        confirm = W.QMessageBox.question(
            self,
            "核对工位",
            f"当前升降台高度 {height:.3f} m，使用高度为 {LIFT_REFERENCE_M:.3f} m。\n"
            "请核对工位、双臂起点和活动空间。仍按当前高度启动实机任务？",
            W.QMessageBox.Yes | W.QMessageBox.No,
            W.QMessageBox.No,
        )
        if confirm != W.QMessageBox.Yes:
            self.stop()

    def start(self, instruction):
        spec = self.spec
        inbox = self.inbox = Inbox()
        self.records.say(instruction)
        self.converse()

        def work():
            # Never run SDK reads on the GUI thread. Only the dialog needs Qt.
            if spec.control:
                height = self.device.height()
                checkpoint(self.cancel)
                self.check_height.emit(height)
            checkpoint(self.cancel)
            return run(
                self.device, instruction, self.cancel, self.engines, self.note.emit, self.overlay.emit,
                state_file=STATE_FILE, task_name=spec.name, conversation=self.conversation,
                draw_perception=self.incoming.append, on_session=self.session_started.emit, inbox=inbox,
            )

        self.submit(work, "执行中")

    def focus_prompt(self, clicked):
        """A click anywhere in the conversation leads to typing, unless it selected text to copy."""
        for item in (clicked, clicked.parentWidget()):
            if isinstance(item, W.QLabel) and item.hasSelectedText():
                return
            if isinstance(item, (W.QTextEdit, W.QPlainTextEdit)) and item.textCursor().hasSelection():
                return
        self.prompt.setFocus()

    def eventFilter(self, obj, event):
        if event.type() == C.QEvent.ToolTip:
            return True
        if obj is self.prompt and event.type() in (C.QEvent.FocusIn, C.QEvent.FocusOut):
            set_property(self.composer, "editing", event.type() == C.QEvent.FocusIn)
        if (
            event.type() == C.QEvent.MouseButtonRelease
            and event.button() == Qt.LeftButton
            and isinstance(obj, W.QWidget)
            and (obj is self.talk or self.talk.isAncestorOf(obj))
            and obj is not self.model_selector and not self.model_selector.isAncestorOf(obj)
        ):
            C.QTimer.singleShot(0, partial(self.focus_prompt, obj))  # after the click has done its own work
        if (
            event.type() == C.QEvent.KeyPress
            and obj is self.prompt
            and event.key() in (Qt.Key_Return, Qt.Key_Enter)
            and not event.modifiers() & Qt.ShiftModifier
        ):
            if not event.isAutoRepeat():
                self.submit_text()
            return True
        # Receive Esc even in text editors and modal dialogs, independent of button focus.
        if (
            event.type() == C.QEvent.KeyPress
            and event.key() == Qt.Key_Escape
            and isinstance(obj, W.QWidget)
            and (obj is self or self.isAncestorOf(obj))
        ):
            if isinstance(obj, W.QMenu):
                obj.close()
                if self.busy:
                    self.stop()
                return True
            if self.model_selector.view().isVisible():
                return False
            if not event.isAutoRepeat():
                if isinstance(obj.window(), (W.QInputDialog, SessionPicker)):
                    obj.window().reject()
                    return True
                if isinstance(obj.window(), W.QMessageBox):
                    obj.window().reject()
                self.stop()
            return True
        return super().eventFilter(obj, event)

    def stop(self):
        if not self.busy:
            self.cancel.set()
            self.state.setText("已暂停")
            return
        if not self.cancel.is_set():
            self.cancel.set()
            if self.inbox is not None:
                self.prompt.setReadOnly(True)
            self.clear_views()
            self.refresh()
            self.update_send()
            self.state.setText("暂停中")
            self.log("已请求暂停，取消待执行动作，等待在途操作结束。")

    def done(self, text):
        just_connected = self.connecting and self.device is not None
        if self.connecting and self.device is None:
            self.switch(None, None)
            text = "已暂停" if self.cancel.is_set() else "连接失败"
            self.connect_btn.setText("重新连接")
        self.connecting = False
        if self.inbox is not None:
            self.inbox = None
            self.converse()
        if self.records.live:
            # Finish rendering this task before a new task can reuse its turn numbers.
            self.prompt.setReadOnly(True)
            self.records.finish(text)
            return
        self.controls(False)
        self.state.setText(text if text in ("已暂停", "就绪", "执行失败", "已断开", "连接失败") else "已结束")
        if text != "就绪":
            self.log(text)
        self.clear_views()
        self.refresh()
        if self.closing:
            self.close()
        elif just_connected:
            self.review_selected()

    def closeEvent(self, event):
        if self.busy:
            self.closing = True
            self.stop()
            event.ignore()
            return
        W.QApplication.instance().removeEventFilter(self)
        self.timer.stop()
        self.slow.stop()
        self.records.shutdown()
        self.save_scene()
        self.conversation.close()
        self.poses.shutdown(wait=False, cancel_futures=True)
        if self.device is not None:
            self.device.close()
        event.accept()


def launch(screenshot=None):
    # A crash in a library leaves no Python error. Keep where every thread was.
    crash = (ROOT / "logs/crash.log").open("a", encoding="utf-8")
    faulthandler.enable(crash, all_threads=True)
    app = W.QApplication(["x1-rua"])
    app.setApplicationDisplayName("X1 调酒师")
    app.setDesktopFileName("x1-rua")
    app.setWindowIcon(G.QIcon(str(Path(__file__).with_name("assets") / "x1-bartender.png")))
    app.setStyle("Fusion")
    for weight in ("Regular", "Bold"):
        G.QFontDatabase.addApplicationFont(str(FONTS / f"MapleMono-NF-CN-{weight}.ttf"))
    app.setStyleSheet(STYLE)
    win = Window(preload=screenshot is None, auto_connect=screenshot is None)
    win.show()
    if screenshot:

        def capture():
            win.grab().save(str(screenshot))
            win.close()

        C.QTimer.singleShot(350, capture)
    app.exec()
