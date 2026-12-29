"""Native, append-only Qt transcript for a single agent session."""

from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

STATES = {
    "waiting": "等待决策",
    "executing": "执行中",
    "completed": "已返回",
    "tool_error": "工具报错",
    "invalid_call": "调用无效",
    "error": "运行失败",
    "cancelled": "已取消",
    "skipped": "未执行",
    "interrupted": "已中断",
    "incomplete": "记录不完整",
}


def label(text="", role="body", *, wrap=False):
    item = W.QLabel(objectName=role)
    item.setTextFormat(Qt.PlainText)
    item.setText(text)
    if wrap:
        item.setWordWrap(True)
        item.setTextInteractionFlags(Qt.TextSelectableByMouse)
        item.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
    return item


def layout(parent=None, *, row=False, margin=0, space=8):
    box = (W.QHBoxLayout if row else W.QVBoxLayout)(parent)
    box.setContentsMargins(margin, margin, margin, margin)
    box.setSpacing(space)
    return box


def clock(seconds):
    minutes, tenths = divmod(round(seconds * 10), 600)
    return f"{minutes:02}:{tenths // 10:02}.{tenths % 10}"


class Code(W.QTextEdit):
    """Show unmodified source, wrapping even long sequences without spaces."""

    def __init__(self, text):
        super().__init__(objectName="code", readOnly=True)
        self.setAcceptRichText(False)
        self.setFrameShape(W.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWordWrapMode(G.QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.document().setDocumentMargin(0)
        self.document().documentLayout().documentSizeChanged.connect(self.fit)
        self.setPlainText(text)

    def fit(self, size):
        # Account for the stylesheet padding even before the viewport is shown.
        height = int(size.height()) + 22
        if height > 0 and height != self.height():
            self.setFixedHeight(height)

    def wheelEvent(self, event):
        event.ignore()


class Message(W.QFrame):
    """Update the current turn in place. Older message widgets stay alive."""

    def __init__(self):
        super().__init__(objectName="message")
        self.row = None
        self.body = layout(self, margin=14, space=10)
        bar = layout(row=True)
        self.title = label(role="turn")
        self.status = label(role="muted")
        bar.addWidget(self.title)
        bar.addStretch()
        bar.addWidget(self.status)
        self.body.addLayout(bar)
        self.output = layout()
        self.body.addLayout(self.output)
        self.blocks = []
        self.feedback = label(role="feedback", wrap=True)
        self.error = label(role="error", wrap=True)
        self.metrics = label(role="muted", wrap=True)
        for item in (self.feedback, self.error, self.metrics):
            self.body.addWidget(item)

    def add_block(self, block):
        text = block["body"]
        if block["name"] != "text":
            bar = layout(row=True)
            bar.addWidget(label(block["name"], "muted"))
            bar.addStretch()
            copy = W.QPushButton("复制", objectName="link")
            copy.clicked.connect(lambda: W.QApplication.clipboard().setText(item.toPlainText()))
            bar.addWidget(copy)
            self.output.addLayout(bar)
        item = label(text, wrap=True) if block["name"] == "text" else Code(text)
        self.output.addWidget(item)
        self.blocks.append(item)

    def sync(self, row):
        if self.row == row:
            return
        self.row = row
        self.title.setText(f"{row['turn']:02}   {row['title']}")
        self.status.setText(
            f"{clock(row['start'])}  ·  {STATES.get(row['status'], row['status'])}"
        )
        for item, block in zip(self.blocks, row["output"]):
            if isinstance(item, Code) != (block["name"] != "text"):
                # A completed response can include a text block before streamed code.
                while self.output.count():
                    child = self.output.takeAt(0)
                    if child.widget():
                        child.widget().deleteLater()
                    elif child.layout():
                        while child.layout().count():
                            widget = child.layout().takeAt(0).widget()
                            if widget:
                                widget.deleteLater()
                self.blocks.clear()
                break
            if isinstance(item, Code):
                if item.toPlainText() != block["body"]:
                    item.setPlainText(block["body"])
            else:
                item.setText(block["body"])
        for block in row["output"][len(self.blocks) :]:
            self.add_block(block)
        feedback = row["feedback"]
        if not feedback and row["status"] == "executing":
            feedback = "正在执行 " + "、".join(
                c["name"] for c in row["actions"] if c["status"] == "RUNNING"
            )
        self.feedback.setText("执行反馈\n" + feedback.strip() if feedback else "")
        self.feedback.setVisible(bool(feedback))
        self.error.setText(row["error"])
        self.error.setVisible(bool(row["error"]))
        fields = []
        if row["ms"] is not None:
            fields.append(f"请求 {row['ms'] / 1000:.2f} s")
        if row["duration"] is not None:
            fields.append(f"执行 {row['duration']:.2f} s")
        if row["tokens"] is not None:
            fields.append(f"{row['tokens']:,} tokens")
        if row["reused"]:
            fields.append("采用提前请求")
        fields.extend(f"{s['check_id']} {s['check']}" for s in row.get("statements", [])
                      if s.get("check_id"))
        if row.get("next_views"):
            fields.append("下轮视角 " + " / ".join(row["next_views"]))
        self.metrics.setText("   ·   ".join(fields))
        self.metrics.setVisible(bool(fields))


class Transcript(W.QScrollArea):
    manual = C.pyqtSignal()

    def __init__(self, message=Message):
        super().__init__()
        self.message = message
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFrameShape(W.QFrame.NoFrame)
        container = W.QWidget(objectName="paper")
        self.stack = layout(container, margin=10, space=12)
        self.stack.addStretch()
        self.setWidget(container)
        self.messages = {}
        self.pinned = True
        self.active = None
        bar = self.verticalScrollBar()
        bar.rangeChanged.connect(self.pin)
        bar.actionTriggered.connect(self.scroll_by_hand)

    def scroll_by_hand(self, _):
        self.pinned = False
        self.manual.emit()

    def wheelEvent(self, event):
        self.scroll_by_hand(None)
        super().wheelEvent(event)

    def pin(self, *_):
        if self.pinned:
            bar = self.verticalScrollBar()
            bar.setValue(bar.maximum())

    def clear(self):
        self.messages.clear()
        self.active = None
        self.pinned = True
        while self.stack.count() > 1:  # keep the stretch at the end
            item = self.stack.takeAt(0).widget()
            item.hide()
            item.deleteLater()

    def ensure_turn(self, turn):
        if turn not in self.messages:
            self.messages[turn] = self.message()
            self.stack.insertWidget(self.stack.count() - 1, self.messages[turn])
        return self.messages[turn]

    def sync(self, rows):
        for row in rows:
            self.ensure_turn(row["turn"]).sync(row)

    def focus_turn(self, turn, *, jump):
        if self.active != turn:
            for key in (self.active, turn):
                if key in self.messages:
                    item = self.messages[key]
                    item.setProperty("current", key == turn)
                    item.style().unpolish(item)
                    item.style().polish(item)
            self.active = turn
        if jump and turn in self.messages:
            self.pinned = False
            self.verticalScrollBar().setValue(self.messages[turn].y() - 10)
        else:
            self.pin()
