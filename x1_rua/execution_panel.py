"""The conversation of the workbench. All archive reads run outside the Qt and robot threads."""

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html import escape
from keyword import kwlist
from pathlib import Path

from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .agent.inbox import native_question
from .chat_icons import icon
from .prompts import read
from .rap import evidence
from .sim.chat import STATES, Code, Transcript, clock, label, layout
from .sim.workbench import code_block, tool_title, transcript_rows

ASSETS = Path(__file__).with_name("assets")
MONO = "'Maple Mono NF CN','Noto Sans Mono CJK SC'"
INK, SOFT, FAINT, LINK = "#202928", "#475452", "#65706e", "#116857"
INDENT = 32
STYLE = f"""
QWidget {{ font-family:'Noto Sans CJK SC'; font-size:18px; color:{INK}; }}
QScrollArea, QWidget#paper, QWidget#home {{ background:#fcfcfa; }}
QPushButton#follow {{ font-size:16px; padding:5px 12px; color:#08735f;
                      background:#e1f6f0; border:none; border-radius:12px; }}
QPushButton#link, QPushButton#showCode, QPushButton#measurementsButton {{ background:transparent; font-size:16px;
    border:none; padding:2px 0; font-weight:normal; color:{FAINT}; }}
QPushButton#link:hover, QPushButton#showCode:hover, QPushButton#measurementsButton:hover {{ color:{LINK}; }}
QLabel#measurements {{ font-size:16px; color:{SOFT}; background:#f0f3f1; border-radius:8px; padding:8px 12px; }}
QLabel#bubble {{ color:#16382c; }}
QLabel#step {{ font-weight:500; }}
QTextEdit#code {{ font-family:{MONO}; color:#394546; font-size:16px;
    background:#f0f3f1; border:none; border-radius:8px; padding:8px 12px 8px 4px; }}
QLabel#error, QLabel#reason {{ font-size:17px; color:{SOFT}; }}
QLabel#blocked {{ color:{SOFT}; font-size:15px; }}
QLabel#generating {{ color:{LINK}; font-size:15px; }}
QLabel#success {{ color:{LINK}; font-size:16px; }}
QLabel#warning {{ color:{SOFT}; font-size:16px; }}
QWidget#head:hover {{ background:#edf1ef; border-radius:6px; }}
QLabel#muted {{ color:{FAINT}; font-size:16px; }}
QLabel#feedback {{ color:{SOFT}; font-size:16px; }}
QPlainTextEdit {{ font-family:{MONO}; background:#fcfcfa; border:none; color:{SOFT}; font-size:17px; }}
QFrame#outcome {{ border:none; border-top:1px solid #dce3df; }}
QLabel#welcome {{ font-size:28px; font-weight:bold; }}
QPushButton#suggest {{ border:none; border-bottom:1px solid #dce3df; border-radius:0;
    text-align:left; font-size:17px; padding:11px 12px; color:{SOFT}; background:transparent; }}
QPushButton#suggest:hover {{ color:{LINK}; background:#edf1ef; }}
"""
TONES = {"completed": LINK, "executing": LINK, "waiting": FAINT, "cancelled": FAINT}
NO_OUTPUT = read("runtime/no_output.txt")
PREVIEW = 3  # result lines shown before the record is opened


def _scene_summary(actions):
    """Summarize host results, including plans that returned normally but failed the trial."""
    summary, failures = [], []
    planning = False
    for action in actions:
        scene = action.get("scene") or {}
        if action.get("name") == "scene.plan":
            planning = True
        if action.get("name") != "scene.snapshot":
            continue
        if "feasible" in scene:
            planning = True
            side = {"left": "左臂", "right": "右臂"}.get(scene.get("arm"), "")
            plan = f"{side} {scene['id']} → {scene.get('target', '')}"
            if scene["feasible"]:
                summary.append(plan + "  可行")
            else:
                reasons = Counter(
                    c.get("reason") for c in scene.get("candidates", []) if c.get("reason")
                )
                detail = "、".join(f"{n} 项 · {reason}" for reason, n in reasons.most_common(2))
                for i, candidate in enumerate(scene.get("candidates", []), 1):
                    if location := candidate.get("collision_location"):
                        detail += f"    ·    G{i} {location}"
                        break
                failures.append(plan + "  " + (detail or scene.get("reason") or "不可行"))
        elif "visible" in scene:
            target = f"{scene['id']} {scene['label']}"
            if scene.get("center"):
                xyz = ", ".join(f"{x:.3f}" for x in scene["center"])
                summary.append(f"{target}  ({xyz}) m")
            elif not scene["visible"] and not scene.get("attached"):
                failures.append(f"{target}  {scene.get('reason') or '未观测到'}")
    return planning, summary, failures


def _measurements(text):
    """Only the marked post-motion sample is collapsible. Leave stdout and diagnostics in place."""
    sample = re.search(r"(?m)^\[异常后双臂实测\]\n+((?:(?:left|right):[^\n]*\n?)+)", text)
    if not sample:
        return text, ""
    return (text[:sample.start()] + text[sample.end():]).strip(), sample[1].strip()


def _display_rows(folder, live):
    rows = transcript_rows(folder, live=live)
    for row in rows:
        planning, summary, failures = _scene_summary(row["actions"])
        error = row["error"].strip().splitlines()
        feedback, row["measurements"] = _measurements(_visible_result(row["feedback"]))
        if error:
            failures.append(error[-1])
            feedback = feedback.removesuffix(error[-1]).strip()
        if summary or (failures and planning):
            feedback = "\n".join(summary)
        if len(feedback) > 480:
            feedback = feedback[:480] + "…（完整反馈见模型日志）"
        row["feedback"] = feedback
        row["error"] = "\n".join(failures)
        if row["status"] == "cancelled" and not row["output"]:
            row["title"] = "模型决策"
        elif row["status"] == "completed" and failures:
            row["status"] = "试算未通过" if planning else "待复核"
    return rows


def read_history(conversation):
    """Read adopted turns only, without loading any past camera payloads."""
    history = []
    for task in conversation.tasks():
        folder = task["directory"]
        log = folder / "task.log"
        raw = log.read_text(encoding="utf-8") if log.is_file() and not log.is_symlink() else ""
        history.append((task, _display_rows(folder, False), raw))
    return history


def rich(text):
    """The little Markdown that models write: bold, code and headings. Everything else stays as it is."""
    text = escape(text, quote=False)
    text = re.sub(r"(?m)^#{1,6} +(.+)$", r"<b>\1</b>", text)
    text = re.sub(r"\*\*(\S(?:.*?\S)?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`\n]+)`", rf'<span style="color:{LINK}">\1</span>', text)
    return f'<div style="white-space:pre-wrap; line-height:108%">{text}</div>'


class Text(W.QLabel):
    """Wrapped, selectable text with the original wording available through text()."""

    def __init__(self, text="", role="body", *, marked=False):
        super().__init__(objectName=role)
        self.marked = marked
        self.setTextFormat(Qt.RichText)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.setText(text)
        self.document = self.findChild(G.QTextDocument)
        self.document.documentLayout().documentSizeChanged.connect(self._wrap)

    def _wrap(self):
        # QLabel resets WordWrap on layout. Break long identifiers without changing copied text.
        option = self.document.defaultTextOption()
        if option.wrapMode() != G.QTextOption.WrapAtWordBoundaryOrAnywhere:
            option.setWrapMode(G.QTextOption.WrapAtWordBoundaryOrAnywhere)
            self.document.setDefaultTextOption(option)

    def setText(self, text):
        self.plain = text
        plain = f'<div style="white-space:pre-wrap; line-height:108%">{escape(text, quote=False)}</div>'
        super().setText(rich(text) if self.marked else plain)

    def text(self):
        return self.plain


class Bubble(Text):
    """A selectable message with a tail pointing towards its speaker."""

    def __init__(self, text="", *, user=False):
        self.user = user
        super().__init__(text, "bubble" if user else "prose", marked=not user)
        self.setContentsMargins(15 if user else 21, 11, 21 if user else 15, 11)

    def setText(self, text):
        super().setText(text)
        self._update_width()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == C.QEvent.FontChange:
            self._update_width()

    def _update_width(self):
        metrics = self.fontMetrics()
        width = max(metrics.horizontalAdvance(line) for line in self.text().split("\n"))
        self.setMaximumWidth(min(410, width + 40))

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor("#d7f1e4" if self.user else "#eef1ef"))
        x = self.width() - 6 if self.user else 6
        p.drawRoundedRect(0 if self.user else 6, 0, self.width() - 6, self.height(), 12, 12)
        p.translate(x, 22)
        p.rotate(45)
        p.drawRoundedRect(-5, -5, 10, 10, 2, 2)
        p.end()
        super().paintEvent(event)


def illustration(name, width, height):
    image = label("", "illustration")
    image.setFixedSize(width, height)
    image.setPixmap(G.QPixmap(str(ASSETS / name)))
    image.setScaledContents(True)
    return image


def message(bubble):
    frame = W.QWidget()
    row = layout(frame, row=True, space=0)
    if bubble.user:
        row.addStretch(28)
        row.addWidget(bubble, 72, Qt.AlignTop)
    else:
        row.addWidget(illustration("x1-bartender.png", 64, 64), 0, Qt.AlignTop)
        row.addSpacing(7)
        row.addWidget(bubble, 82, Qt.AlignTop)
        row.addStretch(18)
    return frame


class Line(W.QLabel):
    """Lines that end in an ellipsis instead of widening the conversation."""

    def __init__(self, role):
        super().__init__(objectName=role)
        self.setTextFormat(Qt.PlainText)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)

    def sizeHint(self):
        size = super().sizeHint()
        size.setHeight(round(self.fontMetrics().height() * 1.08) * (self.text().count("\n") + 1))
        return size

    minimumSizeHint = sizeHint

    def paintEvent(self, event):
        p = G.QPainter(self)
        lines = self.text().split("\n")
        height = self.height() / len(lines)
        for i, text in enumerate(lines):
            text = self.fontMetrics().elidedText(text, Qt.ElideRight, self.width())
            p.drawText(C.QRectF(0, i * height, self.width(), height), Qt.AlignLeft | Qt.AlignVCenter, text)


class Head(W.QWidget):
    clicked = C.pyqtSignal()

    def __init__(self):
        super().__init__(objectName="head")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()


class Prompt(W.QTextEdit):
    """The input line. It grows with the text, and the arrows bring back what was sent before."""

    LINES = 6

    def __init__(self):
        super().__init__(objectName="prompt")
        self.setAcceptRichText(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(1)
        self.document().documentLayout().documentSizeChanged.connect(self.fit)
        self.sent = []
        self.at = None  # which of them is shown

    def fit(self, *_):
        most = self.fontMetrics().lineSpacing() * self.LINES
        self.setFixedHeight(max(32, min(int(self.document().size().height()), most) + 4))

    def showEvent(self, event):
        super().showEvent(event)
        self.fit()

    def keep(self, text):
        self.sent.append(text)
        self.at = None

    def reset(self, sent):
        self.clear()
        self.sent = sent
        self.at = None

    def keyPressEvent(self, event):
        step = {Qt.Key_Up: -1, Qt.Key_Down: 1}.get(event.key())
        text = self.toPlainText()
        browsing = self.at is not None and text == self.sent[self.at]
        if step and self.sent and not self.isReadOnly() and (browsing or (step < 0 and not text)):
            at = max(0, (self.at if browsing else len(self.sent)) + step)
            self.at = at if at < len(self.sent) else None
            self.setPlainText("" if self.at is None else self.sent[at])
            self.moveCursor(G.QTextCursor.End)
            return
        super().keyPressEvent(event)


class Python(G.QSyntaxHighlighter):
    RULES = (
        (re.compile(r"\b\w+(?=\()"), LINK),
        (re.compile(r"\b\d+(?:\.\d+)?\b"), "#88502e"),
        (re.compile(r"\b(?:" + "|".join(kwlist) + r")\b"), "#475452"),
        # A string or a comment, whichever begins first, so neither is read inside the other.
        (re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|#.*"), None),
    )

    def highlightBlock(self, text):
        for pattern, color in self.RULES:
            for hit in pattern.finditer(text):
                shade = color or (FAINT if hit[0].startswith("#") else "#426d54")
                self.setFormat(hit.start(), hit.end() - hit.start(), G.QColor(shade))


class HighlightedCode(Code):
    """Color whole source lines, including their wrapped continuation lines."""

    highlighted = frozenset()

    def setPlainText(self, text):
        super().setPlainText(text)
        frame = self.document().rootFrame()
        style = frame.frameFormat()
        style.setLeftMargin(8)
        frame.setFrameFormat(style)

    def highlight(self, lines):
        self.highlighted = lines
        self.viewport().update()

    def paintEvent(self, event):
        painter = G.QPainter(self.viewport())
        for number in self.highlighted:
            block = self.document().findBlockByNumber(number)
            if block.isValid():
                rect = self.document().documentLayout().blockBoundingRect(block)
                rect.translate(0, -self.verticalScrollBar().value())
                rect.setLeft(0)
                painter.fillRect(rect, G.QColor("#ffedc5"))
                rect.setWidth(3)
                painter.fillRect(rect, G.QColor("#e7ac4f"))
        painter.end()
        super().paintEvent(event)


class Source(HighlightedCode):
    """The code of a call with line numbers. A wrapped line keeps one number."""

    GUTTER = 32

    def __init__(self, text, *, python):
        super().__init__(text)
        self.first_line = 1
        self.setViewportMargins(self.GUTTER, 0, 0, 0)
        self.numbers = W.QWidget(self)
        self.numbers.paintEvent = self._number
        if python:
            self.colors = Python(self.document())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        view = self.viewport().geometry()
        self.numbers.setGeometry(0, view.y(), self.GUTTER - 10, view.height())

    def _number(self, event):
        p = G.QPainter(self.numbers)
        p.setFont(self.font())
        p.setPen(G.QColor(FAINT))
        block, place = self.document().begin(), self.document().documentLayout()
        while block.isValid():
            line = C.QRectF(0, place.blockBoundingRect(block).y(), self.numbers.width(),
                            block.layout().lineAt(0).height())
            p.drawText(line, Qt.AlignRight | Qt.AlignVCenter, str(block.blockNumber() + self.first_line))
            block = block.next()


def _visible_result(text):
    text = text.strip()
    return "" if text in ("{}", NO_OUTPUT) else text


def _receipts(actions, feedback, error):
    """Keep returned evidence when the final record adds diagnostics and measurements."""
    lines = []
    for action in actions:
        if action.get("status") == "RUNNING" or action.get("submitted"):
            continue
        text = evidence(action)
        if not text or text in error:
            continue
        if text == feedback:
            feedback = ""
        grip = re.match(r"Grip (left|right): opening ([\d.]+), .*holding (True|False|None)", text)
        if grip:
            side = "左爪" if grip[1] == "left" else "右爪"
            contact = {"True": "有持物接触", "False": "未持物", "None": "持物未知"}[grip[3]]
            text = f"{side}开度 {grip[2]}，{contact}"
        if text in lines and action["name"] in ("find_result", "wait"):
            continue
        lines.append(text)
    if lines:
        # The kernel echoes the final expression. The action already has its own concise receipt.
        feedback = re.sub(r"(?m)^(?:namespace\(|\{'(?:left|right)': namespace\(|Motion\().*$", "", feedback).strip()
    if feedback:
        lines.append(feedback)
    return "\n".join(lines)


def _active_lines(row, first_line):
    units = {s["id"]: s for s in row.get("statements", ()) if "line" in s}
    running = set()
    busy = set()
    for action in row["actions"]:
        if action.get("status") == "RUNNING" and action.get("statement_id") in units:
            unit = units[action["statement_id"]]
            busy.add(unit["id"])
            running.add(action.get("line") or unit["line"])
    running.update(s["line"] for s in units.values() if s.get("status") == "RUNNING" and s["id"] not in busy)
    return {line - first_line for line in running}


def _spoken(row):
    """Match calls to their individual results. Only an accepted finish is an answer."""
    said = [b["body"].strip() for b in row["output"] if b["name"] == "text" and b["body"].strip()]
    calls = [b for b in row["output"] if b["name"] != "text"]
    results = row.get("tool_calls", [])
    # The runner stores post-motion feedback at turn scope when several Python calls ran.
    failed = [
        i for i, result in enumerate(results)
        if result["name"] == "python" and result.get("status") in ("interrupted", "tool_error")
    ]
    question = native_question(row)
    work = []
    closing = False
    for index, call in enumerate(calls):
        result = results[index] if index < len(results) else {}
        status = result.get("status", row["status"])
        if call["name"] == "ask":
            if question:
                # Some replies already ask the question in the final paragraph.
                # Keep that wording rather than displaying a second paraphrase.
                if not said or not said[-1].endswith((question, "？", "?")):
                    said.append(question)
                closing = True
                continue
            if status in ("waiting", "executing"):
                continue
        if call["name"] == "finish" and status == "completed" and not row["error"]:
            try:
                args = json.loads(call["body"])
                said = [args["summary"].strip()]
                closing = True
            except (ValueError, KeyError, TypeError, AttributeError):
                pass  # shown as written
            if closing:
                continue
        detail = row
        if len(calls) > 1 or status in ("skipped", "interrupted"):
            units = [s for s in row.get("statements", ()) if s.get("call_index") == index
                     or s["id"] in result.get("statements", ())]
            statements = result.get("statements", [s["id"] for s in units])
            actions = [action for action in row["actions"] if action.get("statement_id") in statements]
            title = tool_title(call["name"], result.get("arguments") or {}, call["body"])
            feedback, measured = _measurements(_visible_result(result.get("feedback") or ""))
            if failed == [index] and row.get("measurements"):
                measured = measured or row["measurements"]
                if row["error"] and not feedback.endswith(row["error"]):
                    feedback = (feedback + "\n" + row["error"]).strip()
            error = units[-1].get("error", "") if units else ""
            if call["name"] == "finish" and status == "completed":
                feedback = ""  # the user-facing answer is already above
            if status in ("skipped", "interrupted", "invalid_call", "tool_error"):
                error = STATES[status] + (" · " + feedback if feedback else "")
                if feedback.startswith("Blocked:"):
                    error = feedback
                feedback = ""
            detail = dict(row, title=title, status=status, feedback=feedback, error=error,
                          actions=actions, statements=units, measurements=measured)
        work.append((call, detail))
    if not work and not closing:
        work.append((None, row))
    return "\n\n".join(said), work, closing


def _gist(call):
    """Compact skill arguments for the transcript."""
    try:
        args = json.loads(call["body"])
        return ", ".join(args.get("names") or args["files"])
    except (ValueError, KeyError, TypeError):
        return ""


class Preview(HighlightedCode):
    """Smooth incoming chunks between transcript refreshes. Final records appear immediately."""

    def __init__(self):
        super().__init__("")
        self.timer = C.QTimer(self, interval=25)
        self.timer.timeout.connect(self.tick)
        self.shown = self.code = ""

    def text(self):
        return self.toPlainText()

    def update_code(self, code, streaming, lines):
        self.code = code
        self.highlight(lines)
        if not streaming:
            self.timer.stop()
            self.shown = code
            if self.toPlainText() != code:
                self.setPlainText(code)
            return
        if not code.startswith(self.shown):
            self.shown = ""
        if lines:
            # Don't let the typing effect lag behind a statement already being executed.
            prefix = "".join(code.splitlines(keepends=True)[:max(lines) + 1])
            if len(prefix) > len(self.shown):
                self.shown = prefix
        self.blink = 0
        self.tick()
        self.timer.start()

    def tick(self):
        remaining = len(self.code) - len(self.shown)
        if remaining:
            self.shown = self.code[:len(self.shown) + (remaining + 2) // 3]
            self.blink = 0
        if self.blink in (0, 16):
            self.setPlainText(self.shown + ("▏" if not self.blink else " "))
        self.blink = (self.blink + 1) % 32


def chevron(opened=False):
    arrow = icon("chevron", FAINT).pixmap(13, 13)
    return arrow.transformed(G.QTransform().rotate(180)) if opened else arrow


class Tool(W.QWidget):
    """One expandable call and its own result."""

    toggled = C.pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.show_preview = True
        self.blocks = []
        self.kind = None
        body = layout(self, space=14)
        self.work = W.QWidget()
        work = layout(self.work, space=2)
        body.addWidget(self.work)
        self.head = Head()
        self.head.setMinimumHeight(31)
        bar = layout(self.head, row=True, space=9)
        self.dot = label("", "dot")
        self.dot.setFixedSize(INDENT - bar.spacing(), 21)
        self.dot.setAlignment(Qt.AlignCenter)
        self.title = label(role="step")
        self.title.setWordWrap(True)
        self.generating = label("生成中", "generating")
        self.blocked = label(role="blocked")
        self.duration = label(role="muted")
        self.arrow = label()
        self.arrow.setPixmap(chevron())
        bar.addWidget(self.dot)
        bar.addWidget(self.title)
        bar.addWidget(self.generating)
        bar.addWidget(self.blocked)
        bar.addStretch()
        bar.addWidget(self.duration)
        bar.addWidget(self.arrow)
        work.addWidget(self.head)
        self.preview = Preview()
        code = layout(row=True)
        code.setContentsMargins(INDENT, 0, 0, 0)
        code.addWidget(self.preview)
        work.addLayout(code)
        self.detail = W.QWidget()
        self.record = layout(self.detail, space=4)
        self.record.setContentsMargins(INDENT, 0, 0, 0)
        self.detail.hide()
        work.addWidget(self.detail)
        self.result = Head()
        lines = layout(self.result, space=1)
        lines.setContentsMargins(INDENT, 0, 0, 0)
        self.brief = Text(role="feedback")
        self.feedback = Text(role="feedback")
        self.more = label(role="muted")
        self.error = Text(role="reason")
        for item in (self.more, self.brief, self.feedback, self.error):
            lines.addWidget(item)
        work.addWidget(self.result)
        readings = layout(space=2)
        readings.setContentsMargins(INDENT, 0, 0, 0)
        self.measurements_button = W.QPushButton("双臂实测", objectName="measurementsButton", checkable=True)
        self.measurements_button.setCursor(Qt.PointingHandCursor)
        self.measurements_button.setIconSize(C.QSize(13, 13))
        self.measurements = Text(role="measurements")
        readings.addWidget(self.measurements_button, 0, Qt.AlignLeft)
        readings.addWidget(self.measurements)
        work.addLayout(readings)
        self.measurements_button.toggled.connect(self._show_measurements)
        self.measurements_button.clicked.connect(self.toggled)
        for item in (self.head, self.result):
            item.clicked.connect(lambda: self.expand(self.detail.isHidden()))
        self.metrics = Text(role="muted")
        self.copy = W.QPushButton("复制代码", objectName="link")
        self.copy.clicked.connect(lambda: W.QApplication.clipboard().setText(self.original))
        self.foot = W.QWidget()
        foot = layout(self.foot, row=True)
        foot.setContentsMargins(INDENT, 0, 0, 0)
        foot.addWidget(self.metrics, 1)
        foot.addWidget(self.copy, 0, Qt.AlignTop)
        work.addWidget(self.foot)

    def paintEvent(self, event):
        if self.work.isVisible() and self.title.text():
            painter = G.QPainter(self)
            painter.setPen(G.QColor("#dce3df"))
            top = self.head.mapTo(self, C.QPoint(self.dot.width() // 2, 28))
            painter.drawLine(top, C.QPoint(top.x(), self.work.geometry().bottom()))

    def expand(self, opened):
        self.detail.setVisible(opened)
        self.arrow.setPixmap(chevron(opened))
        self._lines()
        self.toggled.emit(opened)

    def _show_measurements(self, opened):
        self.measurements.setVisible(opened and bool(self.measurements.text()))
        self.measurements_button.setIcon(G.QIcon(chevron(opened)))

    def _lines(self):
        """The short result stands in for the full feedback while the record is closed."""
        closed = self.detail.isHidden()
        self.preview.setVisible(self.show_preview and bool(self.preview.code) and closed)
        self.brief.setVisible(bool(self.brief.text()) and closed)
        self.more.setVisible(bool(self.more.text()) and closed)
        self.feedback.setVisible(bool(self.feedback.text()) and not closed)
        self.result.setVisible(bool(self.feedback.text() or self.error.text()))
        self.foot.setVisible(not closed)

    def show_call(self, call, row):
        status = row["status"]
        symbol = status if status in ("completed", "waiting", "executing") else "error"
        self.dot.setPixmap(icon(symbol, TONES.get(status, SOFT)).pixmap(16, 16))
        self.dot.setToolTip(STATES.get(status, status))
        self.title.setText("思考中" if status == "waiting" else row["title"])
        problem = row["error"].replace("NotExecuted:", "未下发 ·")
        blocked = problem.startswith("Blocked:")
        self.blocked.setText("受阻" if blocked else STATES.get(status, status))
        self.blocked.setVisible(symbol == "error" and not problem.startswith(self.blocked.text()))
        self.duration.setText(f"{row['duration']:.2f} s" if row["duration"] is not None else "")
        streaming = bool(call and call.get("streaming") and status == "executing")
        self.generating.setVisible(streaming)
        self.original = call["body"] if call else ""
        python = call and call["name"] == "python"
        heading, body = code_block(self.original) if python else ("", self.original)
        first_line = 2 if heading else 1
        active = _active_lines(row, first_line) if python and row.get("live") else set()
        self.preview.update_code(body if python or not call else _gist(call), streaming, active)
        # A streamed Python fragment can be preceded by another tool in the final response.
        if self.blocks and (not call or call["name"] != self.kind):
            self.blocks.pop().deleteLater()
        if call:
            self.kind = call["name"]
            self.copy.setText("复制代码" if call["name"] == "python" else "复制参数")
            if not self.blocks:
                self.blocks.append(Source(body, python=python))
                self.record.insertWidget(0, self.blocks[0])
            elif self.blocks[0].toPlainText() != body:
                self.blocks[0].setPlainText(body)
            self.blocks[0].first_line = first_line
            self.blocks[0].highlight(active)
        self.copy.setVisible(bool(call))
        feedback = _visible_result(row["feedback"])
        if python:
            feedback = _receipts(row["actions"], feedback, row["error"])
        lines = [text for text in feedback.splitlines() if text.strip()]
        hidden = 0 if status == "executing" or active else max(0, len(lines) - PREVIEW)
        self.brief.setText("\n".join(lines[hidden:]))
        self.more.setText(f"… +{hidden} 行（点击展开）" if hidden else "")
        self.feedback.setText(feedback)
        self.error.setText(problem.removeprefix("Blocked:").strip())
        self.error.setVisible(bool(problem))
        self.measurements.setText(row.get("measurements", ""))
        self.measurements_button.setVisible(bool(self.measurements.text()))
        self._show_measurements(self.measurements_button.isChecked())
        self.metrics.setText(" · ".join(self._numbers(row)))
        self._lines()

    @staticmethod
    def _numbers(row):
        yield f"第 {row['turn']} 轮"
        yield clock(row["start"])
        if row["ms"] is not None:
            yield f"请求 {row['ms'] / 1000:.2f} s"
        if row["duration"] is not None:
            yield f"执行 {row['duration']:.2f} s"
        if row["tokens"] is not None:
            yield f"{row['tokens']:,} tokens"
        if row["reused"]:
            yield "采用提前请求"
        for item in row.get("statements", []):
            if item.get("check_id"):
                yield f"{item['check_id']} {item['check']}"
        if row.get("next_views"):
            yield "下轮视角 " + " / ".join(row["next_views"])


class Step(Tool):
    """Keep one transcript entry and token count per turn, even for several tools."""

    def __init__(self):
        super().__init__()
        self.row = None
        self.call_count = 0
        self.extra = []
        self.prose = Bubble()
        self.speech = message(self.prose)
        self.layout().insertWidget(0, self.speech)

    def sync(self, row):
        if self.row == row:
            return
        self.row = row
        said, calls, closing = _spoken(row)
        self.finish_status = None
        if closing and row["status"] == "completed" and row["output"][-1]["name"] == "finish":
            self.finish_status = json.loads(row["output"][-1]["body"]).get("status", "done")
        self.call_count = len(calls)
        self.prose.setText(said)
        self.speech.setVisible(bool(said))
        self.work.setVisible(bool(calls))
        while len(self.extra) + 1 < len(calls):
            tool = Tool()
            tool.show_preview = self.show_preview
            tool.measurements_button.setChecked(self.measurements_button.isChecked())
            tool.toggled.connect(self.toggled)
            self.layout().addWidget(tool)
            self.extra.append(tool)
        for index, tool in enumerate(self.extra, 1):
            tool.setVisible(index < len(calls))
        for tool, (call, detail) in zip([self, *self.extra], calls):
            tool.show_call(call, detail)
        if closing:
            self.layout().addWidget(self.speech)


class ExecutionPanel(W.QWidget):
    settled = C.pyqtSignal(str)
    draft = C.pyqtSignal(str)
    code_changed = C.pyqtSignal(bool)
    examples = ("看看透明杯里有没有冰", "看看桌上有什么", "查看夹爪状态")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(STYLE)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Expanding)
        self.code_visible = True
        self.measurements_visible = False
        self.pages = W.QStackedWidget()
        self.chat = Transcript(self._step)
        self.chat.stack.setContentsMargins(2, 18, 8, 12)
        self.chat.stack.setSpacing(14)
        self.chat.manual.connect(lambda: C.QTimer.singleShot(0, self._settle))
        self.raw = W.QPlainTextEdit(readOnly=True)
        self.pages.addWidget(self.chat)
        self.pages.addWidget(self.raw)
        self.home = W.QWidget(objectName="home")
        welcome = layout(self.home, space=12)
        welcome.addStretch(3)
        welcome.addWidget(illustration("pour.svg", 240, 142), 0, Qt.AlignCenter)
        welcome.addWidget(label("今天想调一杯什么？", "welcome"), 0, Qt.AlignCenter)
        welcome.addSpacing(8)
        examples = layout(space=0)
        for image, text in zip(("arm", "camera", "grip"), self.examples):
            btn = W.QPushButton(icon(image, LINK), text, objectName="suggest")
            btn.setFixedWidth(260)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip("填入输入框，发送后执行")
            btn.clicked.connect(lambda _, t=text: self.draft.emit(t))
            examples.addWidget(btn)
        welcome.addLayout(examples)
        examples.setAlignment(Qt.AlignCenter)
        welcome.addStretch(4)
        self.pages.addWidget(self.home)
        self.pages.setCurrentWidget(self.home)
        layout(self).addWidget(self.pages)
        self.follow = W.QPushButton("回到最新  ↓", self, objectName="follow", checkable=True, checked=True)
        self.follow.toggled.connect(self._follow)
        self.follow.hide()
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.reader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="x1-transcript")
        self.folder = self.pending = self.preparing = None
        self.live = self.unreadable = False
        self.outcome = self.reason = ""

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place()

    def _place(self):
        self.follow.adjustSize()
        self.follow.move((self.width() - self.follow.width()) // 2, self.height() - self.follow.height() - 8)

    # What stands in the conversation

    def add(self, item):
        if self.pages.currentWidget() is self.home:
            self.pages.setCurrentWidget(self.chat)
        self.chat.stack.insertWidget(self.chat.stack.count() - 1, item)
        return item

    def write(self, text, role="muted"):
        if role == "prose":
            return self.add(message(Bubble(text)))
        item = Text(text, role)
        if role == "error":
            item.setContentsMargins(INDENT, 0, 0, 0)
        return self.add(item)

    def say(self, text):
        """The user's own words. Sending them returns to the end of the conversation."""
        self.add(message(Bubble(text, user=True)))
        self.show_raw(False)
        self.follow.setChecked(True)

    def restore(self, history):
        """Replace the transcript, returning just this conversation's prompt history."""
        self.folder = self.preparing = None
        self.chat.clear()
        self.raw.clear()
        self.show_raw(False)
        self.follow.setChecked(True)
        sent = []
        for task, rows, raw in history:
            self.folder = task["directory"]
            self.chat.messages = {}
            self.say(task["instruction"])
            sent.append(task["instruction"])
            if raw:
                self.raw.appendPlainText(raw.rstrip())
            # A remark is consumed before its recorded turn. If the task stopped
            # before that request, the remark still belongs at the end.
            replies = iter(task["messages"])
            reply = next(replies, None)
            previous_question = None
            for row in [*rows, None]:
                while reply and (row is None or reply["turn"] <= row["turn"]):
                    if reply.get("question") and reply["question"] != previous_question:
                        self.write(reply["question"], "prose")
                    self.say(reply["text"])
                    sent.append(reply["text"])
                    reply = next(replies, None)
                if row:
                    self.chat.sync([row])
                    previous_question = native_question(row)
            if task["status"] == "running":
                self.write("任务中断，结果未确认。", "error")
            elif task["status"] == "error":
                self.write(task["summary"], "error")
            else:
                self._outcome(task["summary"], task["status"])
        self.chat.pin()
        return sent

    def log(self, text):
        """Routine messages stay in the raw log. The conversation is for the user, the model and problems."""
        self.raw.appendPlainText(datetime.now().strftime("%H:%M:%S") + "   " + text + "\n")

    def problem(self, text):
        """Why the work broke off. During a task it stands with the outcome, after the last turn."""
        self.raw.appendPlainText(datetime.now().strftime("%H:%M:%S") + "   " + text + "\n")
        if self.live:
            self.reason = text
        else:
            self.write(text, "error")

    def setMaximumBlockCount(self, count):
        self.raw.setMaximumBlockCount(count)

    def toPlainText(self):
        return self.raw.toPlainText()

    def show_code(self, shown):
        changed = shown != self.code_visible
        self.code_visible = shown
        for tool in self.chat.findChildren(Tool):
            tool.show_preview = shown
            tool._lines()
        for button in self.chat.findChildren(W.QPushButton, "showCode"):
            button.setText("收起代码" if shown else "显示代码")
        if changed:
            self.code_changed.emit(shown)

    def show_raw(self, shown):
        page = self.chat if self.chat.stack.count() > 1 else self.home
        self.pages.setCurrentWidget(self.raw if shown else page)
        self.follow.setVisible(not shown and not self.follow.isChecked())

    def show_measurements(self, shown):
        self.measurements_visible = shown
        for tool in self.chat.findChildren(Tool):
            tool.measurements_button.setChecked(shown)

    # Following the end

    def _step(self):
        step = Step()
        step.show_preview = self.code_visible
        step.measurements_button.setChecked(self.measurements_visible)
        step.toggled.connect(self._opened)
        return step

    def _opened(self, opened):
        # Keep the opened record in place instead of jumping to the end.
        if opened:
            self.follow.setChecked(False)
        else:
            C.QTimer.singleShot(0, self._settle)

    def _settle(self):
        bar = self.chat.verticalScrollBar()
        self.follow.setChecked(bar.value() >= bar.maximum())

    def _follow(self, enabled):
        self.chat.pinned = enabled
        self.chat.pin()
        self.follow.setVisible(not enabled and self.pages.currentWidget() is self.chat)
        self._place()

    @property
    def tokens(self):
        """What the turns of this task have used so far."""
        return sum(step.row["tokens"] or 0 for step in self.chat.messages.values() if step.row)

    # One task

    def open_session(self, folder):
        self.folder = Path(folder)
        self.chat.messages = {}  # earlier turns stay on screen, the numbers start again
        self.chat.active = None
        self.live = True
        self.unreadable = False
        self.outcome = self.reason = ""
        self.preparing = self.write("正在准备首轮观测…")
        self.follow.setChecked(True)
        self.timer.start(100)
        self.refresh()

    def refresh(self):
        if self.pending is not None:
            folder, live, job = self.pending
            if not job.done():
                return
            self.pending = None
            if folder == self.folder and live == self.live:
                try:
                    self._show_rows(job.result())
                except Exception:  # noqa: BLE001 - transient or malformed records cannot disable controls
                    if not self.unreadable:
                        self.unreadable = True
                        self.write("对话记录暂不可用，请查看原始日志。", "error")
                if not live:
                    self.timer.stop()
                    self._close_session()
                    return
        if self.folder is not None:
            self.pending = (
                self.folder,
                self.live,
                self.reader.submit(_display_rows, self.folder, self.live),
            )

    def _show_rows(self, rows):
        if rows:
            self.preparing.hide()
            self.chat.sync(rows)
            self.chat.pin()

    def _close_session(self):
        self.preparing.hide()
        if self.reason:
            self.write(self.reason, "error")
        self._outcome(self.outcome, "error" if self.reason else None)
        self.settled.emit(self.outcome)

    def _outcome(self, text, status=None):
        # The outcome of a finished task repeats the answer that already stands in its last turn.
        last = next(reversed(self.chat.messages.values()), None)
        said = last.prose.text() if last else ""
        rest = text.replace(said, "").strip(" ·\n") if said else text
        rest = "" if rest == "已结束" else rest
        if not rest and last and last.finish_status not in (None, "done"):
            rest = "任务未完成"
        warning = status in ("cancelled", "failure_limit", "limit", "error") or rest.startswith(
            ("任务未完成", "提前结束", "已暂停", "执行失败")
        )
        count = sum(step.call_count for step in self.chat.messages.values())
        if not count:
            if rest:
                self.write(rest, "warning" if warning else "muted")
            return
        foot = W.QFrame(objectName="outcome")
        row = layout(foot, row=True, space=14)
        row.setContentsMargins(0, 9, 0, 0)
        if rest:
            row.addWidget(Text(rest, "warning" if warning else "muted"), 1)
            self.add(foot)
        else:
            if last.finish_status == "done" and status in (None, "done", "task") and text == said:
                row.addWidget(label("已完成", "success"))
            last.layout().addWidget(foot)
        row.addWidget(label(f"{count} 步", "muted"))
        if not rest:
            row.addStretch()
        code = W.QPushButton(icon("code", FAINT), "收起代码" if self.code_visible else "显示代码",
                             objectName="showCode")
        code.clicked.connect(lambda: self.show_code(not self.code_visible))
        log = W.QPushButton(icon("log", FAINT), "原始日志", objectName="link")
        log.clicked.connect(lambda: self.show_raw(True))
        for button in (code, log):
            button.setCursor(Qt.PointingHandCursor)
            row.addWidget(button)

    def finish(self, text):
        if self.live:
            self.live = False
            self.outcome = str(text)
            self.timer.start(20)
            self.refresh()

    def shutdown(self):
        self.timer.stop()
        self.folder = self.pending = None
        self.reader.shutdown(wait=False, cancel_futures=True)
