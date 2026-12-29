"""Icons for what the workbench depends on, and how far both grippers are open. Shows only, sends nothing."""

from PyQt5 import QtCore as C
from PyQt5 import QtGui as G
from PyQt5 import QtWidgets as W
from PyQt5.QtCore import Qt

from .config import GRIPPER_FULL_OPEN
from .l0 import aperture
from .l1.feedback import KEPT_THRESHOLD

OK, OFF, SLOW, BAD = "#116857", "#65706e", "#91540f", "#a33e2d"
INK = "#475452"


def grip(ratio, frames=()):
    """Opening share, width and state of one gripper from its feedback."""
    if ratio <= 0.05:
        return ratio, "", "闭合", INK
    if ratio <= aperture.POINTS[-1][1]:
        width = f"{aperture.width(ratio) * 1000:.0f} mm"
        if aperture.measured_width(ratio) is None:
            width = "约 " + width  # below the smallest measured opening
    else:
        width = f">{aperture.MAX_WIDTH * 1000:.0f} mm"
    # Negative effort resists closing. An end stop proves nothing.
    loaded = [f.effort is not None and f.effort < -KEPT_THRESHOLD
              and 0.05 < f.position / GRIPPER_FULL_OPEN <= 0.92 for f in frames]
    if loaded and all(loaded):
        return ratio, width, "持物", OK
    return ratio, width, "全开" if ratio > 0.92 else "张开", INK


def _icon(p, kind, x, y, color):
    p.save()
    p.translate(x, y)
    p.scale(.75, .75)
    p.setPen(G.QPen(G.QColor(color), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)

    def line(*points):
        p.drawPolyline(G.QPolygonF([C.QPointF(*q) for q in points]))

    if kind == "arm":
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor(color))
        p.drawEllipse(C.QPointF(10, 10), 5, 5)
        halo = G.QColor(color)
        halo.setAlpha(22)
        p.setBrush(halo)
        p.drawEllipse(C.QPointF(10, 10), 9, 9)
    elif kind == "camera":
        p.drawRoundedRect(C.QRectF(1, 5, 18, 12), 2.5, 2.5)
        p.drawEllipse(C.QPointF(10, 11), 3.4, 3.4)
        line((6, 5), (7.5, 2.5), (12.5, 2.5), (14, 5))
    elif kind == "cube":
        line((10, 1.5), (18, 5.8), (18, 14.2), (10, 18.5), (2, 14.2), (2, 5.8), (10, 1.5))
        line((2, 5.8), (10, 10), (18, 5.8))
        line((10, 10), (10, 18.5))
    else:
        p.drawRoundedRect(C.QRectF(1.5, 3, 17, 11.5), 3, 3)
        line((6, 14.5), (6, 18), (10, 14.5))
        for dot in (6, 10, 14):
            p.drawPoint(C.QPointF(dot, 8.8))
    p.restore()


class StatusBar(W.QAbstractButton):
    def __init__(self):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(True)
        self.setFixedHeight(44)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Fixed)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.devices = {}  # name: icon, state, colour, details
        self.grips = {"左爪": None, "右爪": None}
        self.toggled.connect(self._tooltip)

    def show_state(self, devices, grips):
        if (devices, grips) != (self.devices, self.grips):
            self.devices, self.grips = devices, grips
            self._tooltip()
            self.update()

    def _tooltip(self):
        lines = [f"{name}  {state}  {detail}".strip()
                 for name, (_, state, _, detail) in self.devices.items()]
        for name, value in self.grips.items():
            reading = "无反馈" if value is None else " · ".join(filter(None, value[1:3]))
            lines.append(f"{name}  {reading}")
        lines.append("收起夹爪状态" if self.isChecked() else "展开夹爪状态")
        self.setToolTip("\n".join(lines))
        self.setAccessibleName("，".join(lines))

    def _trigger(self):
        width = 102 if self.width() >= 430 else 84
        if not self.isChecked():
            width = 78 if self._held_label() else 54
        return C.QRect(self.width() - width, 3, width, 38)

    def _held_label(self):
        held = [name for name, value in self.grips.items() if value and value[2] == "持物"]
        if len(held) == 2:
            return "双爪持物"
        return held[0] + "持物" if held else ""

    def hitButton(self, pos):
        return self._trigger().contains(pos)

    def mouseMoveEvent(self, event):
        self.setCursor(Qt.PointingHandCursor if self.hitButton(event.pos()) else Qt.ArrowCursor)
        self.update()
        super().mouseMoveEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.click()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        trigger = self._trigger()
        if self.devices:
            self._summary(p, trigger.left())
        p.setPen(Qt.NoPen)
        if self.underMouse() and self.hitButton(self.mapFromGlobal(G.QCursor.pos())):
            p.setBrush(G.QColor(21, 41, 34, 12))
            p.drawRoundedRect(trigger, 6, 6)
        if self.hasFocus() and self.testAttribute(Qt.WA_KeyboardFocusChange):
            p.setPen(G.QPen(G.QColor(OK), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(trigger.adjusted(1, 1, -1, -1), 6, 6)
        if self.isChecked():
            for name, y in (("左爪", 14), ("右爪", 30)):
                self._grip(p, trigger, y, name[0], self.grips[name])
        else:
            held = self._held_label()
            self._text(p, trigger.adjusted(6, 0, -18, 0), held or "夹爪", OK if held else INK, 12)
        x, dy = self.width() - 12, 2 if self.isChecked() else -2
        p.setPen(G.QPen(G.QColor(INK), 1.3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        p.drawPolyline(C.QPointF(x - 4, 22 + dy), C.QPointF(x, 22 - dy), C.QPointF(x + 4, 22 + dy))

    def _summary(self, p, right):
        _, robot, color, _ = self.devices["机器人"]
        cams = [v[1] for v in self.devices.values() if v[0] == "camera"]
        rate = cams[0]
        if len(set(cams)) > 1:
            rate = f"缺 {cams.count('无画面')} 路" if "无画面" in cams else "/".join(v.split()[0] for v in cams) + " fps"
        _, age, tint, _ = self.devices["感知"]
        depth = age if age == "等深度" else "深度 " + age
        items = {"arm": (robot, color), "camera": (rate, BAD if "无画面" in cams else INK),
                 "cube": (depth, INK if tint == OK else tint)}
        for name, (kind, state, color, _) in self.devices.items():
            if kind == "chat" and color == BAD:
                items[kind] = (f"{name} {state}", color)

        size, gap = (13, 18) if self.width() >= 450 else (12, 10)
        pad = 3 if self.width() < 320 else 5
        font = self.font()
        font.setPixelSize(size)
        metrics = G.QFontMetrics(font)

        def width(text):
            return 15 + (pad + metrics.horizontalAdvance(text) if text else 0)

        def free_space():
            return right - sum(width(text) for text, _ in items.values())

        # Keep the alert icons visible when space only permits their readings in the tooltip.
        for kind, short in (("chat", ""), ("cube", age), ("camera", ""), ("cube", "")):
            if free_space() >= 4 * len(items):
                break
            if kind in items:
                items[kind] = (short, items[kind][1])
        gap = min(gap, free_space() // len(items))
        for kind, (text, color) in reversed(items.items()):
            right -= width(text) + gap
            _icon(p, kind, right, 14.5, color)
            if text:
                self._text(p, C.QRectF(right + 15 + pad, 0, metrics.horizontalAdvance(text) + 2, 44), text, color, size)

    def _text(self, p, rect, text, color, size):
        font = self.font()
        font.setPixelSize(size)
        p.setFont(font)
        p.setPen(G.QColor(color))
        p.drawText(rect, Qt.AlignLeft | Qt.AlignVCenter, text)

    def _grip(self, p, trigger, y, label, value):
        color = G.QColor(value[3] if value else OFF)
        self._text(p, C.QRectF(trigger.left() + 5, y - 8, 14, 16), label, color, 11)
        bar = C.QRectF(trigger.left() + 24, y - 1.5, trigger.width() - 48, 3)
        if value is None:
            p.setPen(G.QPen(color, 1, Qt.DashLine))
            p.drawLine(C.QPointF(bar.left(), y + .5), C.QPointF(bar.right(), y + .5))
            return
        p.setPen(Qt.NoPen)
        p.setBrush(G.QColor(42, 65, 61, 33))
        p.drawRoundedRect(bar, 1.5, 1.5)
        half = bar.width() * min(1, max(0, value[0])) / 2
        mid = bar.center().x()
        shade = G.QColor("#9c269782" if value[2] == "持物" else "#75627875")
        p.fillRect(C.QRectF(mid - half, bar.top(), 2 * half, 3), shade)
        p.setBrush(color)
        for x in (mid - half - 3, mid + half):
            p.drawRoundedRect(C.QRectF(x, y - 4.5, 3, 9), 1, 1)
