"""The session model matches SAM3 outlines to named objects using their reference pictures."""

import re
from datetime import datetime
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .l1.tracking import mask_iou
from .model import message
from .prompts import read
from .trace import archive
from .words import same_name

ANSWER_S = 35.0  # Two head-camera identification requests timed out at 8 s.
SAME_OUTLINE = 0.8  # overlap from which two outlines are the same one
COLORS = ((255, 80, 80), (80, 200, 255), (255, 210, 0), (120, 255, 120), (255, 120, 255), (255, 160, 60))


def numbered(rgb, masks):
    """Outlines with a number each. A number moves aside when another one is already there."""
    im = rgb.copy()
    for n, mask in enumerate(masks):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, contours, -1, COLORS[n % len(COLORS)], 2)
    page = Image.fromarray(im)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=20)
    h, w = rgb.shape[:2]
    turn = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    taken = []
    for n, mask in enumerate(masks):
        v, u = np.nonzero(mask)
        x, y = float(np.median(u)), float(np.median(v))
        color = COLORS[n % len(COLORS)]
        spots = ((x + r * np.cos(t), y + r * np.sin(t)) for r in range(0, max(h, w), 14) for t in turn)
        spot = next(((a, b) for a, b in spots if 16 < a < w - 16 and 14 < b < h - 14
                     and all(abs(a - c) > 32 or abs(b - d) > 26 for c, d in taken)), (x, y))
        taken.append(spot)
        draw.line((x, y, *spot), fill=color, width=2)
        draw.rectangle((spot[0] - 14, spot[1] - 12, spot[0] + 14, spot[1] + 12), fill=(0, 0, 0), outline=color)
        draw.text(spot, str(n + 1), font=font, fill=(255, 255, 255), anchor="mm")
    return np.asarray(page)


def pooled(matches):
    """The candidates of all names, from left to right as people count. Two words may outline the same thing."""
    found = []
    for mask, score in (match for some in matches.values() for match in some):
        mask = np.asarray(mask, bool)
        if all(mask_iou(mask, other) <= SAME_OUTLINE for other, _ in found):
            found.append((mask, score))
    return sorted(found, key=lambda m: np.nonzero(m[0])[1].mean())


def numbers(reply, names, count):
    """A line "name = 2+5" for each name as [2, 5], null as []. A remark may follow, or another name of the same thing."""
    lines = re.findall(r"^\s*(.+?)\s*=\s*(null|\d+(?:\s*\+\s*\d+)*)(?!\d)", reply, re.MULTILINE)
    told = {same_name(name): [] if picks == "null" else sorted({int(n) for n in picks.split("+")})
            for name, picks in lines}
    for name in names:
        if same_name(name) not in told:
            raise ValueError(f"模型没有给出“{name}”的编号")
        if any(not 1 <= n <= count for n in told[same_name(name)]):
            raise ValueError("模型回答了不存在的编号")
    return {name: told[same_name(name)] for name in names}


class Identifier:
    """Ask about one picture. Tracking goes on meanwhile, only the calling tool waits."""

    def __init__(self, model, references, directory, notify, cancel):
        self.model, self.references = model, references
        self.directory, self.notify, self.cancel = directory, notify, cancel

    def __call__(self, rgb, matches):
        """Return the matched outline and score for each name, or None for an absent object."""
        names, found = list(matches), pooled(matches)
        masks = [mask for mask, _ in found]
        user = message("user", f"要找的物体：{'、'.join(names)}\n依次为现场图、编号图。", [rgb, numbered(rgb, masks)])
        user["content"] = self.references(*names) + user["content"]
        start = monotonic()
        with archive(self.directory / datetime.now().strftime("identify_%H%M%S_%f"), self.notify, self.cancel) as record:
            record.update(kind="identify", names=names, candidates=len(masks))
            system = message("system", read("runtime/identify.txt"))
            reply = self.model.answer([system, user], self.cancel, timeout=ANSWER_S)
            chosen = numbers(reply, names, len(masks)) if reply is not None else {name: [] for name in names}
            record.update(chosen=chosen)
        told = "，".join(f"{name} {'+'.join(map(str, picks)) or 'null'}" for name, picks in chosen.items())
        self.notify(f"辨认 · {told}，共 {len(masks)} 个候选，{monotonic() - start:.1f} 秒")
        return {name: (np.any([masks[n - 1] for n in picks], 0), max(found[n - 1][1] for n in picks)) if picks else None
                for name, picks in chosen.items()}
