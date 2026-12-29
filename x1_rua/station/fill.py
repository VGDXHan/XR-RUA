"""Read a height threshold from full-resolution, stationary views."""

from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..model import message
from ..prompts import read
from ..trace import archive
ANSWER_S = 8.0


def scale(raw, center, axis, size):
    """Project equal physical heights on the near wall. Leave the cup unobstructed."""
    radius = min(size[:2]) / 2
    toward = raw.pose[:3, 3] - center
    toward -= axis * (toward @ axis)
    near = center + radius * toward / np.linalg.norm(toward)
    levels = near + np.linspace(-.5, .5, 11)[:, None] * size[2] * axis
    rays = (levels - raw.pose[:3, 3]) @ raw.pose[:3, :3] @ raw.k.T
    u, v = (rays[:, :2] / rays[:, 2:]).T
    page = Image.fromarray(raw.rgb).copy()
    draw = ImageDraw.Draw(page)
    spacing = abs(v[0] - v[-1]) / 10
    font = ImageFont.load_default(size=round(spacing * 1.5))
    gap = raw.k[0, 0] * max(size[:2]) / 2 / rays[:, 2].min() + spacing * 2
    x = u.max() + gap
    side = 1
    if x + spacing * 8 > page.width:
        x, side = u.min() - gap, -1
    for i, y in enumerate(v):
        end = x + side * spacing * (1 if i % 2 else 2)
        draw.line((x, y, end, y), fill="black", width=4)
        draw.line((x, y, end, y), fill="cyan", width=2)
        if not i % 2:
            draw.text((end, y), f"{i * 10}%", anchor="lm" if side == 1 else "rm", font=font,
                      fill="white", stroke_width=1, stroke_fill="black")
    return np.asarray(page)


def check_fill(model, views, target, cancel, *, directory, notify):
    messages = [message("system", read("runtime/fill.txt")),
                message("user", f"刻度旁的容器，液面达到杯高的 {target * 100:g}% 了吗？", views)]
    with archive(directory / datetime.now().strftime("fill_%H%M%S_%f"), notify, cancel) as record:
        record.update(kind="fill", target=target)
        reply = model.answer(messages, cancel, timeout=ANSWER_S)
        reached = {"已到": True, "未到": False}.get((reply or "").strip())
        record.update(reached=reached)
    return reached
