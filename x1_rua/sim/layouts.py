"""Versioned station layouts shared by the desktop and physics processes."""
from dataclasses import dataclass, replace
from random import Random


@dataclass(frozen=True)
class Layout:
    title: str
    shaker: tuple = (684, 375)
    cup: tuple = (708, -321)
    # Placement slots in mm: centre XY, footprint and height. Historical runs use boxes.
    left: tuple | None = (549, 246, 36, 30, 74)
    right: tuple | None = None
    extra: tuple = ()
    service: bool = False


WIDE = (708, -388)
TALL = Layout("偏置 · 烈酒杯与高杯（120 mm）", cup=WIDE, right=(553, -223, 50, 48, 120))
# Display order: unobstructed grasps, individual cups, arrays, then tall bottles.
LAYOUTS = {
    "default": Layout("原始桌面 · 无障碍", (694, 298), (728, -258), None),
    "offset": Layout("双杯对照 · 仅偏置", cup=WIDE, left=None),
    "single": Layout("偏置 · 壶侧烈酒杯"),
    "dual": Layout("偏置 · 两只酒杯（杯侧高 88 mm）", cup=WIDE, right=(553, -223, 50, 48, 88)),
    "tall": TALL,
    "bar": Layout(
        "调酒台 · 基酒瓶、酒杯与冰桶", (694, 274), (718, -258),
        (554, 195, 52, 52, 80), (563, -165, 58, 58, 122),
        ((763, -468, 76, 76, 205), (870, -513, 70, 70, 180),
         (958, 338, 74, 74, 97), (865, 536, 79, 79, 140)), service=True,
    ),
    "divider": replace(TALL, title="酒杯阵列 · 中央排杯",
                       extra=((645, 0, 190, 42, 130),)),
    "stagger-low": replace(TALL, title="酒杯阵列 · 壶侧矮杯（85 mm）",
                           extra=((643, 175, 46, 116, 85), (692, -200, 46, 118, 145))),
    "stagger": replace(TALL, title="酒杯阵列 · 交错排杯",
                       extra=((643, 175, 46, 116, 135), (692, -200, 46, 118, 145))),
    "posts-wide": replace(TALL, title="双杯双瓶 · 酒瓶各退 45 mm",
                          extra=((669, 224, 44, 44, 205), (696, -237, 44, 44, 205))),
    "posts": replace(TALL, title="双杯双瓶 · 壶杯内侧",
                     extra=((669, 269, 44, 44, 205), (696, -282, 44, 44, 205))),
    "divider-high": replace(TALL, title="酒瓶阵列 · 中央排瓶",
                            extra=((645, 0, 190, 42, 235),)),
}

# Retired layouts only reconstruct old trajectories. They are not selectable.
_REPLAY_LAYOUTS = {
    "single-01": Layout("历史单挡块 01", (674, 405), left=(551, 267, 42, 38, 110)),
    "single-02": Layout("历史单挡块 02", (674, 405), left=(570, 255, 42, 38, 110)),
    "single-05": Layout("历史单挡块 05", (694, 364)),
    "dual-01": Layout("历史双挡块 01", right=(553, -201, 50, 48, 120)),
    "dual-02": Layout("历史双挡块 02", right=(553, -194, 50, 48, 120)),
    "dual-05": Layout("历史双挡块 05", cup=WIDE, right=(565, -223, 50, 48, 88)),
    "dual-06": Layout("历史双挡块 06", cup=WIDE, right=(594, -223, 50, 48, 88)),
}


def resolve_layout(name, *, replay=False):
    """Reconstruct a preset or a reproducible random tabletop for stress tests."""
    if replay and name in _REPLAY_LAYOUTS:
        return _REPLAY_LAYOUTS[name]
    if name in LAYOUTS:
        return LAYOUTS[name]
    prefix, _, seed = name.partition("-")
    if prefix != "random" or not seed.isascii() or not seed.isdigit() or len(seed) > 9:
        raise ValueError(f"未知场景 {name}")
    rng = Random(int(seed))
    shaker = (rng.randint(665, 710), rng.randint(315, 410))
    cup = (rng.randint(685, 735), -rng.randint(310, 410))
    # Reserve initial footprints only. Do not use the planner to filter cases.
    occupied = [(*xy, 100, 100) for xy in (shaker, cup)]
    occupied.extend([(470, y, 150, 155) for y in (268, -264)])
    boxes = []
    count = rng.randint(3, 6)
    for _ in range(200):
        x, y = rng.randint(535, 790), rng.randint(-310, 310)
        w, d = rng.randint(30, 95), rng.randint(30, 95)
        if any(2 * abs(x - a) < w + u + 10 and 2 * abs(y - b) < d + v + 10
               for a, b, u, v in occupied):
            continue
        occupied.append((x, y, w, d))
        boxes.append((x, y, w, d, rng.randint(60, 220)))
        if len(boxes) == count:
            return Layout(f"随机酒具 · {seed}", shaker, cup, None, None, tuple(boxes))
    raise ValueError("无法生成无重叠的桌面布局")


def recorded_layout(report, directory):
    if "layout" in report:
        return report["layout"]
    if not report.get("obstacles"):
        return "default"
    # The first trials recorded only flags. These are their original run names.
    legacy = {
        "barrier-01": "single-01", "barrier-02": "single-02",
        "barrier-05": "single-05", "barrier-06": "single-05",
        "dual-barrier-01": "dual-01", "dual-barrier-02": "dual-02",
        "dual-barrier-03": "tall", "dual-barrier-04": "tall",
        "dual-barrier-05": "dual-05", "dual-barrier-06": "dual-06",
    }
    return legacy.get(directory.name, "dual" if report.get("cup_barrier") else "single")
