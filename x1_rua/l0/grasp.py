"""Generate oriented grasps and collision-checked approaches. No device I/O."""

from dataclasses import dataclass, replace

import numpy as np

from . import aperture
from .geometry import Check, aux_backoff, check_path, finger_half
from .planner import RouteBlocked


def unit(vector):
    v = np.asarray(vector, float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-6:
        raise ValueError("方向须为非零三维向量")
    return v / np.linalg.norm(v)


@dataclass(frozen=True)
class Grasp:
    position: tuple
    approach: tuple
    closing: tuple
    width: float
    entry_offset: tuple | None = None

    @property
    def rotation(self):
        return np.column_stack((self.approach, self.closing, np.cross(self.approach, self.closing)))

    @property
    def pregrasp(self):
        if self.entry_offset is not None:
            return np.add(self.position, self.entry_offset)
        return np.asarray(self.position) - 0.105 * np.asarray(self.approach)


def candidates(item, *, approach=None, closing=None, height=None, arm=None):
    center = np.array(item["center"], float)
    size = np.array(item["size"], float)
    if height is not None:
        if not abs(height - center[2]) <= size[2] * 0.5:
            raise ValueError("抓取高度超出物体")
        center[2] = height
    if approach is None:
        if closing is not None:
            raise ValueError("请同时指定接近方向")
        directions = [[np.cos(a), np.sin(a), 0.0] for a in np.deg2rad([0, -25, 25, -50, 50, -80, 80, 180])]
    else:
        directions = [approach]
    result = []
    for direction in directions:
        a = unit(direction)
        if closing is None:
            c = unit(np.cross([0, 0, 1] if abs(a[2]) < 0.95 else [1, 0, 0], a))
        else:
            c = unit(closing)
            if abs(a @ c) > 1e-4:
                raise ValueError("夹爪闭合方向必须垂直接近方向")
            c = unit(c - a * (a @ c))
        width = projected_width(item, c)
        position = center
        if item["shape"] in ("cylinder", "sphere"):
            position = center - aux_backoff(arm, max(size[:2]) / 2, a) * a
        result.append(Grasp(tuple(position.tolist()), tuple(a.tolist()), tuple(c.tolist()), width))
    return result


@dataclass(frozen=True)
class Route:
    grasp: Grasp
    rows: np.ndarray | None
    clearance: float
    reason: str
    via: str = ""
    reachable: bool = False
    opening: float | None = None  # command, never a closure
    open_at: int | None = None  # stationary joint sample before insertion
    collision: Check | None = None
    lift_clear: bool | None = None  # geometric lookahead only, not a grasp/contact claim


def required_width(grasp, item=None):
    width = grasp.width
    if item is not None:
        # A new observation can widen slightly without invalidating the pose.
        width = max(width, projected_width(item, np.asarray(grasp.closing)))
    return width + aperture.GRASP_MARGIN


def projected_width(item, closing):
    size = np.asarray(item["size"])
    if item["shape"] == "sphere":
        return float(max(size))
    if item["shape"] == "cylinder":
        return float(np.linalg.norm(closing[:2]) * max(size[:2]) + abs(closing[2]) * size[2])
    return float(abs(closing) @ size)


def approach_path(planner, frame, arm, target, grasp, cancelled):
    """Use the shared transit planner up to the start of the fixed insertion."""
    start = frame.row[0:6] if arm == "left" else frame.row[7:13]
    index = 6 if arm == "left" else 13
    required = required_width(grasp)
    row = frame.row.copy()
    opening = None
    sweep = None
    if frame.world.stroke is not None:
        if row[index] * frame.world.stroke < required:
            return Route(grasp, None, 0.0, "实测开度不足，需留 8 mm 余量")
    elif aperture.available(row[index]) < required:
        try:
            opening = aperture.command_for(required, extra=0.002)
        except ValueError as exc:
            reason = str(exc)
            if frame.items[target]["shape"] == "cylinder" and abs(grasp.closing[2]) > .99:
                reason = "闭合轴竖直，按物高计算。侧抓可省略 closing。" + reason
            return Route(grasp, None, 0.0, reason)
        sweep = check_path(planner.kin, frame.world, frame.row, {}, {arm: opening})
        if not sweep.ok:
            # Delaying the opening helps only if travel can start safely.
            initial = check_path(planner.kin, frame.world, frame.row, {arm: start[None]})
            if not initial.ok:
                return Route(grasp, None, initial.clearance, initial.reason, opening=opening, collision=initial)
        row[index] = aperture.planned_ratio(opening)
    rot = grasp.rotation
    position = np.asarray(grasp.position)
    entries = [grasp.pregrasp]
    if grasp.entry_offset is None and frame.world.stroke is not None and frame.items[target]["shape"] == "cylinder":
        # An upright vessel also admits a straight vertical insertion with
        # the same closing axis. Start above the rim with both fingers clear.
        item = frame.items[target]
        top = item["center"][2] + item["size"][2] / 2
        entries.append(np.r_[position[:2], top + finger_half()[2] + 0.02])
    failure = None
    for pre in entries:
        if cancelled():
            raise InterruptedError("规划已取消")
        try:
            ready = planner.solve(arm, start, pre, rot)
            approach = planner.cartesian(arm, ready, position, rot, "line", gentle=True)
            check = check_path(planner.kin, frame.world, row, {arm: approach}, target=target)
            if not check.ok:
                failure = Route(grasp, None, check.clearance, check.reason, reachable=True, collision=check)
                continue
        except ValueError as exc:
            failure = failure or Route(grasp, None, 0.0, str(exc))
            continue

        # Try opening here, then at the pregrasp if the initial sweep or
        # open transit is blocked. No target contact exemption while opening.
        for late in ((False, True) if opening is not None else (False,)):
            if cancelled():
                raise InterruptedError("规划已取消")
            if late:
                sweep = check_path(planner.kin, frame.world, frame.row, {arm: ready[None]}, {arm: opening})
            if sweep is not None and not sweep.ok:
                failure = Route(grasp, None, sweep.clearance, "张爪受阻：" + sweep.reason,
                                reachable=True, collision=sweep)
                continue
            try:
                travel, path_check, via = planner.route(
                    arm, frame.row if late else row, pre, rot, frame.world, cancelled=cancelled, exact=ready
                )
            except ValueError as exc:
                failure = Route(grasp, None, 0.0, str(exc), reachable=True,
                                collision=exc.check if isinstance(exc, RouteBlocked) else None)
                continue
            return Route(
                grasp,
                np.vstack((travel, approach[1:])),
                min(path_check.clearance, check.clearance, sweep.clearance if sweep else np.inf),
                "",
                via,
                True,
                opening,
                None if opening is None else (len(travel) - 1 if late else 0),
            )
    return replace(failure, opening=opening)
