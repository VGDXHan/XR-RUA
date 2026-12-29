"""Bounded TCP search and local corner blends in lift_link, metres.

The grid proposes a route. Only the subsequent IK and full arm checks can accept it.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise, product

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ..config import ARMS
from .geometry import INFLATION, INFLATION_WEIGHT, PLAN_GAP, arm_boxes, body_boxes

CELL = 0.020
PADDING = 12  # 24 cm either side of the endpoints
MAX_EXPANSIONS = 12000
MAX_INTERVALS = 255


@dataclass(frozen=True)
class RouteOptions:
    """Internal planning preferences. Never adjust the collision margin."""

    smoothness: float = 1.0
    inflation_mm: float = INFLATION * 1000
    inflation_weight: float = INFLATION_WEIGHT
    backend: str = "astar"

    def __post_init__(self):
        if not 0 <= self.smoothness <= 1:
            raise ValueError("圆滑程度须在 0 到 1 之间")
        if not 0 <= self.inflation_mm <= 500:
            raise ValueError("膨胀半径须在 0 到 500 mm 之间")
        if not 0 <= self.inflation_weight <= 100:
            raise ValueError("膨胀权重须在 0 到 100 之间")
        if self.backend not in ("astar", "joint"):
            raise ValueError("规划后端须为 astar 或 joint")


DEFAULT_ROUTING = RouteOptions()


def _inflation(blocked, step, options):
    """Additional travel cost outside the forbidden volume, in 3D."""
    radius = options.inflation_mm / 1000
    if not radius or not options.inflation_weight or not blocked.any():
        return None
    distance = distance_transform_edt(~blocked, sampling=step)
    return options.inflation_weight * np.maximum(0.0, 1 - distance / radius) ** 2


def _bounds(kin, arm, row, world, start, opening, *, split=False):
    """Inflate obstacles by the current tool envelope, including the payload."""
    if world.table is None:
        raise ValueError("未识别桌面")
    i = ARMS.index(arm) * 7
    j = 7 - i
    other = ARMS[j // 7]
    tool = arm_boxes(kin, arm, row[i : i + 6], opening, world.held.get(arm), stroke=world.stroke)
    fingers = np.vstack([b.corners() for b in tool if b.link >= 6]) - start
    fixed = arm_boxes(
        kin, other, row[j : j + 6], row[j + 6], world.held.get(other), stroke=world.stroke
    )
    boxes = [world.table, *world.objects, *fixed, *body_boxes()]
    corners = np.stack([b.corners() for b in boxes])
    cloud = world.collision_cloud().data
    # Both branches below apply PLAN_GAP once, after the physical tool envelope.
    lower, upper = world.fixture_bounds
    lo = np.vstack((corners.min(axis=1), lower, cloud))
    hi = np.vstack((corners.max(axis=1), upper, cloud))
    if split:
        # The union AABB can fill a gap between palm, camera and fingers.
        # Refine only when this would incorrectly seal an endpoint.
        lower, upper = [], []
        for b in tool:
            if b.link < 6:
                continue
            # Tile the longest axis to bound a tilted link more tightly.
            axis = b.half.argmax()
            half = b.half.copy()
            half[axis] /= 4
            step = half[axis] * b.axes[0, :, axis]
            radius = abs(b.axes[0]) @ half
            center = b.center[0] - start + np.arange(-3, 4, 2)[:, None] * step
            lower.extend(center - radius)
            upper.extend(center + radius)
        low = lo[:, None] - upper - PLAN_GAP
        high = hi[:, None] - lower + PLAN_GAP
        return low.reshape(-1, 3), high.reshape(-1, 3)
    return lo - fingers.max(axis=0) - PLAN_GAP, hi - fingers.min(axis=0) + PLAN_GAP


def _raster(lo, hi, origin, shape, step=CELL):
    """Rasterize all boxes and depth samples by prefix sums, independent of box volume."""
    low = np.ceil((lo - origin) / step - 1e-8).astype(int).clip(0, shape)
    high = (np.floor((hi - origin) / step + 1e-8).astype(int) + 1).clip(0, shape)
    diff = np.zeros(shape + 1, np.int32)
    for bits in product((0, 1), repeat=3):
        indices = tuple(np.where(bits, high, low).T)
        np.add.at(diff, indices, (-1) ** sum(bits))
    for axis in range(3):
        np.cumsum(diff, axis=axis, out=diff)
    return diff[:-1, :-1, :-1] > 0


def _search(blocked, src, dst, cancelled, penalty=None):
    if blocked[src] or blocked[dst]:
        raise ValueError("A* 起点或终点位于膨胀障碍内")
    # Six neighbours, Manhattan heuristic. Prefer fewer remaining steps on ties.
    cost = {src: 0}
    parents = {src: None}
    todo = [(0, 0, 0, src)]
    expanded = 0
    while todo:
        _, _, spent, node = heappop(todo)
        if spent != cost[node]:
            continue
        if expanded % 64 == 0 and cancelled():
            raise InterruptedError("规划已取消")
        if node == dst:
            points = []
            while node is not None:
                points.append(node)
                node = parents[node]
            return np.array(points[::-1])
        expanded += 1
        if expanded > MAX_EXPANSIONS:
            raise ValueError("A* 超过搜索节点上限")
        for axis in range(3):
            for delta in (-1, 1):
                nxt = list(node)
                nxt[axis] += delta
                key = tuple(nxt)
                if not 0 <= key[axis] < blocked.shape[axis] or blocked[key]:
                    continue
                value = spent + 1
                if penalty is not None:
                    value += 0.5 * (penalty[node] + penalty[key])
                if cost.get(key, np.inf) <= value:
                    continue
                cost[key] = value
                parents[key] = node
                d = sum(abs(a - b) for a, b in zip(key, dst))
                heappush(todo, (value + d, d, value, key))
    raise ValueError("A* 未找到可通行路径")


def _shortcut(points, lo, hi, penalty, origin, step, direct_ok, cancelled):
    """Pull the polyline taut without cutting through any inflated box.

    A grid cell can hide a thin obstacle. Intersect the continuous segment
    against the slabs, not just its end cells. Retain at least one bend
    to compare against the direct motion when it also passed validation.
    """

    def cost(a, b):
        length = np.linalg.norm(b - a)
        if penalty is None:
            return length
        n = max(2, int(np.ceil(length / step.min() * 2)))
        probes = np.linspace((a - origin) / step, (b - origin) / step, n + 1)
        values = map_coordinates(penalty, probes.T, order=1, mode="nearest")
        return length * (1 + 0.5 * (values[:-1] + values[1:]).mean())

    cumulative = np.r_[0.0, np.cumsum([cost(a, b) for a, b in pairwise(points)])]
    keep = [0]
    while keep[-1] < len(points) - 1:
        if cancelled():
            raise InterruptedError("规划已取消")
        i = keep[-1]
        last = len(points) - 1 if i else len(points) - 2
        for j in range(last, i + 1, -1):
            d = points[j] - points[i]
            moving = abs(d) > 1e-10
            if not moving.any():
                continue
            start = points[i]
            fixed = ((start >= lo) & (start <= hi))[:, ~moving].all(1)
            a = (lo[fixed][:, moving] - start[moving]) / d[moving]
            b = (hi[fixed][:, moving] - start[moving]) / d[moving]
            enter = np.minimum(a, b).max(1, initial=0)
            leave = np.maximum(a, b).min(1, initial=1)
            if not (enter <= leave).any() and cost(start, points[j]) <= cumulative[j] - cumulative[i]:
                keep.append(j)
                break
        else:
            keep.append(i + 1)
    result = points[keep]
    if direct_ok:
        detour_cost = sum(cost(a, b) for a, b in pairwise(result))
        if cost(points[0], points[-1]) <= detour_cost:
            return points[[0, -1]]
    return result


def detour(
    kin,
    arm,
    row,
    world,
    start,
    goal,
    grips,
    cancelled,
    *,
    exclusions=(),
    options=DEFAULT_ROUTING,
    direct_ok=False,
):
    """Return exact endpoints, corners and each corner's available blend length."""
    if cancelled():
        raise InterruptedError("规划已取消")
    opening = row[7 * ARMS.index(arm) + 6]
    opening = max(opening, grips.get(arm, opening))
    lo, hi = _bounds(kin, arm, row, world, start, opening)
    offset = np.rint((goal - start) / CELL).astype(int)
    step = np.full(3, CELL)
    if any(((lo <= p) & (p <= hi)).all(1).any() for p in (start, start + offset * CELL)):
        # Keep the exact target instead of snapping it into the obstacle.
        np.divide(goal - start, offset, out=step, where=offset != 0)
        lo, hi = _bounds(kin, arm, row, world, start, opening, split=True)
    # Rejections are local to this IK branch and this planning request.
    # They must never replace measured obstacles or mask either endpoint.
    for point, radius in exclusions:
        lo = np.vstack((lo, point - radius))
        hi = np.vstack((hi, point + radius))
    shape = abs(offset) + 2 * PADDING + 1
    if not offset.any() or shape.max() > 150 or np.prod(shape) > 900000:
        raise ValueError("A* 位移超出局部栅格范围")
    src = PADDING - np.minimum(offset, 0)
    origin = start - src * step
    blocked = _raster(lo, hi, origin, shape, step)
    penalty = _inflation(blocked, step, options)
    if direct_ok:
        # A clear straight line has the lowest possible cost in free space.
        line = np.linspace(src, src + offset, 2 * int(abs(offset).sum()) + 1)
        if penalty is None or not map_coordinates(penalty, line.T, order=1).any():
            return np.array([start, goal]), np.empty(0)
    path = _search(blocked, tuple(src.tolist()), tuple((src + offset).tolist()), cancelled, penalty)
    turns = np.flatnonzero(np.any(np.diff(path, n=2, axis=0), axis=1)) + 1
    if not len(turns):
        # The TCP line may be clear even though another link collides.
        # Let the caller obtain a witness from that line before searching again.
        return np.array([start, goal]), np.empty(0)
    points = origin + path[np.r_[0, turns, len(path) - 1]] * step
    points[0], points[-1] = start, goal
    points = _shortcut(points, lo, hi, penalty, origin, step, direct_ok, cancelled)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    widths = 0.5 * np.minimum(lengths[:-1], lengths[1:])
    # A right-angle blend displaces the vertex by sqrt(2) * width / 6.
    # Shrink each blend near obstacles. Full arm validation remains mandatory.
    for i, point in enumerate(points[1:-1]):
        gap = np.maximum(np.maximum(lo - point, point - hi), 0)
        widths[i] = min(widths[i], 3 * np.linalg.norm(gap, axis=1).min())
    return points, widths * options.smoothness


class Polyline:
    """Parameterize by unrounded arc length. Blend only inside each corner window."""

    def __init__(self, points, widths=()):
        self.points = np.asarray(points)
        delta = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        self.s = np.r_[0.0, np.cumsum(lengths)]
        self.length = self.s[-1]
        self.widths = np.asarray(widths)
        if self.length:
            self.bends = np.diff(delta / lengths[:, None], axis=0)

    def positions(self, u):
        if not self.length:
            return np.broadcast_to(self.points[0], (len(u), 3))
        s = u * self.length
        pts = np.column_stack([np.interp(s, self.s, col) for col in self.points.T])
        for k, width, bend in zip(self.s[1:-1], self.widths, self.bends):
            if width > 0:
                w = np.maximum(width - abs(s - k), 0) ** 3 / (6 * width**2)
                pts += w[:, None] * bend
        return pts

    def grid(self, angle):
        if not self.length:
            return np.linspace(0, 1, max(2, int(np.ceil(angle / 0.08))) + 1)
        if self.length > MAX_INTERVALS * 0.040:
            raise ValueError("IK 采样点超过上限")
        corners = self.s[1:-1]
        # Adjacent blends can meet at the same point up to floating-point noise.
        edge = np.unique(
            np.round(np.r_[self.s, corners - self.widths, corners + self.widths] / self.length, 12)
        )
        count = np.maximum(
            1, np.ceil(np.diff(edge) * max(2, self.length / 0.040, angle / 0.08) - 1e-9).astype(int)
        )
        return np.r_[
            0.0, np.concatenate([np.linspace(a, b, n + 1)[1:] for a, b, n in zip(edge, edge[1:], count)])
        ]
