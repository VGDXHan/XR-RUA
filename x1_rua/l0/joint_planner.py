"""CPU-only joint-space planning backend: RRT-Connect, C2 smoothing, and TOPP-RA.

Reuses the exact hard collision checker (`check_path`, 0 mm margin, refined link hulls).
No external dependencies beyond NumPy and SciPy.
"""

from __future__ import annotations

import numpy as np

from ..config import HZ
from .geometry import check_path

V_MAX = 1.1
A_MAX = 4.0
J_MAX = 60.0
MAX_SECONDS = 30.0
RRT_STEP = 0.25
CHECK_STEP = 0.015
MAX_ITERS = 600
MAX_NODES = 1200


class JointPolyline:
    """Arc-length parameterized joint polyline with local C2 cubic corner blends.

    For blend widths <= 0.5 * min(adjacent segment lengths), the curve stays
    strictly inside the convex hull of adjacent waypoints and never overshoots
    box joint limits.
    """

    def __init__(self, points, widths=()):
        self.points = np.asarray(points, dtype=np.float64)
        if self.points.ndim != 2 or len(self.points) < 2:
            raise ValueError("JointPolyline requires at least two waypoints")
        delta = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        keep = np.r_[True, lengths > 1e-12]
        if keep.sum() < 2:
            self.points = self.points[[0, -1]]
            self.s = np.array([0.0, 0.0])
            self.length = 0.0
            self.widths = np.empty(0)
            self.bends = np.empty((0, self.points.shape[1]))
            self.dirs = np.zeros((1, self.points.shape[1]))
            return
        if not keep.all():
            self.points = self.points[keep]
            delta = np.diff(self.points, axis=0)
            lengths = np.linalg.norm(delta, axis=1)
        self.s = np.r_[0.0, np.cumsum(lengths)]
        self.length = float(self.s[-1])
        self.dirs = delta / lengths[:, None]
        self.bends = np.diff(self.dirs, axis=0)
        if len(widths):
            w = np.asarray(widths, dtype=np.float64)
            if len(w) != len(self.bends):
                raise ValueError("Corner width count must match interior waypoint count")
            self.widths = np.maximum(w, 0.0)
        else:
            self.widths = np.zeros(len(self.bends), dtype=np.float64)

    def positions(self, u):
        u = np.atleast_1d(np.asarray(u, dtype=np.float64))
        if not self.length:
            return np.broadcast_to(self.points[0], (len(u), self.points.shape[1])).copy()
        s = np.clip(u, 0.0, 1.0) * self.length
        pts = np.column_stack([np.interp(s, self.s, col) for col in self.points.T])
        for k, width, bend in zip(self.s[1:-1], self.widths, self.bends):
            if width > 0.0:
                w = np.maximum(width - np.abs(s - k), 0.0) ** 3 / (6.0 * width * width)
                pts += w[:, None] * bend
        pts[u <= 0.0] = self.points[0]
        pts[u >= 1.0] = self.points[-1]
        return pts

    def derivatives(self, u):
        """Return (q, dq/du, d2q/du2) analytically at parameter values u in [0, 1]."""
        u = np.atleast_1d(np.asarray(u, dtype=np.float64))
        dim = self.points.shape[1]
        if not self.length:
            z = np.zeros((len(u), dim), dtype=np.float64)
            return np.broadcast_to(self.points[0], (len(u), dim)).copy(), z, z.copy()
        L = self.length
        s = np.clip(u, 0.0, 1.0) * L
        pts = np.column_stack([np.interp(s, self.s, col) for col in self.points.T])
        seg = np.searchsorted(self.s[1:-1], s, side="right")
        dq_ds = self.dirs[seg].copy()
        d2q_ds2 = np.zeros((len(u), dim), dtype=np.float64)
        for k, width, bend in zip(self.s[1:-1], self.widths, self.bends):
            if width <= 0.0:
                continue
            d = s - k
            ad = np.abs(d)
            mask = ad < width
            if not mask.any():
                continue
            dm = d[mask]
            rem = width - ad[mask]
            inv_w2 = 1.0 / (width * width)
            pts[mask] += (rem**3 * (inv_w2 / 6.0))[:, None] * bend
            # At d == 0, left/right step cancels the polyline slope jump (+bend).
            dw = -np.where(dm >= 0.0, 1.0, -1.0) * rem * rem * (0.5 * inv_w2)
            # Match side='right' above: at d == 0, seg already has the outgoing slope.
            dw[dm == 0.0] = -0.5
            dq_ds[mask] += dw[:, None] * bend
            d2q_ds2[mask] += (rem * inv_w2)[:, None] * bend
        pts[u <= 0.0] = self.points[0]
        pts[u >= 1.0] = self.points[-1]
        return pts, dq_ds * L, d2q_ds2 * (L * L)

    def grid(self, sub_step=0.04):
        """Include exact corner window boundaries and subdivide uniformly inside."""
        if not self.length:
            return np.array([0.0, 1.0])
        corners = self.s[1:-1]
        edges = [self.s]
        if len(corners):
            edges.extend([corners - self.widths, corners + self.widths, corners])
        knots = np.unique(np.clip(np.round(np.concatenate(edges) / self.length, 12), 0.0, 1.0))
        parts = [np.array([0.0])]
        for a, b in zip(knots[:-1], knots[1:]):
            n = max(1, int(np.ceil((b - a) * self.length / sub_step - 1e-9)))
            parts.append(np.linspace(a, b, n + 1)[1:])
        return np.concatenate(parts)


def corner_widths(points, smoothness=1.0):
    """Maximum convex-hull-safe corner blend width scaled by smoothness."""
    if len(points) < 3 or smoothness <= 0.0:
        return np.zeros(max(0, len(points) - 2), dtype=np.float64)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return 0.5 * np.minimum(lengths[:-1], lengths[1:]) * smoothness


def _rate_ratio(rows, v_max=V_MAX, a_max=A_MAX):
    if len(rows) < 2:
        return 0.0
    vel = float(np.max(np.abs(np.diff(rows, axis=0))) * HZ)
    acc = float(np.max(np.abs(np.diff(rows, n=2, axis=0))) * HZ * HZ) if len(rows) >= 3 else 0.0
    return max(vel / v_max, np.sqrt(acc / a_max))


def _interval_constraints(a0, b0, a1, b1, du, a_max):
    """Return arrays (m, n, r) for m * x_k + n * x_{k+1} <= r at both endpoints."""
    inv = 1.0 / (2.0 * du)
    alpha0 = a0 * inv
    alpha1 = a1 * inv
    m = np.concatenate([b0 - alpha0, -b0 + alpha0, -alpha1, alpha1])
    n = np.concatenate([alpha0, -alpha0, b1 + alpha1, -b1 - alpha1])
    r = np.full(len(m), a_max, dtype=np.float64)
    return m, n, r


def _project_x0_upper(m, n, r, x0_max, x1_max):
    """Exact max x_k in [0, x0_max] s.t. exists x_{k+1} in [0, x1_max] satisfying Ax<=r."""
    eps = 1e-12
    hi = x0_max
    zero_n = np.abs(n) <= eps
    if zero_n.any():
        pos_m = zero_n & (m > eps)
        if pos_m.any():
            hi = min(hi, float(np.min(r[pos_m] / m[pos_m])))
    pos = n > eps
    neg = n < -eps
    # Collect upper bounds x1 <= u_m * x0 + u_c and lower bounds x1 >= l_m * x0 + l_c.
    u_m = np.r_[0.0, -m[pos] / n[pos]]
    u_c = np.r_[x1_max, r[pos] / n[pos]]
    l_m = np.r_[0.0, -m[neg] / n[neg]]
    l_c = np.r_[0.0, r[neg] / n[neg]]
    # Pairwise eliminate x1: (l_m - u_m) * x0 <= u_c - l_c.
    coeff = l_m[:, None] - u_m[None, :]
    rhs = u_c[None, :] - l_c[:, None]
    active = coeff > eps
    if active.any():
        hi = min(hi, float(np.min(rhs[active] / coeff[active])))
    return max(0.0, hi)


def _forward_x1_upper(m, n, r, x0, x1_max):
    eps = 1e-12
    rhs = r - m * x0
    pos = n > eps
    neg = n < -eps
    hi = x1_max
    lo = 0.0
    if pos.any():
        hi = min(hi, float(np.min(rhs[pos] / n[pos])))
    if neg.any():
        lo = max(lo, float(np.max(rhs[neg] / n[neg])))
    if hi < lo - 1e-7:
        return None
    return max(0.0, min(hi, max(lo, hi)))


def toppra_profile(u, dq_du, d2q_du2, v_max=V_MAX, a_max=A_MAX, *, stop_knots=None):
    """Exact 1D TOPP-RA reachability profile for rest-to-rest joint motion.

    Returns (speed, time) arrays where speed = du/dt >= 0 and time starts at 0.
    """
    n_knots = len(u)
    du = np.diff(u)
    if n_knots < 2 or np.any(du <= 0):
        raise ValueError("TOPP-RA requires strictly increasing path knots")
    # Static velocity and zero-acceleration curvature bounds at each knot.
    vel_cap = np.full(n_knots, np.inf, dtype=np.float64)
    abs_a = np.abs(dq_du)
    active_v = abs_a > 1e-9
    if active_v.any():
        per_joint = np.where(active_v, (v_max / np.where(active_v, abs_a, 1.0)) ** 2, np.inf)
        vel_cap = np.minimum(vel_cap, per_joint.min(axis=1))
    # Where dq/du == 0, |d2q/du2| * x <= a_max directly caps x.
    abs_b = np.abs(d2q_du2)
    static_b = (~active_v) & (abs_b > 1e-9)
    if static_b.any():
        per_joint = np.where(static_b, a_max / np.where(static_b, abs_b, 1.0), np.inf)
        vel_cap = np.minimum(vel_cap, per_joint.min(axis=1))
    vel_cap[~np.isfinite(vel_cap)] = (v_max / 1e-4) ** 2
    vel_cap[0] = 0.0
    vel_cap[-1] = 0.0
    if stop_knots is not None:
        vel_cap[np.asarray(stop_knots, dtype=bool)] = 0.0

    # Backward controllable upper bounds U[k] (L[k] == 0 always holds for rest-to-rest).
    upper = vel_cap.copy()
    constraints = []
    for k in range(n_knots - 2, -1, -1):
        c = _interval_constraints(dq_du[k], d2q_du2[k], dq_du[k + 1], d2q_du2[k + 1], du[k], a_max)
        constraints.append(c)
        upper[k] = _project_x0_upper(*c, upper[k], upper[k + 1])
    constraints.reverse()

    # Forward greedy pass picking the highest feasible x[k+1] in [0, upper[k+1]].
    x = np.zeros(n_knots, dtype=np.float64)
    for k in range(n_knots - 1):
        nxt = _forward_x1_upper(*constraints[k], x[k], upper[k + 1])
        if nxt is None:
            raise ValueError("TOPP-RA forward pass failed on steep curvature")
        x[k + 1] = nxt
    x[-1] = 0.0
    speed = np.sqrt(np.maximum(x, 0.0))
    avg = 0.5 * (speed[:-1] + speed[1:])
    if np.any(avg <= 1e-12):
        # Tiny zero-speed stall between identical knots should not divide by zero.
        dt = np.where(avg > 1e-12, du / np.maximum(avg, 1e-12), np.sqrt(2.0 * du / a_max))
    else:
        dt = du / avg
    times = np.r_[0.0, np.cumsum(dt)]
    return speed, times


def toppra_time_law(curve, *, v_max=V_MAX, a_max=A_MAX, smoothness=1.0, gentle=False, jerk_max=J_MAX):
    """Parameterize a JointPolyline (or CubicSpline-like object) at HZ using TOPP-RA."""
    sharp = ()
    if hasattr(curve, "grid") and hasattr(curve, "derivatives"):
        u = curve.grid()
        _, dq_du, d2q_du2 = curve.derivatives(u)
        evaluate = curve.positions
        if curve.length > 0.0 and len(curve.widths):
            sharp = tuple(
                float(s / curve.length)
                for s, w in zip(curve.s[1:-1], curve.widths)
                if w <= 0.0
            )
    else:
        x = curve.x
        u = np.r_[np.linspace(x[:-1], x[1:], 8, endpoint=False).T.ravel(), 1.0]
        dq_du = curve(u, 1)
        d2q_du2 = curve(u, 2)
        evaluate = curve
    stop_knots = np.zeros(len(u), dtype=bool)
    for us in sharp:
        stop_knots |= np.abs(u - us) <= 1e-10
    speed, times = toppra_profile(u, dq_du, d2q_du2, v_max=v_max, a_max=a_max, stop_knots=stop_knots)
    du = np.diff(u)
    dt = np.diff(times)
    total = float(times[-1])
    if total <= 0.0:
        return np.vstack((evaluate(np.array([0.0])), evaluate(np.array([1.0]))))
    ticks = max(2, int(np.ceil(total * HZ * (1.6 if gentle else 1.0))))
    window = round(0.08 * HZ * smoothness)
    weights = np.hanning(2 * window + 3)[1:-1] if window > 0 else None
    while ticks + 2 * window <= int(MAX_SECONDS * HZ):
        t = np.linspace(0.0, total, ticks + 1)
        k = np.searchsorted(times[1:], t).clip(max=len(dt) - 1)
        elapsed = t - times[k]
        dt_k = dt[k]
        acc_u = np.where(dt_k > 1e-12, (speed[k + 1] - speed[k]) / np.maximum(dt_k, 1e-12), 0.0)
        samples = u[k] + elapsed * (speed[k] + 0.5 * elapsed * acc_u)
        samples = np.clip(samples, 0.0, 1.0)
        samples[0] = 0.0
        samples[-1] = 1.0
        if weights is not None:
            padded = np.pad(samples, 2 * window, mode="edge")
            samples = np.convolve(padded, weights / weights.sum(), mode="valid")
            samples[0] = 0.0
            samples[-1] = 1.0
        rows = evaluate(samples)
        ratio = _rate_ratio(rows, v_max=v_max, a_max=a_max)
        if smoothness > 0.0 and len(rows) >= 4:
            jerk = float(np.max(np.abs(np.diff(rows, n=3, axis=0))) * HZ**3)
            ratio = max(ratio, np.cbrt(jerk * smoothness / jerk_max))
        if ratio <= 1.0:
            return rows
        ticks = max(ticks + 1, int(np.ceil(ticks * ratio)))
    raise ValueError("Joint trajectory exceeds duration limit under rate constraints")


def _segment_ok(kin, world, row, arm, grips, a, b, step=CHECK_STEP, min_gap=None):
    dist = float(np.max(np.abs(b - a)))
    n = max(1, int(np.ceil(dist / step)))
    ts = np.linspace(0.0, 1.0, n + 1)[1:]
    pts = a + ts[:, None] * (b - a)
    res = check_path(kin, world, row, {arm: pts}, grips)
    if not res.ok:
        return False
    return min_gap is None or res.clearance >= min_gap


def _extend(kin, world, row, arm, grips, tree_nodes, tree_parents, target, lo, hi, step=RRT_STEP):
    pts = np.asarray(tree_nodes, dtype=np.float64)
    idx = int(np.linalg.norm(pts - target, axis=1).argmin())
    nearest = pts[idx]
    delta = target - nearest
    dist = float(np.max(np.abs(delta)))
    if dist < 1e-6:
        return idx, "reached"
    if dist > step:
        candidate = np.clip(nearest + delta * (step / dist), lo, hi)
        status = "advanced"
    else:
        candidate = target
        status = "reached"
    if not _segment_ok(kin, world, row, arm, grips, nearest, candidate):
        return None, "trapped"
    tree_nodes.append(candidate)
    tree_parents.append(idx)
    return len(tree_nodes) - 1, status


def _trace(nodes_a, parents_a, idx_a, nodes_b, parents_b, idx_b):
    path_a = []
    i = idx_a
    while i is not None:
        path_a.append(nodes_a[i])
        i = parents_a[i]
    path_a.reverse()
    path_b = []
    i = idx_b
    while i is not None:
        path_b.append(nodes_b[i])
        i = parents_b[i]
    if np.max(np.abs(path_a[-1] - path_b[0])) < 1e-6:
        path_b = path_b[1:]
    return np.asarray(path_a + path_b, dtype=np.float64)


def rrt_connect(
    kin,
    world,
    row,
    arm,
    grips,
    q_start,
    q_goal,
    *,
    cancelled,
    seed=0,
    max_iters=MAX_ITERS,
    step=RRT_STEP,
):
    """Bidirectional RRT-Connect in joint space using the exact `check_path` oracle."""
    lo, hi = kin.limits(arm)
    q_start = np.asarray(q_start, dtype=np.float64)
    q_goal = np.asarray(q_goal, dtype=np.float64)
    if _segment_ok(kin, world, row, arm, grips, q_start, q_goal, step=CHECK_STEP):
        return np.vstack((q_start, q_goal)), True
    rng = np.random.default_rng(seed)
    span = np.maximum(np.abs(q_goal - q_start), 0.35)
    local_lo = np.maximum(lo, np.minimum(q_start, q_goal) - 0.6 * span)
    local_hi = np.minimum(hi, np.maximum(q_start, q_goal) + 0.6 * span)

    nodes_a, parents_a = [q_start], [None]
    nodes_b, parents_b = [q_goal], [None]
    swapped = False
    for it in range(max_iters):
        if it % 4 == 0 and cancelled():
            raise InterruptedError("规划已取消")
        if len(nodes_a) + len(nodes_b) >= MAX_NODES:
            break
        if rng.random() < 0.35:
            sample = rng.uniform(local_lo, local_hi)
        else:
            sample = rng.uniform(lo, hi)
        idx_a, status = _extend(kin, world, row, arm, grips, nodes_a, parents_a, sample, lo, hi, step)
        if status != "trapped":
            target = nodes_a[idx_a]
            idx_b = None
            while True:
                if cancelled():
                    raise InterruptedError("规划已取消")
                if len(nodes_a) + len(nodes_b) >= MAX_NODES:
                    break
                cur_b, c_status = _extend(
                    kin, world, row, arm, grips, nodes_b, parents_b, target, lo, hi, step
                )
                if c_status == "reached":
                    idx_b = cur_b
                    break
                if c_status == "trapped":
                    break
            if idx_b is not None:
                if swapped:
                    return _trace(nodes_b, parents_b, idx_b, nodes_a, parents_a, idx_a), False
                return _trace(nodes_a, parents_a, idx_a, nodes_b, parents_b, idx_b), False
        nodes_a, nodes_b = nodes_b, nodes_a
        parents_a, parents_b = parents_b, parents_a
        swapped = not swapped
    raise ValueError(f"关节空间 RRT-Connect 未在 {max_iters} 次迭代内找到路径")


def shortcut_path(kin, world, row, arm, grips, path, *, cancelled, seed=0, passes=16, min_gap=0.006):
    """Prune redundant RRT waypoints while keeping a soft clearance cushion."""
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    # Greedy forward pull-taut pass.
    keep = [0]
    while keep[-1] < len(pts) - 1:
        if cancelled():
            raise InterruptedError("规划已取消")
        i = keep[-1]
        for j in range(len(pts) - 1, i + 1, -1):
            if _segment_ok(kin, world, row, arm, grips, pts[i], pts[j], step=CHECK_STEP, min_gap=min_gap):
                keep.append(j)
                break
        else:
            keep.append(i + 1)
    pts = pts[keep]
    if len(pts) <= 2:
        return pts
    # Randomized partial-edge shortcutting (interpolated points along edges).
    rng = np.random.default_rng(seed)
    for _ in range(passes):
        if len(pts) <= 2:
            break
        if cancelled():
            raise InterruptedError("规划已取消")
        seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.r_[0.0, np.cumsum(seg_len)]
        total = float(s[-1])
        if total <= 1e-6:
            break
        u0, u1 = sorted(rng.uniform(0.0, total, 2))
        if u1 - u0 < 0.08 * total:
            continue
        i = int(np.searchsorted(s[1:-1], u0, side="right"))
        j = int(np.searchsorted(s[1:-1], u1, side="right"))
        if i == j:
            continue
        pa = np.array([np.interp(u0, s, col) for col in pts.T])
        pb = np.array([np.interp(u1, s, col) for col in pts.T])
        if _segment_ok(kin, world, row, arm, grips, pa, pb, step=CHECK_STEP, min_gap=min_gap):
            mid = []
            if np.linalg.norm(pa - pts[i]) > 1e-4:
                mid.append(pa)
            if np.linalg.norm(pb - pts[j + 1]) > 1e-4:
                mid.append(pb)
            new_pts = np.vstack([pts[: i + 1], *(m[None] for m in mid), pts[j + 1 :]])
            pts = new_pts
    # Final greedy cleanup drops any redundant intermediate waypoints.
    keep = [0]
    while keep[-1] < len(pts) - 1:
        if cancelled():
            raise InterruptedError("规划已取消")
        i = keep[-1]
        for j in range(len(pts) - 1, i + 1, -1):
            if _segment_ok(kin, world, row, arm, grips, pts[i], pts[j], step=CHECK_STEP, min_gap=min_gap):
                keep.append(j)
                break
        else:
            keep.append(i + 1)
    pts = pts[keep]
    # Also remove any single interior vertex whose neighbours connect cleanly.
    i = 1
    while i < len(pts) - 1:
        if cancelled():
            raise InterruptedError("规划已取消")
        if _segment_ok(kin, world, row, arm, grips, pts[i - 1], pts[i + 1], step=CHECK_STEP, min_gap=min_gap):
            pts = np.delete(pts, i, axis=0)
            i = max(1, i - 1)
        else:
            i += 1
    return pts


def _iter_ik_goals(planner, arm, q_start, xyz, rot, *, max_extra=6):
    """Yield deduplicated joint goals lazily: start-seeded branch first."""
    lo, hi = planner.kin.limits(arm)
    mid = 0.5 * (lo + hi)
    seeds = [q_start]
    offsets = (
        mid,
        np.array([q_start[0], mid[1], -0.8, 0.0, 0.0, 0.0]),
        np.array([q_start[0] + 0.5, mid[1], -1.2, 0.0, 0.5, 0.0]),
        np.array([q_start[0] - 0.5, mid[1], -1.2, 0.0, -0.5, 0.0]),
        np.array([0.0, 0.9, -1.5, 0.0, 0.6, 0.0]),
        np.array([q_start[0], 1.6, -2.0, 0.0, -0.6, 0.0]),
    )
    seeds.extend(np.clip(s, lo, hi) for s in offsets[:max_extra])
    found = []
    last_error = None
    for seed in seeds:
        try:
            q = planner.solve(arm, seed, xyz, rot)
        except ValueError as exc:
            last_error = exc
            continue
        if any(np.max(np.abs(q - prev)) < 0.15 for prev in found):
            continue
        found.append(q)
        yield q
    if not found:
        raise ValueError(str(last_error) if last_error else f"{arm} IK failed")


def ik_candidates(planner, arm, q_start, xyz, rot, *, max_extra=6):
    """Return deduplicated joint goals: start-seeded branch first, then fixed alternates."""
    return list(_iter_ik_goals(planner, arm, q_start, xyz, rot, max_extra=max_extra))


def plan_joint(
    planner,
    arm,
    row,
    xyz,
    rot,
    world,
    *,
    cancelled,
    gentle=False,
    grips=None,
    exact=None,
    seed=0,
    max_iters=MAX_ITERS,
):
    """Plan a collision-checked joint-space path with C2 blending and TOPP-RA timing.

    Returns (rows, check, via) where via is "direct" or "joint".
    """
    if cancelled():
        raise InterruptedError("规划已取消")
    grips = grips or {}
    i = 0 if arm == "left" else 7
    q_start = np.asarray(row[i : i + 6], dtype=np.float64)
    start_check = check_path(planner.kin, world, row, {arm: q_start[None]}, grips)
    if not start_check.ok:
        raise ValueError(f"起点位于障碍内：{start_check.reason}")

    if exact is not None:
        goals = (np.asarray(exact, dtype=np.float64),)
    else:
        goals = _iter_ik_goals(planner, arm, q_start, xyz, rot)

    smoothness = planner.options.smoothness
    lo, hi = planner.kin.limits(arm)
    last_reason = "未找到可行关节路径"
    for q_goal in goals:
        if cancelled():
            raise InterruptedError("规划已取消")
        if np.any(q_goal < lo - 1e-4) or np.any(q_goal > hi + 1e-4):
            last_reason = "目标关节超出限位"
            continue
        q_goal = np.clip(q_goal, lo, hi)
        goal_check = check_path(planner.kin, world, row, {arm: q_goal[None]}, grips)
        if not goal_check.ok:
            last_reason = f"终点位于障碍内：{goal_check.reason}"
            continue
        try:
            raw, was_direct = rrt_connect(
                planner.kin,
                world,
                row,
                arm,
                grips,
                q_start,
                q_goal,
                cancelled=cancelled,
                seed=seed,
                max_iters=max_iters,
            )
        except ValueError as exc:
            last_reason = str(exc)
            continue
        waypoints = raw if was_direct else shortcut_path(
            planner.kin, world, row, arm, grips, raw, cancelled=cancelled, seed=seed
        )
        widths = corner_widths(waypoints, smoothness)
        factors = (1.0, 0.5, 0.0) if widths.any() else (0.0,)
        for factor in factors:
            curve = JointPolyline(waypoints, widths * factor)
            try:
                rows = toppra_time_law(curve, smoothness=smoothness, gentle=gentle)
            except ValueError as exc:
                last_reason = str(exc)
                continue
            rows[0] = q_start
            rows[-1] = q_goal
            probe = np.empty((2 * len(rows) - 1, 6), dtype=np.float64)
            probe[::2] = rows
            probe[1::2] = 0.5 * (rows[:-1] + rows[1:])
            check = check_path(planner.kin, world, row, {arm: probe}, grips)
            if check.ok:
                return rows, check, "direct" if was_direct else "joint"
            last_reason = check.reason
    raise ValueError(f"关节空间规划未通过：{last_reason}")
