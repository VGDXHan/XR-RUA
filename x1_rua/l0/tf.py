from collections import deque

import numpy as np


def _quat_to_rot(x: float, y: float, z: float, w: float) -> np.ndarray:
    norm = float(np.sqrt(x * x + y * y + z * z + w * w))
    if norm < 1e-12:
        raise ValueError("TF 四元数长度为零")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _pose7_to_se3(vals: list[float]) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _quat_to_rot(vals[3], vals[4], vals[5], vals[6])
    m[:3, 3] = [float(vals[0]), float(vals[1]), float(vals[2])]
    return m


def _invert_se3(m: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = m[:3, :3].T
    inv[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return inv


def resolve_tf_edges(
    tf_static: dict[str, list[float]],
    tf_dyn: dict[str, list[float]],
    source_frame: str,
    target_frame: str,
) -> tuple[np.ndarray, list[str]]:
    """Resolve `T_{target <- source}` across combined static + dynamic ROS2 TF edges."""
    src = source_frame.lstrip("/")
    tgt = target_frame.lstrip("/")
    if src == tgt:
        return np.eye(4, dtype=np.float64), [src]

    edges: dict[tuple[str, str], np.ndarray] = {}
    for bucket in (tf_static, tf_dyn):
        for key, vals in bucket.items():
            parent, child = key.split("|", 1)
            edges[(parent, child)] = _pose7_to_se3(vals)

    adj: dict[str, list[tuple[str, np.ndarray]]] = {}
    for (parent, child), mat in edges.items():
        # ROS TF parent->child maps a point expressed in child into parent.
        adj.setdefault(child, []).append((parent, mat))
        adj.setdefault(parent, []).append((child, _invert_se3(mat)))

    q: deque[tuple[str, np.ndarray, list[str]]] = deque([(src, np.eye(4, dtype=np.float64), [src])])
    visited = {src}
    while q:
        cur, cur_mat, path = q.popleft()
        for nxt, edge_mat in adj.get(cur, ()):
            if nxt in visited:
                continue
            nxt_mat = edge_mat @ cur_mat
            nxt_path = path + [nxt]
            if nxt == tgt:
                return nxt_mat, nxt_path
            visited.add(nxt)
            q.append((nxt, nxt_mat, nxt_path))
    raise RuntimeError(f"无法在实时 TF 树中解析 {src} -> {tgt}")
