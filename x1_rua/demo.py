"""Deterministic desktop-only scene for reviewing X1 geometry without an SDK session."""

from dataclasses import replace
from time import monotonic

import numpy as np
from scipy.spatial import cKDTree

from .l0.device import Recording
from .l0.geometry import World, fixed_box
from .l0.grasp import approach_path, candidates
from .l0.planner import Planner
from .l1.tracking import SceneFrame


def example():
    planner = Planner()
    row = Recording().state()
    row[[6, 13]] = 1.0
    rng = np.random.default_rng(42)
    plane = rng.uniform([0.38, -0.50, 0.09], [1.08, 0.50, 0.09], (17000, 3))
    rgb = [rng.integers([59, 83, 95], [82, 112, 126], plane.shape, dtype=np.uint8)]
    points = [plane]
    table = fixed_box("table", [0.73, 0, 0.05], [0.7, 1.0, 0.08])
    objects = []
    items = {}
    for key, label, x, y, h, d in [
        ("O1", "雪克壶", 0.68, 0.23, 0.23, 0.066),
        ("O2", "透明杯", 0.65, -0.19, 0.137, 0.072),
    ]:
        angle = rng.uniform(0, 2 * np.pi, 3500)
        z = rng.uniform(0.09, 0.09 + h, len(angle))
        cloud = np.column_stack((x + 0.5 * d * np.cos(angle), y + 0.5 * d * np.sin(angle), z))
        color = np.tile([180, 205, 218] if key == "O1" else [91, 160, 211], (len(angle), 1))
        if key == "O1":
            color[abs(z - 0.205) < 0.03] = [47, 66, 79]
        rgb.append(color)
        points.append(cloud)
        items[key] = {
            "center": (x, y, 0.09 + h / 2),
            "size": (d, d, h),
            "score": 1.0,
            "visible": True,
            "label": label,
            "shape": "cylinder",
            "cloud": cloud,
        }
        objects.append(replace(fixed_box(key, items[key]["center"], items[key]["size"]), cylinder=True))
    world = World(table, tuple(objects), cKDTree(np.empty((0, 3))), {})
    f = SceneFrame(1, monotonic(), 0, row, np.vstack(points), np.vstack(rgb).astype(np.uint8), items, world)
    routes = tuple(
        approach_path(planner, f, "left", "O1", g, lambda: False) for g in candidates(items["O1"], arm="left")
    )
    return f, routes, "left", ""


def launch():
    from PyQt5.QtWidgets import QApplication

    from .scene_view import SceneView

    app = QApplication([])
    win = SceneView(demo=True)
    from .config import ROOT
    from .ros2.runtime import session

    with session(ROOT / "logs"):
        win.receive(example())
    win.show()
    app.exec()
