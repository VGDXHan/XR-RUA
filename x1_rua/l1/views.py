"""Small orthographic RGB-D projections from one timestamp in lift_link."""

from itertools import product

import cv2
import numpy as np

from ..config import ARMS
from ..l0.geometry import arm_boxes
from ..view_selection import PROJECTIONS

CENTER = np.array([0.54, 0.0, 0.31])
PIXEL_CENTER = np.array([300, 210])
AXES = {
    "XY": [[0, -1, 0], [-1, 0, 0]],
    "YZ": [[0, -1, 0], [0, 0, -1]],
    "ISO": [[0.707, -0.707, 0], [-0.408, -0.408, -0.816]],
}
EDGES = [(a, a ^ bit) for a in range(8) for bit in (1, 2, 4) if not a & bit]
CORNERS = np.array(list(product((-0.5, 0.5), repeat=3)))
_ANGLES = np.linspace(0, 2 * np.pi, 32, endpoint=False)
_RING = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES), np.ones_like(_ANGLES)))
_CYLINDER = np.vstack((_RING * [1, 1, -1], _RING))
_RIM_EDGES = [(base + i, base + (i + 1) % 32) for base in (0, 32) for i in range(32)]
_CYLINDER_EDGES = _RIM_EDGES + [(i, i + 32) for i in range(0, 32, 8)]


def wireframe(box, i=0):
    if box.cylinder:
        return (_CYLINDER * box.half) @ box.axes[i].T + box.center[i], _CYLINDER_EDGES
    return box.corners(i), EDGES


def render(frame, kin, view, *, heading=True, path=None, point=None):
    height, width = 400, 600
    basis = np.array(AXES[view])
    scale = 385 if view == "ISO" else 470

    def project(points):
        return np.rint((points - CENTER) @ basis.T * scale + PIXEL_CENTER).astype(np.int32)

    def line(a, b, color, thickness=1):
        cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)

    def text(label, xy, color):
        cv2.putText(canvas, label, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.47, color, 1, cv2.LINE_AA)

    canvas = np.full((height, width, 3), (247, 250, 252), np.uint8)
    step = round(scale / 10)
    for i in range(-8, 9):
        x, y = PIXEL_CENTER + i * step
        line((x, 0), (x, height), (226, 232, 236))
        line((0, y), (width, y), (226, 232, 236))
    def solid(box, fill, edge):
        vertices, edges = wireframe(box)
        pts = project(vertices)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(canvas, hull, fill, cv2.LINE_AA)
        for a, b in edges:
            line(pts[a], pts[b], edge)
        cv2.polylines(canvas, [hull], True, edge, 1, cv2.LINE_AA)
        return pts

    live = frame.world.stroke is None
    if live:
        table = frame.world.table
        if table is not None:
            pts = project(table.corners())
            for a, b in EDGES:
                line(pts[a], pts[b], (162, 175, 179))
        for box in frame.world.fixtures:
            solid(box, (216, 225, 230), (132, 150, 160))
    else:
        pixels = project(frame.xyz)
        visible = ((pixels >= 0) & (pixels < [width, height])).all(1)
        x, y = pixels[visible].T
        canvas[y, x] = frame.colors[visible]
    shapes = {b.name: b for b in frame.world.objects}
    for i, arm in enumerate(ARMS):
        row = frame.row[i * 7 : i * 7 + 7]
        boxes = arm_boxes(kin, arm, row[:6], row[6], frame.world.held.get(arm), stroke=frame.world.stroke)
        if live and boxes[-1].link == 8:
            shapes[boxes[-1].name] = boxes[-1]
        xyz = [box.center[0] for box in boxes[:7]]
        xyz.append(kin.fk_and_jacobian(arm, row[:6])[0][:3, 3])
        xy = project(np.array(xyz))
        color = (17, 117, 155) if i == 0 else (169, 82, 55)
        cv2.polylines(canvas, [xy], False, color, 3, cv2.LINE_AA)
        for pt in xy:
            cv2.circle(canvas, pt, 4, color, -1, cv2.LINE_AA)
        text("LR"[i], xy[-1] + [6, 12], color)
    for i, (key, item) in enumerate(frame.items.items(), 1):
        if live and key in shapes:
            pts = solid(shapes[key], (180, 228, 217), (0, 121, 103))
            text(f"#{i}", pts.min(0) - [0, 5], (0, 95, 69))
            continue
        if not (item.get("visible") or item.get("remembered")):
            continue
        pts = project(CORNERS * item["size"] + item["center"])
        remembered = item.get("remembered")
        for a, b in EDGES:
            line(pts[a], pts[b], (200, 115, 10) if remembered else (0, 125, 87), 2)
        text(f"#{i} MEM" if remembered else f"#{i}", pts.min(0) - [0, 5], (0, 95, 69))
    if path is not None and len(path):
        route = project(path)
        for color, weight in (((66, 50, 35), 5), ((255, 173, 48), 3)):
            cv2.polylines(canvas, [route], False, color, weight, cv2.LINE_AA)
        cv2.circle(canvas, route[-1], 5, (141, 73, 0), 2, cv2.LINE_AA)
    if heading:
        cv2.rectangle(canvas, (0, 0), (width, 29), (235, 242, 245), -1)
        text(f"{view}   lift_link    0.1 m/grid    L/R TCP    t={frame.stamp:.3f}s", (12, 20), (22, 55, 74))
    for name, vec, color in zip("XYZ", basis.T, ((185, 65, 38), (33, 122, 70), (33, 99, 181))):
        if np.linalg.norm(vec) > 0.1:
            line((50, 350), np.rint([50, 350] + vec * 27).astype(int), color, 2)
            text(name, np.rint([45, 355] + vec * 38).astype(int), color)
    if point is not None:
        xy = project(np.asarray(point))
        for color, weight in (((255, 255, 255), 6), ((221, 31, 61), 3)):
            cv2.circle(canvas, xy, 12, color, weight, cv2.LINE_AA)
            cv2.drawMarker(canvas, xy, color, cv2.MARKER_CROSS, 36, weight, cv2.LINE_AA)
    return canvas


def projections(frame, kin, names=PROJECTIONS):
    lines = [f"[RGB-D] lift_link · t={frame.stamp:.3f}s · 可见表面估计，中心/尺寸单位 m"]
    if names:
        lines.append(f"[3D] {PIXEL_CENTER.tolist()} px 对应 {CENTER.tolist()} m · 每格 0.1 m")
    for i, item in enumerate(frame.items.values(), 1):
        fields = "未观测到"
        if item.get("attached"):
            fields = f"随 {item['attached']} 推算 center={np.round(item['center'], 3).tolist()}"
        elif item.get("remembered"):
            fields = f"遮挡记忆，仅避障 center={np.round(item['center'], 3).tolist()}"
        elif item.get("visible"):
            fields = " ".join(f"{key}={np.round(item[key], 3).tolist()}" for key in ("center", "size"))
            if item.get("sources"):
                fields += " 来源=" + "+".join(item["sources"])
        lines.append(f"#{i} {item['label']} {fields}")
    return "\n".join(lines), {name: render(frame, kin, name) for name in names}
