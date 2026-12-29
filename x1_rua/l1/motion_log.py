"""Bounded scene guard diagnostics. No extra sensor reads or device commands."""

import re
from math import isfinite

import numpy as np

from ..config import ARMS
from ..l0.geometry import arm_boxes
from ..l0.kinematics import description


def _number(value):
    return float(value) if isfinite(value) else None


def _state(row):
    return {
        "joints_rad": {a: [_number(v) for v in row[i * 7 : i * 7 + 6]] for i, a in enumerate(ARMS)},
        "openings": {a: _number(row[i * 7 + 6]) for i, a in enumerate(ARMS)},
    }


def ray_occlusion(boxes, origin, point):
    """Trace a measured depth ray through the current STL poses. Diagnostics only."""
    ray = np.subtract(point, origin, dtype=float)
    length = np.linalg.norm(ray)
    if not length:
        return None
    ray /= length
    first = length
    result = None
    for box in boxes:
        if box.surface is None:
            continue
        # Trace in link coordinates. The pad surface includes the sliding mount.
        start = (origin - box.center[0]) @ box.axes[0]
        direction = ray @ box.axes[0]
        closest = start + np.clip(-start @ direction, 0, first) * direction
        bounds = np.max(abs(box.surface), axis=0) if box.link == 7 else box.half
        if np.linalg.norm(closest) > np.linalg.norm(bounds):
            continue
        a, b, c = box.surface.reshape(-1, 3, 3).transpose(1, 0, 2)
        u, v = b - a, c - a
        h = np.cross(direction, v)
        det = (u * h).sum(1)
        inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-12)
        delta = start - a
        x = (delta * h).sum(1) * inv
        q = np.cross(delta, u)
        y = (q @ direction) * inv
        t = (q * v).sum(1) * inv
        hits = (x >= 0) & (y >= 0) & (x + y <= 1) & (t > 0) & (t < first)
        if hits.any():
            first = t[hits].min()
            result = {"link": box.name, "behind_mm": float((length - first) * 1000)}
    return result


def record_witnesses(scene, frame, name, version, routes):
    """Do not infer obstacle ownership or change a motion decision from occlusion alone."""
    points = {r.collision.point for r in routes if r.collision and r.collision.point
              and r.collision.pair and r.collision.pair[1] == "环境点云"}
    if not points:
        if frame.world.stroke is None:
            scene.robot.emit(
                "plan_geometry", turn=scene.robot.records.turn, scene=frame.seq, plan=name,
                plan_version=version, **_state(frame.row),
                table=dimensions(frame.world.table) if frame.world.table else None,
                targets={o.name: {"kind": "cylinder" if o.cylinder else "box", "bounds": dimensions(o)}
                         for o in frame.world.objects},
                fixtures=[dimensions(b) for b in frame.world.fixtures],
            )
        return
    if frame.depth_origin is None:
        return
    boxes = []
    for i, arm in enumerate(ARMS):
        row = frame.row[i*7:i*7 + 7]
        boxes.extend(arm_boxes(scene.robot.plan.kin, arm, row[:6], row[6]))
    samples = []
    for point in sorted(points):
        owner = next((k for k, v in frame.world.edge_returns.items() if np.any((v == point).all(1))), None)
        samples.append({"point_m": point, "edge_owner": owner,
                        "occlusion": ray_occlusion(boxes, frame.depth_origin, point)})
    scene.robot.emit("cloud_witnesses", turn=scene.robot.records.turn, scene=frame.seq, plan=name,
                     plan_version=version, depth_origin=frame.depth_origin.tolist(),
                     samples=samples, **_state(frame.row))


def dimensions(box):
    """Axis-aligned scene primitives in lift_link, centre and full extents (m)."""
    return [*box.center[0].tolist(), *(box.half * 2).tolist()]


def planning_failure(reason, check):
    """Keep a failed search distinct from a witnessed contact or an IK limit."""
    if "RRTConnect failed: no valid solution" in reason:
        return "no_path", "RRTConnect 未找到可行路径，可调整目标或姿态"
    if any(hint in reason for hint in ("关节到头", "无逆解", "未查碰撞", "Joint limit:")):
        return "ik", reason
    pair = check.pair if check else None
    if not pair and (hit := re.search(r"Collision: (\S+) / (\S+)", reason)):
        pair = hit.groups()
    if pair:
        links = {link.get("name") for link in description().findall("link")}
        if all(name in links for name in pair):
            return "self_collision", f"自碰撞，{' / '.join(pair)}，调整目标或姿态"
        return "collision", reason
    return "planning", reason


def blocked_evidence(frame, check):
    """Preserve only measured state and actual MoveIt witnesses. Units follow lift_link."""
    from .occupancy import VOXEL

    point = check.point if check else None
    nearby = []
    if point is not None:
        # One neighbouring voxel in each direction, plus half the width of the contact cell.
        nearby = [box.center[0].tolist() for box in frame.world.fixtures
                  if np.max(np.abs(box.center[0] - point)) <= 1.5 * VOXEL]
    return {
        **_state(frame.row),
        "stamp": float(frame.stamp),
        "frame_id": "lift_link",
        "held": {arm: {"id": key, "flange_from_object": local.tolist(), "size_m": list(size)}
                 for arm, (key, local, size) in frame.world.held.items()},
        "collision": None if not check or not check.pair else {
            "pair": check.pair, "point_m": point, "sample": check.sample,
            "penetration_mm": _number(max(0.0, -check.clearance) * 1000) if point is not None else None,
        },
        "nearby_voxels_m": nearby,
        "voxel_size_m": VOXEL,
    }
