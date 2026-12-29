"""Rigid grasp and pour geometry. All transforms are parent-from-child in metres."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ...l0.kinematics import DEFAULT_TCP_OFFSET


def pose(position, rotation=None):
    result = np.eye(4)
    result[:3, 3] = position
    if rotation is not None:
        result[:3, :3] = rotation
    return result


FLANGE_TCP = pose(DEFAULT_TCP_OFFSET)


@dataclass(frozen=True)
class Attachment:
    # The physical body origin (not the bounding-box centre) is the pivot.
    origin: np.ndarray
    body_tcp: np.ndarray

    @classmethod
    def measured(cls, held, tcp):
        """Use the centre of the observed body when no physical model is available."""
        _, local, _ = held
        body_tcp = np.linalg.inv(local) @ FLANGE_TCP
        return cls(tcp @ np.linalg.inv(body_tcp), body_tcp)

    @classmethod
    def from_box(cls, origin, local_box, box_height, base_height):
        # The scene records flange <- fitted bounding box, including the lid.
        flange_body = local_box @ pose([0.0, 0.0, base_height - box_height / 2])
        return cls(origin, np.linalg.inv(flange_body) @ FLANGE_TCP)

    def body_at(self, tcp):
        return tcp @ np.linalg.inv(self.body_tcp)

    @property
    def work_tcp(self):
        # These vessels and their central spouts are axially symmetric.
        # A free twist around local Z keeps the wrist near the demonstrated
        # heading without changing the vessel axis or spout position.
        yaw = np.arctan2(self.body_tcp[1, 0], self.body_tcp[0, 0])
        return pose(np.zeros(3), Rotation.from_euler("z", -yaw).as_matrix()) @ self.body_tcp

    def above_origin(self, height):
        return pose([0, 0, height]) @ self.origin @ self.body_tcp


def pour_targets(shaker, cup_center, *, cup_height, spout, parcel_radius, speed, gravity, clearance=.083):
    """Aim the free jet through the mouth using the station's emitter model."""
    # Tilt the actual vessel past horizontal by a lip drop of one parcel
    # diameter. Include the flight between the outlet and the cup rim.
    angle = np.arccos(-2 * parcel_radius / spout)
    tilt = Rotation.from_euler("x", angle).as_matrix()
    axis = tilt[:, 2]
    height = cup_height / 2 + clearance
    dz = height + spout * axis[2] - cup_height / 2
    vz = speed * axis[2]
    flight = (vz + np.sqrt(vz * vz + 2 * gravity * dz)) / gravity
    center = np.array(cup_center, dtype=float, copy=True)
    center[:2] -= (spout + speed * flight) * axis[:2]
    center[2] += height
    return pose(center) @ shaker.work_tcp, pose(center, tilt) @ shaker.work_tcp


def tilt_target(attachment, cup, angle):
    """Absolute vessel tilt towards the observed cup, rotating at the current body centre."""
    if not 0 <= angle < 180:
        raise ValueError("倾角应在 0 到 180 度之间，不含 180 度")
    body = attachment.origin
    direction = np.subtract(cup[:2], body[:2, 3])
    distance = np.linalg.norm(direction)
    if angle and distance < 1e-6:
        raise ValueError("两容器中心重合，无法确定倾倒方向")
    rad = np.radians(angle)
    desired = np.r_[direction * np.sin(rad) / max(distance, 1e-6), np.cos(rad)]
    turn, _ = Rotation.align_vectors(desired, body[:3, 2])
    return pose(body[:3, 3], turn.as_matrix() @ body[:3, :3]) @ attachment.body_tcp


def pour_path(planner, row, attachment, target, *, drained=False, gentle=False):
    """Keep the pivot fixed while turning. Only an empty, upright shaker may translate here."""
    # Rotate about the actual body origin, not about an off-centre TCP.
    q = row[:6]
    pivot = attachment.body_at(planner.fk("left", q))[:3, 3]
    body = attachment.body_at(target)
    xyz, rot = target[:3, 3], target[:3, :3]
    turn_end = pivot + (xyz - body[:3, 3])
    rows = planner.cartesian("left", q, turn_end, rot, "line", arc=pivot, gentle=gentle)
    end = planner.fk("left", rows[-1])
    error = np.linalg.norm(end[:3, 3] - xyz)
    if drained and error > 0.001 and min(body[2, 2], attachment.body_at(end)[2, 2]) > 0.996:
        # Skip sub-millimetre drift. Both segments share one collision check
        # before dispatch, and the original requested pose remains the goal.
        correction = planner.cartesian("left", rows[-1], xyz, rot, "line")
        rows = np.vstack((rows, correction[1:]))
        error = np.linalg.norm(planner.fk("left", rows[-1])[:3, 3] - xyz)
    if error > 0.008:
        if body[2, 2] < 0.95:
            raise ValueError("倾倒前壶心偏差过大，请重新对准")
        if not drained:
            raise ValueError("壶内仍有余量，无法平移修正")
        raise ValueError(f"扶正轨迹终点偏差 {error * 1000:.1f} mm，超过 8 mm")
    return rows
