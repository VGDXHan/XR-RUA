"""Unified lift_link-frame dual-arm analytical kinematics and Jacobians.

Uses the generated `x1.urdf` so left arm, right arm, gripper TCPs, and the head RGB-D optical
frame all live in one exact shared metric coordinate frame (`lift_link`).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import native
from ..config import ROBOT_URDF

DEFAULT_URDF = ROBOT_URDF


@cache
def description():
    return ET.parse(DEFAULT_URDF).getroot()


def joint_offset(name):
    origin = description().find(f"joint[@name='{name}']/origin")
    return np.fromstring(origin.get("xyz"), sep=" ")


DEFAULT_TCP_OFFSET = joint_offset("right_tcp_fixed")


def _origin_matrix(origin_elem) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    if origin_elem is None:
        return mat
    xyz = np.fromstring(origin_elem.get("xyz", "0 0 0"), sep=" ", dtype=np.float64)
    rpy = np.fromstring(origin_elem.get("rpy", "0 0 0"), sep=" ", dtype=np.float64)
    mat[:3, 3] = xyz
    mat[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    return mat


def _rotvec_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Fast Rodrigues formula for a unit rotation axis and scalar angle (rad)."""
    c = np.cos(angle)
    s = np.sin(angle)
    omc = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [c + x * x * omc, x * y * omc - z * s, x * z * omc + y * s],
            [y * x * omc + z * s, c + y * y * omc, y * z * omc - x * s],
            [z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class ArmChain:
    side: str
    base_in_lift: np.ndarray  # 4x4 transform lift_link -> {side}_arm_base_link
    origins: tuple[np.ndarray, ...]  # 6 x (4x4) joint origin transforms
    axes: tuple[np.ndarray, ...]  # 6 x (3,) unit joint axes
    limits: np.ndarray  # (6, 2) [lower, upper] intersected with ros2_control limits

    @cached_property
    def native_params(self):
        data = np.concatenate([np.asarray(v).ravel() for v in (self.base_in_lift, self.origins, self.axes)])
        return np.ascontiguousarray(data, dtype=np.float64).reshape(130)

    def fk_and_jacobian(self, q, *, tcp_offset=None, in_lift=False):
        """Flange pose in the arm base by default. Optionally include mount and fingertip offsets."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,):
            raise ValueError(f"Expected 6 joint angles for {self.side}, got {q.shape}")

        tip = np.zeros(3) if tcp_offset is None else tcp_offset
        return native.robot().fk(self.side, q, tip, bool(in_lift))


class X1BimanualKinematics:
    """Exact unified `lift_link`-frame dual-arm & head-camera kinematics for Quanta X1."""

    def __init__(self, urdf_path: Path | str = DEFAULT_URDF):
        self.urdf_path = Path(urdf_path)
        root = description() if self.urdf_path == DEFAULT_URDF else ET.parse(self.urdf_path).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}

        self.chains: dict[str, ArmChain] = {}
        for side in ("left", "right"):
            base_in_lift = _origin_matrix(
                joints[f"{side}_arm_frame_joint"].find("origin")
            ) @ _origin_matrix(joints[f"{side}_arm_connector"].find("origin"))
            origins = []
            axes = []
            limits = []
            for i in range(1, 7):
                j = joints[f"{side}_arm_joint{i}"]
                origins.append(_origin_matrix(j.find("origin")))
                ax = np.fromstring(j.find("axis").get("xyz"), sep=" ", dtype=np.float64)
                if ax.shape != (3,) or not np.isclose(np.linalg.norm(ax), 1, atol=1e-5):
                    raise ValueError(f"{side} J{i} 关节轴无效")
                ax = ax / np.linalg.norm(ax)
                axes.append(ax)
                lim = j.find("limit")
                limits.append([float(lim.get("lower")), float(lim.get("upper"))])
            lim_arr = np.asarray(limits, dtype=np.float64)
            # The shared description already intersects both sets of limits.
            if not np.isfinite(lim_arr).all() or np.any(lim_arr[:, 0] >= lim_arr[:, 1]):
                raise ValueError(f"{side} 臂关节限位缺失或无效")
            self.chains[side] = ArmChain(
                side=side,
                base_in_lift=base_in_lift,
                origins=tuple(origins),
                axes=tuple(axes),
                limits=lim_arr,
            )

        # Transform the exposure with the same URDF and measured positions as ROS.
        self.parents = {}
        for name, joint in joints.items():
            axis = joint.find("axis")
            self.parents[joint.find("child").get("link")] = (
                joint.find("parent").get("link"), name, joint.get("type"),
                _origin_matrix(joint.find("origin")),
                None if axis is None else np.fromstring(axis.get("xyz"), sep=" "),
            )

    def transform(self, parent: str, child: str, positions: dict[str, float]) -> np.ndarray:
        """Return parent <- child along a URDF chain, without reading the vendor TF tree."""
        result = np.eye(4)
        while child != parent:
            ancestor, name, kind, origin, axis = self.parents[child]
            if kind != "fixed":
                motion = np.eye(4)
                if kind == "prismatic":
                    motion[:3, 3] = axis * positions[name]
                else:
                    motion[:3, :3] = _rotvec_matrix(axis, positions[name])
                result = motion @ result
            result = origin @ result
            child = ancestor
        return result

    def limits(self, side: str, inset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        lim = self.chains[side].limits
        return lim[:, 0] + float(inset), lim[:, 1] - float(inset)

    def head_camera_pose_in_lift(
        self,
        *,
        head_yaw: float = 0.0,
        head_pitch: float = 0.0,
        optical: str = "color",
    ) -> np.ndarray:
        """Return 4x4 transform T_{lift <- cam_optical}."""
        return self.transform(
            "lift_link", f"camera_head_front_{optical}_optical_frame",
            {"head_yaw_joint": head_yaw, "head_pitch_joint": head_pitch},
        )

    def fk_and_jacobian(
        self,
        side: str,
        q: np.ndarray,
        *,
        tcp_offset: np.ndarray | None = DEFAULT_TCP_OFFSET,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact 4x4 TCP pose T_{lift <- tcp} and 6x6 world-frame geometric Jacobian [J_v; J_w]."""
        return self.chains[side].fk_and_jacobian(q, tcp_offset=tcp_offset, in_lift=True)
