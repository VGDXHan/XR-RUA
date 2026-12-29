"""Kinematics and sampling in x1_core. Choice of grasp, planning and collision decisions in the MoveIt node."""

from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .. import native
from .device import Paused
from .kinematics import DEFAULT_TCP_OFFSET
from .planner import RouteBlocked

# Each station process has one ROS context and namespace, shared by both arm workers.
_client = None


@contextmanager
def use_planner(client):
    global _client
    previous, _client = _client, client
    try:
        yield
    finally:
        _client = previous


def planner():
    if _client is None:
        raise RuntimeError("未连接 MoveIt 规划节点，需先启动 ROS 2 规划会话")
    return _client


class ArmConflict(RouteBlocked):
    """Two arm motions overlap at a common execution tick."""


class GraspCollision(RouteBlocked):
    """No grasp survived the endpoint, insertion and closing checks, including collisions."""


@dataclass(frozen=True)
class Target:
    """A visible upright object one empty hand may take. The planner chooses how."""

    name: str
    shape: str
    center: tuple
    size: tuple
    wall: float = 0.0  # height of the straight wall from the bottom, zero when unknown
    opening: float = 0.0  # widest body the open hand can be passed over, metres
    yaw: float | None = None  # degrees, free when not given
    pitch: float | None = None
    grasp_bands: tuple = ()  # (local z_min, local z_max, width) in metres


@dataclass(frozen=True)
class Goal:
    """One object to take, or any of these joint positions."""

    grasp: Target | None = None
    joints: tuple = ()
    level: bool = False  # keep the carried object upright
    tries: int = 3  # paths compared before one grasp is chosen

    @property
    def target(self):
        return self.grasp.name if self.grasp else None


@dataclass(frozen=True)
class Motion:
    rows: dict  # joints per tick for each arm, all of the same length
    entry: int | None = None  # tick from which the fingers may touch their targets
    clearance: float = 0.0  # smallest modelled gap, capped at 60 mm, negative in contact
    nearest: str = ""  # the pair it belongs to
    between: float = 0.0  # the same between both arms and what they hold
    contact: tuple = (0.0, "", False)  # MoveIt contact, pair and whether it was at the goal
    direct: bool = True  # no search around obstacles was needed
    grasps: dict = field(default_factory=dict)  # per arm the ranked grasps, the chosen one first
    avoids_other: bool = False  # keeps clear of everything the other arm still has to pass


def _call(name, *args):
    try:
        return getattr(native.robot(), name)(*args)
    except (ValueError, RuntimeError) as exc:
        if "取消" in str(exc):
            raise Paused() from exc
        raise RouteBlocked(str(exc), None) from exc


def plan(row, world, goals, *, cancelled, gentle=False, others=None):
    return planner().plan(row, world, goals, cancelled=cancelled, gentle=gentle, others=others)


def inverse(arm, seed, xyz, rot):
    """Joint solutions for a TCP pose, the closest one first."""
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot, xyz
    return native.robot().inverse(arm, seed, pose, DEFAULT_TCP_OFFSET)


def track(arm, seed, poses):
    """Joints that take the TCP through (position, rotation) pairs a few millimetres apart."""
    goals = []
    for xyz, rot in poses:
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rot, xyz
        goals.append(pose)
    return _call("track", arm, seed, goals, DEFAULT_TCP_OFFSET)


def trace(row, world, knots, *, gentle=False, measure_between=False, targets=None):
    """Keep the specified path. MoveIt reviews the final samples before returning them.

    `targets` name what each open hand still stands around and may touch on its way out.
    """
    paths = _call("trace", knots, gentle)
    return planner().review(row, world, paths, targets=targets, measure_between=measure_between, direct=True)


def blocked(row, world, arm, target, rows):
    return planner().check_path(world, row, {arm: rows}, target=target, measure_clearance=False).reason
