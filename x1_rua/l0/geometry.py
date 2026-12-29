"""URDF surfaces for perception and display. MoveIt checks motion in lift_link."""

from dataclasses import dataclass, field
from functools import cache, cached_property
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from .. import native
from ..config import DESCRIPTION
from . import aperture
from .kinematics import DEFAULT_TCP_OFFSET, description, joint_offset

STROKE = aperture.SIM_STROKE  # MuJoCo sliding joints only
MARGIN = 0.0  # A path collides below this gap. Same value as in x1_core.
PLAN_MARGIN = native.core.PLAN_MARGIN  # Room kept when placing pads on a body or fingertips above its support.
PLAN_GAP = 0.006  # Planned paths stay out of this gap, so small depth errors do not stop the motion.
PAD_EDGE = native.core.PAD_EDGE  # The line where a round body touches the pads stays this far behind GRIP_END_X.
INFLATION = 0.060  # Within this gap a path costs more. It is never rejected for it.
INFLATION_WEIGHT = 2.0  # Extra cost per travel at zero gap.
FINGER_ROOT_X = joint_offset("right_arm_gripper_left_joint")[0]
PLATE_HALF = (.040, .004, .024)  # plate drawn on the simulated fingers, never used for collision
GRIP_END_X = native.core.GRIP_END_X  # measured front end of the soft gripping section, in the flange frame
CLEARANCE_CAP = INFLATION  # Cap reported free space for scoring. Same value as in x1_core.
SIGNS = np.array(list(product((-1, 1), repeat=3)))
EDGES = [(i, j) for i in range(8) for j in range(i) if (i ^ j) in (1, 2, 4)]


@dataclass(frozen=True)
class Box:
    name: str
    center: np.ndarray  # N x 3
    axes: np.ndarray  # N x 3 x 3, local axes in columns
    half: np.ndarray  # 3
    link: int = -1
    surface: np.ndarray | None = None
    support: np.ndarray | None = None  # distinct vertices, for projection only

    cylinder: bool = False  # local Z axis, only for modeled round vessels
    planes: np.ndarray | None = None  # local outward support planes

    def triangles(self, i=0):
        return (self.surface @ self.axes[i].T + self.center[i]).reshape(-1, 3, 3)

    def corners(self, i=0):
        return (SIGNS * self.half) @ self.axes[i].T + self.center[i]

    def contains(self, pts, padding=0.0):
        return (abs((pts - self.center[0]) @ self.axes[0]) <= self.half + padding).all(axis=1)


def fixed_box(name, center, size):
    return Box(name, np.asarray(center, float)[None], np.eye(3)[None], np.asarray(size, float) * 0.5)


@cache
def mesh_paths():
    paths = {}
    for node in description().findall("link/collision/geometry/mesh"):
        path = DESCRIPTION / node.get("filename").removeprefix("package://x1_description/")
        paths[path.stem] = path
    return paths


@cache
def mesh(name):
    path = mesh_paths()[name]
    data = np.fromfile(path, dtype=[("normal", "<3f"), ("vertices", "<9f"), ("attr", "<u2")], offset=84)
    return data["vertices"].reshape(-1, 3).astype(float)


def _finger_parts(side):
    """Mount and pad of one jaw as (mid, half, surface, support, planes)."""
    robot = native.robot()
    return {"mount": robot.finger(side, False), "pad": robot.finger(side, True)}


@cache
def finger_half():
    """Envelope of both pads about the TCP for grasp proposal scoring."""
    extents = []
    for side in ("left", "right"):
        mid, half, *_ = _finger_parts(side)["pad"]
        offset = mid + joint_offset(f"right_arm_gripper_{side}_joint") - DEFAULT_TCP_OFFSET
        offset[1] = 0.
        extents.append(half + np.abs(offset))
    return tuple(np.maximum(*extents))


@cache
def auxiliary_meshes(arm):
    meshes = description().findall(f"link[@name='{arm}_arm_gripper_claw_link']/collision/geometry/mesh")
    return tuple(m.get("filename").split("/")[-1].removesuffix(".STL") for m in meshes)


def contact_links(arm):
    """The parts of a hand that may touch what it takes: both fingers, and the claw that steadies it."""
    links = [f"{arm}_arm_gripper_{jaw}_link" for jaw in ("left", "right")]
    return links + [f"{arm}_arm_gripper_claw_link"] if auxiliary_meshes(arm) else links


def aux_rest(arm, radius, approach):
    """How far ahead of the TCP an upright round body between the pads stands when it leans on the claw."""
    return native.robot().claw_rest(arm, DEFAULT_TCP_OFFSET, float(radius), np.asarray(approach, float)) if arm else 0.


def aux_backoff(arm, radius, approach):
    """Distance to hold the TCP back so a side-grasped round body leans on the claw."""
    back = aux_rest(arm, radius, approach)
    if back > GRIP_END_X - PAD_EDGE - DEFAULT_TCP_OFFSET[0]:
        raise ValueError(f"{arm} 辅助爪限位后物体超出指垫夹持段")
    return back


@cache
def finger_depths():
    """TCP-to-mount clearance and forward offset of the opposing inner pad faces."""
    root = FINGER_ROOT_X - DEFAULT_TCP_OFFSET[0]
    reach, contacts = [], []
    for side, sign in (("left", 1), ("right", -1)):
        mid, half, *_ = _finger_parts(side)["mount"]
        reach.append(-(root + mid[0] + half[0]))
        vertices = mesh("gripper_" + side + "_link")
        pad = vertices[vertices[:, 0] >= .008]
        contacts.append(root + pad[np.argmin(sign * pad[:, 1]), 0])
    return float(min(reach)), float(min(*contacts, GRIP_END_X - DEFAULT_TCP_OFFSET[0]))


def arm_boxes(kin, arm, joints, opening, held=None, *, stroke=None, gap_m=None):
    """Batched link boxes, including the two sliding fingers."""
    if gap_m is None and stroke is not None:
        gap_m = stroke * np.clip(opening, 0, 1)
    elif gap_m is None and np.ndim(opening):
        gap_m = [aperture.width(v) for v in opening]
    gap = [] if gap_m is None else np.atleast_1d(gap_m).tolist()
    ratio = 0.0 if gap else float(opening)
    binding = tuple(held) if held is not None else None
    boxes = native.robot().arm_boxes(arm, np.atleast_2d(joints), ratio, binding, stroke, gap)
    return [Box(*fields) for fields in boxes]


@cache
def body_boxes():
    return [Box(*fields) for fields in native.robot().body_boxes()]


@dataclass(frozen=True)
class World:
    table: Box | None
    objects: tuple
    obstacles: cKDTree
    held: dict
    refine_mesh: bool = False
    stroke: float | None = None  # linear simulated opening, metres. None uses the measured calibration.
    # Raw points just outside a fitted object, owned by one current segmentation.
    # Keep them available to every part except the designated contact pads.
    edge_returns: dict[str, np.ndarray] = field(default_factory=dict)
    fixtures: tuple = ()
    held_shapes: dict = field(default_factory=dict)
    body_joints: dict = field(default_factory=dict)
    models: dict = field(default_factory=dict)  # canonical object ID -> ObjectModel at this exposure

    @cached_property
    def fixture_bounds(self):
        centers = np.asarray([b.center[0] for b in self.fixtures]).reshape(-1, 3)
        radii = np.asarray([abs(b.axes[0]) @ b.half for b in self.fixtures]).reshape(-1, 3)
        return centers - radii, centers + radii

    @cached_property
    def _contact_clouds(self):
        attached = {key for key, _, _ in self.held.values()}
        edges = {key: pts for key, pts in self.edge_returns.items() if key not in attached}
        clouds = {}
        for exempt in (None, *edges):
            extra = [pts for key, pts in edges.items() if key != exempt]
            clouds[exempt] = cKDTree(np.vstack([self.obstacles.data, *extra])) if extra else self.obstacles
        return clouds

    def collision_cloud(self, contact=None):
        if not self.edge_returns:
            return self.obstacles
        return self._contact_clouds.get(contact, self._contact_clouds[None])


@dataclass(frozen=True)
class Check:
    clearance: float
    reason: str = ""
    arm: str | None = None
    sample: int | None = None
    pair: tuple[str, str] | None = None
    point: tuple[float, float, float] | None = None
    between: float = CLEARANCE_CAP

    @property
    def location(self):
        if self.point is None:
            return ""
        kind = "MoveIt 接触点"
        return f"{kind} XYZ " + " ".join(f"{v * 1000:.0f}" for v in self.point) + " mm"

    @property
    def ok(self):
        return not self.reason


def box_gap(a, b):
    """Largest separating projection per sample. Negative values indicate overlap."""
    return native.core.box_gap(a, b)


def mesh_separation(a, b, gaps):
    """Refine overlapping box pairs in place by projecting the complete link meshes."""
    gaps[:] = native.core.mesh_separation(a, b, gaps)


def cloud_gaps(box, points, refine=False):
    """Largest coordinate gap of each sample to the measured points."""
    return native.core.cloud_gaps(box, points, refine)


def check_path(kin, world, row, paths, grips=None, *, target=None):
    """Compatibility entry for existing tools. Only the session's MoveIt node checks motion."""
    from .motion import planner

    return planner().check_path(world, row, paths, grips, target=target)


def proximity_cost(kin, world, row, paths, *, target=None, chunks=16):
    """Joint travel plus the soft inflation cost of the parts that pass near something."""
    travel = sum(np.linalg.norm(np.diff(q, axis=0), axis=1) for q in paths.values())
    extra = 0.0
    for ids in np.array_split(np.arange(len(travel)), min(chunks, len(travel))):
        part = {arm: q[ids[0] : ids[-1] + 2] for arm, q in paths.items()}
        gap = check_path(kin, world, row, part, target=target).clearance
        extra += travel[ids].sum() * INFLATION_WEIGHT * np.clip(1 - gap / INFLATION, 0, 1) ** 2
    return float(travel.sum()), float(extra)


def finger_surfaces(kin, arm, q, gap):
    """Whole finger meshes for RGB-D self masking, one body per finger."""
    flange = kin.fk_and_jacobian(arm, q, tcp_offset=None)[0]
    r = flange[:3, :3]
    for jaw, sign in (("left", 1), ("right", -1)):
        pad_mid, pad_half, *_ = _finger_parts(jaw)["pad"]
        offset = joint_offset(f"{arm}_arm_gripper_{jaw}_joint")
        offset[1] += sign * (gap / 2 + pad_half[1]) - pad_mid[1]
        mid, half, surface, support, planes = native.robot().link(f"gripper_{jaw}_link")
        center = flange[:3, 3] + r @ (offset + mid)
        yield Box(f"{arm}.{jaw}.surface", center[None], r[None], half, 7, surface, support, planes=planes)
