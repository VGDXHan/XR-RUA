"""MuJoCo model in lift_link coordinates. All asset reads are local and read-only."""

import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..config import ARMS, ASSETS
from ..l0.geometry import (
    PLATE_HALF,
    _finger_parts,
    auxiliary_meshes,
    mesh,
)
from ..l0.kinematics import DEFAULT_TCP_OFFSET, DEFAULT_URDF, X1BimanualKinematics, joint_offset

TABLE_Z = 0.125
STROKE = 0.04875
SHAKER_R = 0.034
CUP_R = 0.033
CUP_H = 0.11
SPOUT_Z = 0.121
EMITTER_OFFSET = 0.006
EMITTER_SPEED = 0.245
DROP_R = 0.0045
DROPS = 24
DT = 0.002
SDK = ASSETS
# Masks keep the exterior grasp surface separate from the open interior of the cup.
LEFT, RIGHT, OBJECT, DESK, WATER, INNER = 1, 2, 4, 8, 16, 32
WHITE = (0.83, 0.87, 0.9, 1)
BLACK = (0.045, 0.063, 0.082, 1)
STEEL = (0.62, 0.70, 0.76, 1)
TEAL = (0.03, 0.62, 0.56, 1)
BRASS = (0.97, 0.54, 0.17, 1)
HIDDEN = (0, 0, 0, 0)


def node(parent, tag, **attrs):
    def fmt(v):
        return " ".join(map(str, v)) if isinstance(v, (list, tuple, np.ndarray)) else str(v)

    return ET.SubElement(parent, tag, {k: fmt(v) for k, v in attrs.items()})


def geom(body, kind, xyz, size, color, mask=0, hits=0, **kw):
    return node(body, "geom", type=kind, pos=xyz, size=size, rgba=color, contype=mask, conaffinity=hits, **kw)


def camera(body, name, pos, target, fovy):
    back = np.subtract(pos, target)
    back /= np.linalg.norm(back)
    x = np.cross((0, 0, 1), back)
    x /= np.linalg.norm(x)
    node(body, "camera", name=name, pos=pos, xyaxes=np.r_[x, np.cross(back, x)], fovy=fovy)


def _bar(world):
    geom(world, "plane", (0, 0, -0.65), (0, 0, 0.1), (.30,.30,.29,1), DESK, 31, name="floor")
    geom(
        world,
        "box",
        (0.716, 0, TABLE_Z - 0.029),
        (0.351, 0.74, 0.026),
        (0.33, 0.19, 0.11, 1),
        DESK,
        31,
        name="table",
    )
    geom(
        world,
        "box",
        (0.716, 0, TABLE_Z - 0.0015),
        (0.35, 0.60, 0.0015),
        (.365,.355,.35,1),
        DESK,
        31,
        name="mat",
    )
    for sign in (-1, 1):
        for x in (0.42, 1.012):
            geom(world, "box", (x, sign * 0.67, -0.285), (0.034, 0.034, 0.36), BLACK)
        geom(world, "box", (0.716, sign * 0.587, TABLE_Z), (0.349, 0.001, 0.0002), BRASS)
    geom(world, "box", (0.088, 0, -0.32), (0.094, 0.139, 0.33), WHITE)
    geom(world, "box", (0.088, 0, -0.57), (0.19, 0.23, 0.08), BLACK)
    # An independent display camera plus the three cameras exposed by RUA.
    camera(world, "overview", (1.60, 0.62, 0.824), (0.454, 0.0, 0.285), 38)
    camera(world, "head", (0.24, 0.0, 0.55), (0.715, 0.0, 0.165), 70)
    camera(world, "pour", (1.182, 0.073, 0.53), (0.606, 0.015, 0.329), 42)
    camera(world, "side", (0.61, 1.43, 0.68), (0.423, 0.13, 0.34), 40)
    camera(world, "swing", (1.22, 0.79, 0.68), (0.325, 0.115, 0.405), 41)
    camera(world, "pickup", (1.18, 0.49, 0.47), (0.628, 0.297, 0.247), 42)
    camera(world, "glass", (1.225, -0.51, 0.432), (0.66, -0.24, 0.205), 38)


def _objects(asset, world, shaker_xy, cup_xy):
    # Independent free bodies. Only pad contacts can lift or rotate the props.
    shaker = node(world, "body", name="shaker", pos=(*shaker_xy, TABLE_Z + 0.092))
    node(shaker, "freejoint")
    node(shaker, "inertial", pos=(0, 0, -0.005), mass=0.245, diaginertia=(0.00093, 0.00093, 0.00019))

    def ring(z, r, h, color, **kw):
        geom(shaker, "cylinder", (0, 0, z), (r, h), color, **kw)

    ring(-0.007, SHAKER_R, 0.085, HIDDEN, mask=OBJECT, hits=15, name="shaker_shell")
    ring(0.082, 0.036, 0.005, HIDDEN, mask=OBJECT, hits=15)
    ring(0.095, 0.024, 0.009, HIDDEN, mask=OBJECT, hits=15)
    ring(0.112, 0.010, 0.009, HIDDEN, mask=OBJECT, hits=15)
    node(shaker, "site", name="spout", pos=(0, 0, SPOUT_Z), size=0.001, rgba=HIDDEN)

    cup = node(world, "body", name="cup", pos=(*cup_xy, TABLE_Z + CUP_H / 2))
    node(cup, "freejoint")
    node(cup, "inertial", pos=(0, 0, -0.007), mass=0.084, diaginertia=(0.00015, 0.00015, 0.00008))
    geom(cup, "cylinder", (0, 0, 0), (CUP_R, CUP_H / 2), HIDDEN, OBJECT, 15, name="cup_shell")
    geom(cup, "cylinder", (0, 0, -0.052), (CUP_R, 0.003), HIDDEN, INNER, WATER)
    for theta in np.arange(24) * np.pi / 12:
        c, s = np.cos(theta), np.sin(theta)
        geom(cup, "box", (.0317*c, .0317*s, 0), (.0013,.00435,.055), HIDDEN, INNER, WATER,
             euler=(0,0,theta))
    from .barware import vessels
    vessels(asset,shaker,cup)
    # Mass parcels in an inactive, invisible reservoir until the spout releases them.
    for i in range(DROPS):
        drop = node(world, "body", name=f"drop{i}", pos=(0.1 + 0.015 * i, 1.7, 0.1), gravcomp=1)
        node(drop, "freejoint")
        geom(
            drop,
            "sphere",
            (0, 0, 0),
            DROP_R,
            (0.99, 0.32, 0.025, 0),
            WATER,
            INNER | DESK | WATER,
            name=f"bead{i}",
            mass=0.00055,
            friction=(0.25, 0.0001, 0.0001),
            solref=(0.005, 1),
        )


def build_model(shaker_xy, cup_xy, *, boxes=(), barware=False, service=False):
    root = ET.Element("mujoco", model="X1 Cocktail")
    node(root, "compiler", angle="radian", inertiafromgeom="auto", autolimits="true")
    node(
        root,
        "option",
        timestep=DT,
        integrator="implicitfast",
        cone="elliptic",
        impratio=20,
        iterations=45,
        tolerance="1e-9",
    )
    node(
        node(root, "default"),
        "geom",
        solref=(0.006, 1),
        solimp=(0.95, 0.995, 0.001),
        friction=(1, 0.003, 0.001),
    )
    visual = node(root, "visual")
    node(visual, "global", offwidth=1280, offheight=720, azimuth=30, elevation=-22)
    node(visual, "map", znear=0.002, zfar=10)
    node(visual, "rgba", haze=(0.07, 0.1, 0.125, 1))
    node(visual, "quality", shadowsize=2048, offsamples=4)
    node(
        visual,
        "headlight",
        ambient=(.38,.375,.365),
        diffuse=(0.35, 0.35, 0.35),
        specular=(0.23, 0.23, 0.23),
    )
    asset = node(root, "asset")
    node(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        width=256,
        height=1536,
        rgb1=(0.21, 0.28, 0.32),
        rgb2=(0.057, 0.076, 0.094),
    )
    world = node(root, "worldbody")
    node(world, "light", pos=(0.65, 0.35, 1.9), dir=(-0.14, -0.25, -1), diffuse=(0.64, 0.60, 0.55), cutoff=56)
    node(
        world,
        "light",
        pos=(-0.55, -0.7, 1.2),
        dir=(1, 0.6, -1),
        diffuse=(.38,.40,.42),
        castshadow="false",
    )
    _bar(world)
    if barware:
        from .barware import furnish, paint_textures

        furnish(asset, world, boxes, service)
    else:
        for name, (x, y, w, depth, height) in boxes:
            geom(world, "box", (x / 1000, y / 1000, TABLE_Z + height / 2000),
                 (w / 2000, depth / 2000, height / 2000),
                 (0.95, 0.38, 0.08, 1), DESK, 31, name=name)
    urdf = ET.parse(DEFAULT_URDF)
    visuals = ET.parse(ASSETS / "ex001_robot.urdf")
    kin = X1BimanualKinematics()
    actuator = node(root, "actuator")
    sdk = Path(os.getenv("X1_MODEL_DIR", SDK)).resolve()
    meshes = {}

    def link(parent, name, pos, quat=(1, 0, 0, 0), color=WHITE, moving=True, mask=0):
        xml = urdf.find(f"link[@name='{name}']")
        body = node(parent, "body", name=name, pos=pos, quat=quat, gravcomp=int(moving))
        if moving:
            inertial = xml.find("inertial")
            ii = inertial.find("inertia")
            node(
                body,
                "inertial",
                mass=inertial.find("mass").get("value"),
                pos=inertial.find("origin").get("xyz"),
                fullinertia=[ii.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")],
            )
        for kind in ("collision", "visual"):
            if kind == "collision" and not mask:
                continue
            source = visuals.find(f"link[@name='{name}']/visual") if kind == "visual" else xml.find(kind)
            if source is None:
                continue
            filename = source.find("geometry/mesh").get("filename")
            path = (DEFAULT_URDF.parent / filename.removeprefix("package://x1_description/")
                    if kind == "collision" else sdk / filename)
            # The gripper is drawn from the measured meshes the planner and the self filter use,
            # so the rendered hand and its model agree as they do on the robot.
            measured = DEFAULT_URDF.parent / "mesh" / "collision" / Path(filename).name
            if kind == "visual" and "gripper" in name and measured.is_file():
                path, filename = measured, "measured/" + measured.name
            if not path.is_file():
                raise FileNotFoundError(f"缺少 X1 网格 {path}，请设置 X1_MODEL_DIR")
            if filename not in meshes:
                meshes[filename] = f"mesh{len(meshes)}"
                node(asset, "mesh", name=meshes[filename], file=path)
            col = kind == "collision"
            node(
                body,
                "geom",
                type="mesh",
                mesh=meshes[filename],
                pos=source.find("origin").get("xyz"),
                rgba=HIDDEN if col else color,
                contype=mask if col else 0,
                conaffinity=15 ^ mask if col else 0,
            )
        return body

    link(world, "lift_link", (0, 0, 0), moving=False)
    link(world, "head_yaw_link", (0.1595, 0, 0.2245), moving=False)
    link(world, "head_pitch_link", (0.1595, 0, 0.2865), moving=False, color=BLACK)
    geom(world, "box", (0.135, 0, 0.09), (0.105, 0.13, 0.14), HIDDEN, DESK, 7, name="torso")
    geom(world, "box", (0.15, 0, 0.33), (0.065, 0.085, 0.068), HIDDEN, DESK, 7, name="head_shell")
    for side, mask in zip(ARMS, (LEFT, RIGHT), strict=True):
        chain = kin.chains[side]
        mount = chain.base_in_lift
        arm = f"{side}_arm"
        parent = link(
            world,
            arm + "_base_link",
            mount[:3, 3],
            Rotation.from_matrix(mount[:3, :3]).as_quat()[[3, 0, 1, 2]],
            moving=False,
        )
        for i, (origin, axis, bounds) in enumerate(zip(chain.origins, chain.axes, chain.limits, strict=True)):
            name = f"{arm}_joint{i + 1}"
            parent = link(
                parent,
                f"{arm}_link{i + 1}",
                origin[:3, 3],
                Rotation.from_matrix(origin[:3, :3]).as_quat()[[3, 0, 1, 2]],
                BLACK if i in (0, 5) else WHITE,
                mask=mask,
            )
            node(parent, "joint", name=name, axis=axis, range=bounds, armature=0.015, damping=0.3)
            force = float(urdf.find(f"joint[@name='{name}']/limit").get("effort"))
            node(
                actuator,
                "position",
                joint=name,
                kp=(510, 510, 420, 240, 220, 140)[i],
                kv=(29, 29, 23, 13, 11, 6)[i],
                ctrlrange=bounds,
                forcerange=(-force, force),
            )
        node(parent, "site", name=side + "_tcp", pos=DEFAULT_TCP_OFFSET, size=0.002, rgba=HIDDEN)
        grip = link(parent, arm + "_gripper_base_link", (0, 0, 0))
        geom(grip, "box", (0.042, 0, 0), (0.041, 0.032, 0.028), HIDDEN, mask, 15 ^ mask)
        housing = urdf.find(f"link[@name='{arm}_gripper_base_link']/collision[@name='{side}_wrist_housing']")
        size = np.fromstring(housing.find("geometry/box").get("size"), sep=" ")
        node(grip, "geom", type="box", size=size / 2, pos=housing.find("origin").get("xyz"),
             rgba=WHITE, contype=0, conaffinity=0)
        # The optical mount is independent of the housing envelope.
        lens = joint_offset(arm + "_gripper_camera_base_joint")
        camera(grip, side + "_wrist", lens + [0.002, 0.0, 0.0], (0.192, 0.0, 0.007), 80)
        for name in auxiliary_meshes(side):
            mesh_id = f"{arm}_{name}"
            node(asset, "mesh", name=mesh_id, vertex=np.unique(mesh(name).round(6), axis=0).ravel())
            node(grip, "geom", type="mesh", mesh=mesh_id, rgba=WHITE, contype=mask, conaffinity=15 ^ mask,
                 name=mesh_id.removesuffix("_link"))
        for finger, sign in (("left", 1), ("right", -1)):
            name = f"{arm}_gripper_{finger}"
            j = urdf.find(f"joint[@name='{name}_joint']")
            pos = np.fromstring(j.find("origin").get("xyz"), sep=" ")
            # The same two hulls as in the path check. The opening is measured between the pad faces.
            parts = _finger_parts(finger)
            mid, half, *_ = parts["pad"]
            pos[1] += sign * half[1] - mid[1]
            jaw = link(grip, name + "_link", pos, color=BLACK)
            bounds = (0, STROKE) if sign == 1 else (-STROKE, 0)
            node(jaw, "joint", name=name, type="slide", range=bounds, axis=(0, 1, 0), damping=1)
            node(actuator, "position", joint=name, kp=1800, kv=30, ctrlrange=bounds, forcerange=(-20, 20))
            # Appearance only. Without this plate the camera sees the thin auxiliary jaw behind it, where
            # LingBot-Depth is up to 33 mm too near and the self filter leaves false obstacles.
            geom(jaw, "box", (0.135 - pos[0], sign * PLATE_HALF[1] - pos[1], -pos[2]), PLATE_HALF,
                 (0.09, 0.14, 0.15, 1), name=name + "_plate")
            for part, contact in (("mount", {}), ("pad", {"condim": 6, "friction": (2.2, 0.023, 0.002), "priority": 2})):
                mid, extent, _, support, _ = parts[part]
                shape = f"gripper_{finger}_{part}"
                if side == ARMS[0]:
                    points = support + mid
                    if part == "pad":  # its support covers the whole finger, its box only the pad
                        points = points[np.abs(points[:, 0] - mid[0]) <= extent[0] + 1e-6]
                    node(asset, "mesh", name=shape, vertex=points.ravel())
                node(jaw, "geom", type="mesh", mesh=shape, rgba=HIDDEN, contype=mask, conaffinity=15 ^ mask,
                     name=f"{name}_{part}", **contact)
    _objects(asset, world, shaker_xy, cup_xy)
    from .barware import studio
    studio(asset,world)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    from .barware import brush, surface_texture
    brush(model)
    surface_texture(model)
    if barware:
        paint_textures(model)
    return model
