"""Compose one calibrated description for FK, robot_state_publisher and MoveIt."""

import hashlib
import math
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "assets"
LAYERS = ASSETS / "calibration"
PREFIX = ROOT / ".cache/moveit/model"
OUT = PREFIX / "share/x1_description"


def triplet(values):
    return " ".join(map(str, values))


def apply_joints(robot, overrides):
    joints = {j.get("name"): j for j in robot.findall("joint")}
    for name, values in overrides.items():
        joint = joints[name]
        for field, value in values.items():
            if field == "parent":
                joint.find("parent").set("link", value)
            else:
                joint.find("origin").set(field, triplet(value))


def vendor_robot():
    """Start from the unmodified SDK file on every build. Overrides are absolute."""
    robot = ET.parse(ASSETS / "ex001_robot.urdf").getroot()
    vendor = yaml.safe_load((LAYERS / "vendor.yaml").read_text())
    apply_joints(robot, vendor["joints"])
    groups = vendor["mesh_groups"]
    for m in robot.findall("link/collision/geometry/mesh"):
        parts = m.get("filename").split("/")
        parts[1] = groups.get(parts[1], parts[1])
        m.set("filename", "/".join(parts))
    return robot


def add_housing(palm, side, housing):
    """A solid URDF box expressed in the flange frame, independent of the optical frame."""
    bounds = housing | housing["overrides"].get(side, {})
    rear, front = bounds["rear_x"], bounds["front_x"]
    bottom, top = bounds["bottom_z"], bounds["top_z"]
    half = bounds["half_width"]
    add_box(palm, f"{side}_wrist_housing", (rear, -half, bottom), (front, half, top))


def add_box(link, name, low, high):
    collision = ET.SubElement(link, "collision", name=name)
    center = [(a + b) / 2 for a, b in zip(low, high, strict=True)]
    ET.SubElement(collision, "origin", rpy="0 0 0", xyz=triplet(center))
    size = [b - a for a, b in zip(low, high, strict=True)]
    ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=triplet(size))


def add_collision(link, mesh):
    collision = ET.SubElement(link, "collision")
    ET.SubElement(collision, "origin", rpy="0 0 0", xyz="0 0 0")
    ET.SubElement(ET.SubElement(collision, "geometry"), "mesh", filename=mesh)


def trim(raw, cut):
    """Press the vertices of a binary STL that stand beyond a height onto it."""
    data = bytearray(raw)
    for face in range(84, len(data), 50):
        for at in range(face + 12, face + 48, 12):
            x, _, z = struct.unpack_from("<3f", data, at)
            if x >= cut["from_x"]:
                z = min(max(z, cut.get("min_z", -math.inf)), cut.get("max_z", math.inf))
                struct.pack_into("<f", data, at + 8, z)
    return bytes(data)


def apply_local(robot, local):
    """Apply only this unit's geometry and return the replacement mesh bytes."""
    apply_joints(robot, local["joints"])
    grip = local["gripper"]
    housing = local["wrist_housing"]
    sources = {}

    def measured(name):
        rel = f"mesh/collision/{name}.STL"
        sources[rel] = (LAYERS / "local" / f"{name}.STL").read_bytes()
        return rel

    for name in grip["meshes"]:
        measured(name)
    for name, cut in local["trimmed"].items():
        # Both arms use the same file.
        rel = robot.find(f"link[@name='left_{name}']/collision/geometry/mesh").get("filename")
        sources[rel] = trim((ASSETS / rel).read_bytes(), cut)
    for side in ("left", "right"):
        arm = side + "_arm"
        flange = robot.find(f"link[@name='{arm}_link6']")
        adjacent = robot.find(f"link[@name='{arm}_link5']/collision/geometry/mesh")
        add_collision(flange, str(Path(adjacent.get("filename")).with_name(grip["flange_mesh"])))
        palm = robot.find(f"link[@name='{arm}_gripper_base_link']")
        if parts := grip["auxiliary"].get(side):
            # A link of its own: a gripped body may lean on the claw, but not on the palm.
            claw = ET.SubElement(robot, "link", name=f"{arm}_gripper_claw_link")
            for part in parts:
                add_collision(claw, measured(f"gripper_aux_{part}_link"))
            fixed = ET.SubElement(robot, "joint", name=f"{arm}_gripper_claw_joint", type="fixed")
            ET.SubElement(fixed, "origin", rpy="0 0 0", xyz="0 0 0")
            ET.SubElement(fixed, "parent", link=palm.get("name"))
            ET.SubElement(fixed, "child", link=claw.get("name"))
        add_housing(palm, side, housing)
        for name, part in local["attached"].items():
            add_box(robot.find(f"link[@name='{side}_{part['link']}']"), f"{side}_{name}", part["min"], part["max"])
    return sources


def apply_limits(robot):
    # Apply the hardware limits once, before stripping the control plugins.
    joints = {j.get("name"): j for j in robot.findall("joint")}
    controls = {j.get("name"): j for j in robot.findall("ros2_control/joint")}
    for side in ("left", "right"):
        for index in range(1, 7):
            name = f"{side}_arm_joint{index}"
            lim = joints[name].find("limit")
            for bound, fn in (("lower", max), ("upper", min)):
                value = float(controls[name].findtext(f"param[@name='{bound}_limit']"))
                if not math.isfinite(value):
                    raise ValueError(f"{name} 硬件限位无效")
                lim.set(bound, str(fn(float(lim.get(bound)), value)))
            if not float(lim.get("lower")) < float(lim.get("upper")):
                raise ValueError(f"{name} 关节限位无交集")
            lim.set("velocity", "1.1")
    for control in robot.findall("ros2_control"):
        robot.remove(control)


def prepare():
    if not OUT.resolve().is_relative_to(ROOT):
        raise ValueError("模型输出路径不在 RUA 内")
    package = PREFIX / "share/ament_index/resource_index/packages/x1_description"
    package.parent.mkdir(parents=True, exist_ok=True)
    package.touch()
    OUT.mkdir(parents=True, exist_ok=True)
    robot = vendor_robot()
    local = yaml.safe_load((LAYERS / "local.yaml").read_text())
    replacements = apply_local(robot, local)
    apply_limits(robot)
    semantic = ET.Element("robot", name=robot.get("name"))
    manifest = {}
    for link in robot.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        for m in link.findall("collision/geometry/mesh"):
            rel = m.get("filename")
            target = OUT / rel
            if not target.resolve().is_relative_to(OUT):
                raise ValueError(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if rel in replacements:
                target.write_bytes(replacements[rel])
            else:
                shutil.copyfile(ASSETS / rel, target)
            manifest[rel] = hashlib.sha256(target.read_bytes()).hexdigest()
            m.set("filename", "package://x1_description/" + rel)
    for joint in robot.findall("joint"):
        parent, child = (joint.find(k).get("link") for k in ("parent", "child"))
        ET.SubElement(semantic, "disable_collisions", link1=parent, link2=child, reason="Adjacent")
        if joint.get("type") == "continuous":
            ET.SubElement(semantic, "passive_joint", name=joint.get("name"))
    pair = ET.SubElement(semantic, "group", name="both_arms")
    for side in ("left", "right"):
        arm = side + "_arm"
        flange = arm + "_link6"
        tcp = side + "_tcp"
        ET.SubElement(robot, "link", name=tcp)
        fixed = ET.SubElement(robot, "joint", name=tcp + "_fixed", type="fixed")
        ET.SubElement(fixed, "origin", xyz=triplet(local["gripper"]["tcp_xyz"]))
        ET.SubElement(fixed, "parent", link=flange)
        ET.SubElement(fixed, "child", link=tcp)
        ET.SubElement(
            ET.SubElement(semantic, "group", name=arm), "chain", base_link="lift_link", tip_link=tcp
        )
        ET.SubElement(pair, "group", name=arm)
        # The shoulder passes through the fixed lift mounting plate.
        ET.SubElement(
            semantic, "disable_collisions", link1=arm + "_link1", link2="lift_link", reason="Adjacent"
        )
        # The gripper base and joint 6 share the same frame.
        ET.SubElement(
            semantic,
            "disable_collisions",
            link1=arm + "_link5",
            link2=arm + "_gripper_base_link",
            reason="Adjacent",
        )
        hand = ET.SubElement(semantic, "group", name=side + "_hand")
        ET.SubElement(semantic, "end_effector", name=side + "_gripper",
                      parent_link=flange, group=side + "_hand", parent_group=arm)
        ET.SubElement(hand, "link", name=arm + "_gripper_base_link")
        # Independent measured displacements. The factory mimic maps motor angle, not pad gap.
        for jaw in ("left", "right"):
            ET.SubElement(hand, "link", name=f"{arm}_gripper_{jaw}_link")
            j = robot.find(f"joint[@name='{arm}_gripper_{jaw}_joint']")
            j.remove(j.find("mimic"))
            lower, upper = local["gripper"]["finger_limits_m"]
            j.find("limit").attrib.update(lower=str(lower), upper=str(upper))
            ET.SubElement(semantic, "passive_joint", name=j.get("name"))
        claw = arm + "_gripper_claw_link"
        if robot.find(f"link[@name='{claw}']") is not None:
            ET.SubElement(hand, "link", name=claw)
            # Bolted to the palm, as close to these as the palm itself.
            for near in (arm + "_link5", flange, arm + "_gripper_left_link", arm + "_gripper_right_link"):
                ET.SubElement(semantic, "disable_collisions", link1=near, link2=claw, reason="Adjacent")
    for name, root in (("x1.urdf", robot), ("x1.srdf", semantic)):
        ET.indent(root)
        ET.ElementTree(root).write(OUT / name, encoding="unicode")
    shutil.copyfile(ROOT / "assets/X2ROBOT_LICENSE", OUT / "LICENSE")
    (OUT / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sorted(manifest.items())))
    print("X1 planning model:", len(manifest), "collision meshes in", OUT)


if __name__ == "__main__":
    prepare()
