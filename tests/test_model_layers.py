"""Offline invariants for the SDK, deployment and measured X1 geometry."""

import hashlib
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from ros2_ws.src.x1_description import prepare
from x1_rua.config import ASSETS, ROBOT_URDF
from x1_rua.l0.geometry import arm_boxes, mesh
from x1_rua.l0.kinematics import X1BimanualKinematics


class ModelLayers(unittest.TestCase):
    def test_sdk_and_deployment_are_not_edited_by_local_overrides(self):
        raw = (ASSETS / "ex001_robot.urdf").read_bytes()
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "fbb450ae64447793d4f18cfb7f1f9655c09e1d0c1327d797fc6656d2727b2aa0",
        )
        original = ET.fromstring(raw)
        vendor = prepare.vendor_robot()
        yaw = "joint[@name='head_yaw_joint']/origin"
        self.assertEqual(original.find(yaw).get("xyz"), "0.1595 0 0.2245")
        self.assertEqual(vendor.find(yaw).get("xyz"), "0.1595 0 0.3745")
        self.assertIsNone(vendor.find(".//collision[@name='right_wrist_housing']"))
        before = ET.tostring(vendor)
        local = yaml.safe_load((prepare.LAYERS / "local.yaml").read_text())
        local["joints"]["head_camera_connector"] = {"xyz": [0.03, 0, 0.07]}
        prepare.apply_local(vendor, local)
        origin = vendor.find("joint[@name='head_camera_connector']/origin")
        self.assertEqual(origin.get("xyz"), "0.03 0 0.07")
        self.assertEqual(origin.get("rpy"), "0 0.59865 0")
        self.assertEqual(ET.tostring(prepare.vendor_robot()), before)

    def test_housing_correction_does_not_shift_lens_or_fingers(self):
        local = yaml.safe_load((prepare.LAYERS / "local.yaml").read_text())
        a, b = prepare.vendor_robot(), prepare.vendor_robot()
        meshes = prepare.apply_local(a, local)
        local["wrist_housing"]["overrides"] = {}
        self.assertEqual(meshes, prepare.apply_local(b, local))
        for tree in (a, b):
            for side in ("left", "right"):
                palm = tree.find(f"link[@name='{side}_arm_gripper_base_link']")
                palm.remove(palm.find(f"collision[@name='{side}_wrist_housing']"))
        self.assertEqual(ET.tostring(a), ET.tostring(b))

    def test_generated_urdf_and_native_surfaces_agree(self):
        model = X1BimanualKinematics()
        robot = ET.parse(ROBOT_URDF)
        for side, front, top in (("left", 0.104, 0.060), ("right", 0.097, 0.047)):
            q = np.array([0.0, 0.29, -0.42, 0.16, -0.01, 0.02])
            flange = model.fk_and_jacobian(side, q, tcp_offset=None)[0]
            boxes = arm_boxes(model, side, q, 0.0)
            camera = next(b for b in boxes if b.name == side + ".camera")
            surface = (camera.triangles().reshape(-1, 3) - flange[:3, 3]) @ flange[:3, :3]
            body = robot.find(f".//collision[@name='{side}_wrist_housing']")
            origin = np.fromstring(body.find("origin").get("xyz"), sep=" ")
            size = np.fromstring(body.find("geometry/box").get("size"), sep=" ")
            np.testing.assert_allclose(surface.min(0), origin - size / 2, atol=1e-9)
            np.testing.assert_allclose(surface.max(0), origin + size / 2, atol=1e-9)
            np.testing.assert_allclose(surface.max(0), [front, 0.038, top], atol=1e-9)
            self.assertEqual(sum(".aux." in b.name for b in boxes), 15 if side == "left" else 0)
            # Read off the placed J4 mesh, which has the link's own frame.
            cable, elbow = (next(b for b in boxes if b.name == f"{side}.{n}") for n in ("elbow_cable", "J4"))
            own = mesh("arm_link4")
            local = (cable.triangles().reshape(-1, 3) - elbow.center[0]) @ elbow.axes[0] + (own.min(0) + own.max(0)) / 2
            np.testing.assert_allclose(local.min(0), [-0.012, 0.040, -0.024], atol=1e-6)
            np.testing.assert_allclose(local.max(0), [0.044, 0.070, 0.026], atol=1e-6)
            self.assertEqual(cable.link, 4)
            loop = next(b for b in boxes if b.name == side + ".shoulder_cable")
            np.testing.assert_allclose(loop.half, [0.0435, 0.011, 0.0475], atol=1e-6)
            self.assertEqual(loop.link, 3)
            wrist = next(b for b in boxes if b.name == side + ".wrist_cable")
            local = (wrist.triangles().reshape(-1, 3) - flange[:3, 3]) @ flange[:3, :3]
            np.testing.assert_allclose(local.min(0), [0, -0.040, 0.040], atol=1e-6)
            np.testing.assert_allclose(local.max(0), [0.055, 0.040, 0.070], atol=1e-6)
            self.assertEqual(wrist.link, 6)
            rear = next(b for b in boxes if b.name == side + ".wrist_cable_rear")
            local = (rear.triangles().reshape(-1, 3) - flange[:3, 3]) @ flange[:3, :3]
            np.testing.assert_allclose(local.max(0), [0.020, 0.040, 0.100], atol=1e-6)
