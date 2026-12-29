"""Device-local grasp records. Never serialize commands, execution queues or obstacle maps."""

import hashlib
import json
import os
from datetime import datetime
from tempfile import NamedTemporaryFile

import numpy as np

from .config import ARMS, ROBOT_URDF, ROOT
from .l1.object_fusion import SURFACE
from .station.scene import SAME_BODY_M

WHEELS = ("left_wheel_joint", "right_wheel_joint")


def basis(frame, kin, workspace):
    """The base must still refer to the same installation, not merely the same robot."""
    positions = frame.world.body_joints
    if not workspace or not positions or not all(k in positions for k in ("lift_joint", *WHEELS)):
        return None
    return {"workspace": workspace, "wheels": [positions[k] for k in WHEELS],
            "base_from_lift": kin.transform("base_link", "lift_link", positions).tolist()}


def rebase(point, old, new):
    if not point or not old or not new or old["workspace"] != new["workspace"] or old["wheels"] != new["wheels"]:
        return None
    pose = np.linalg.solve(new["base_from_lift"], old["base_from_lift"])
    return tuple((pose @ np.r_[point, 1.])[:3].tolist())


class DeviceRecord:
    def __init__(self, device_id, workspace, directory=ROOT / "logs/physical"):
        self.device_id = device_id
        self.workspace = workspace
        self.path = directory / (hashlib.sha256(device_id.encode()).hexdigest() + ".json")
        self.model = hashlib.sha256(ROBOT_URDF.read_bytes()).hexdigest()
        self.pending = {}
        self.notes = {}
        self.initial = None
        if not self.path.exists():
            return
        saved = json.loads(self.path.read_text())
        if saved.get("device") != device_id or saved.get("urdf") != self.model:
            self.notes["device"] = "设备或标定不一致，未沿用上次状态"
            return
        self.initial = saved.get("initial_joints")
        self.pending = saved.get("held", {})

    def write(self, initial, scene):
        held = self.pending.copy()
        for arm, binding in scene.held.items():
            key, local, size = binding
            tracker, item = scene.trackers[key], scene.pickup_items[arm]
            held[arm] = dict(label=tracker.label, query=tracker.query, size=list(size),
                             shape=binding.geometry.shape, local=local.tolist(),
                             geometry_version=binding.geometry_revision, geometry_missing=binding.geometry.missing,
                             first_pickup_center=scene.homes.get(key), last_pickup_center=scene.last_homes.get(key),
                             bases=scene.home_bases.get(key), turned=scene.turned.get(key, 0.0),
                             pickup={k: item[k] for k in ("size", "wall_height", "spout", "spout_feature") if k in item})
        doc = dict(device=self.device_id, urdf=self.model, time=datetime.now().astimezone().isoformat(),
                   initial_joints=initial.reshape(2, 7)[:, :6].tolist() if initial is not None else self.initial,
                   held=held)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=self.path.parent, mode="w", delete=False) as stream:
            json.dump(doc, stream, default=lambda v: v.tolist(), ensure_ascii=False, allow_nan=False)
        os.replace(stream.name, self.path)

    def verify(self, scene, arm, saved):
        """A fresh independently identified track must agree with FK, size and measured contact."""
        robot = scene.robot
        if robot.identify is None or not saved.get("query") or not saved.get("local"):
            raise ValueError("缺少独立辨认或抓握记录")
        result = scene.find(saved["label"], prompt=saved["query"])
        if not result["found"]:
            raise ValueError(result["reason"])
        key = result["id"]
        with scene.cv:
            frame = scene.fresh()
            item = scene.measured_target(frame, key)
            if item["label"] != saved["label"]:
                raise ValueError("缺少当前独立视觉测量")
            state = robot.state()[arm]
            flange = robot.plan.kin.fk_and_jacobian(arm, state.joints, tcp_offset=None)[0]
            local = np.asarray(saved["local"])
            expected = flange @ local
            model = getattr(frame, "models", {}).get(key)
            if ({"top", "bottom", "width"}.intersection(saved.get("geometry_missing", ()))
                    or model and (not model.geometry.center_known
                                  or not np.allclose(model.geometry.size, saved["size"], atol=SURFACE, rtol=0))):
                raise ValueError("上次抓握的物体外形未获完整复核")
            if (item["shape"] != saved["shape"]
                    or not np.allclose(item["size"], saved["pickup"]["size"], atol=SURFACE, rtol=0)
                    or not np.linalg.norm(expected[:3, 3] - item["center"]) < SAME_BODY_M
                    or state.width_m is None
                    or abs(state.width_m - min(item["size"][:2])) > SURFACE):
                raise ValueError("实测几何或指间位置与上次抓握不符")
            # Current upright fits do not measure arbitrary 3-D orientation.
            if (item["shape"] != "sphere" and
                    np.linalg.norm(expected[:3, 2] - [0, 0, 1]) * saved["size"][2] / 2 > SURFACE):
                raise ValueError("无法复核物体朝向")
            now = basis(frame, robot.plan.kin, self.workspace)
            first, last = saved.get("bases") or (None, None)
            home = rebase(saved.get("first_pickup_center", saved.get("home")), first, now)
            last_home = rebase(saved.get("last_pickup_center", saved.get("last_home")), last, now)
            scene.resume_grasp(key, arm, local, saved, home, last_home, now)
        return home is not None and last_home is not None

    def recover(self, scene):
        if not self.pending:
            return
        for arm in ARMS:
            if arm not in self.pending:
                continue
            saved = self.pending[arm]
            status = scene.robot.state()[arm]
            if status.holding is False:
                self.pending.pop(arm)
                continue
            if status.holding is None or status.effort is None:
                self.notes[arm] = f"{arm} 接触未确认，未恢复绑定"
                continue
            try:
                origins = self.verify(scene, arm, saved)
            except ValueError as exc:
                self.notes[arm] = f"{arm} 上次记录为{saved['label']}，复核未通过，{exc}"
            else:
                self.pending.pop(arm)
                scene.current()  # Wait for the planner's world to contain the same attachment.
                self.notes[arm] = f"{arm} 已按本次观测恢复持物" + ("" if origins else "，原位未确认")
