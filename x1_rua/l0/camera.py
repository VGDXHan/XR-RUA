"""ROS 2 compressed RGB, depth registration and projection in lift_link."""

import json
import shlex
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from .. import native
from ..config import ARMS, ASSETS, CAMS, GRIPPER_FULL_OPEN, SDK_CONTAINER, SSH_HOST
from .kinematics import X1BimanualKinematics
from .teleop.feedback_runner import RUNNER

OPTICAL = {
    "head": "camera_head_front_color_optical_frame",
    "depth": "camera_head_front_depth_optical_frame",
    "left_wrist": "left_arm_gripper_camera_color_frame",
    "right_wrist": "right_arm_gripper_camera_color_frame",
}
BODY_JOINTS = ("lift_joint", "head_yaw_joint", "head_pitch_joint", "left_wheel_joint", "right_wheel_joint")


@dataclass
class Frame:
    rgb: np.ndarray
    stamp: float
    k: np.ndarray | None = None
    pose: np.ndarray | None = None  # lift_link <- optical
    depth: np.ndarray | None = None  # aligned, metres

    received: float | None = None  # monotonic capture receipt, before inference
    depth_origin: np.ndarray | None = None  # actual depth optical centre, in lift_link
    sensor_depth: np.ndarray | None = None  # what `depth` was completed from
    depth_source: str = "fixture"  # Sensor adapters explicitly tag inference inputs.
    positions: dict[str, float] | None = None  # measured at RGB exposure

    def ray(self, xy):
        if self.pose is None or self.k is None:
            raise ValueError("No calibrated optical frame for this camera")
        return self.pose[:3, :3] @ np.linalg.solve(self.k, [*xy, 1.0])

    def project(self, xyz):
        if self.pose is None or self.k is None:
            raise ValueError("No calibrated optical frame for this camera")
        p = self.k @ self.pose[:3, :3].T @ (np.array(xyz) - self.pose[:3, 3])
        h, w = self.rgb.shape[:2]
        if p[2] <= 0:
            return None
        x, y = p[:2] / p[2]
        return (float(x), float(y)) if 0 <= x < w and 0 <= y < h else None

    def points(self, mask):
        if self.depth_source == "sensor":
            raise ValueError("传感器深度仅供 LingBot-Depth 输入")
        if self.depth is None:
            raise ValueError("Missing depth. Measure from the live RGB-D head camera.")
        rays = self.pose[:3, :3] @ np.linalg.inv(self.k)
        return native.core.points(self.depth, mask, rays, self.pose[:3, 3])


def register(depth, kd, kc, color_from_depth, shape):
    y, x = np.where((depth > 0) & (depth < 3.0))
    points = np.linalg.solve(kd, np.stack([x, y, np.ones_like(x)])) * depth[y, x]
    u, v, z = kc @ (color_from_depth[:3, :3] @ points + color_from_depth[:3, 3:4])
    u, v = np.rint([u / z, v / z]).astype(int)
    h, w = shape
    valid = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    aligned = np.full(shape, np.inf, dtype=np.float32)
    np.minimum.at(aligned, (v[valid], u[valid]), z[valid])
    aligned[~np.isfinite(aligned)] = 0.0
    return aligned


@cache
def camera_model():
    return X1BimanualKinematics()


def exposure_row(positions):
    row = []
    for arm in ARMS:
        row.extend(positions[f"{arm}_arm_joint{i}"] for i in range(1, 7))
        row.append(np.clip(positions[f"{arm}_arm_gripper"] / GRIPPER_FULL_OPEN, 0., 1.))
    return np.asarray(row)


def calibration(meta, shape):
    if not meta.get("k"):
        raise ValueError("等待相机内参")
    if "positions" not in meta or abs(meta["joint_time"] - meta["time"]) > 0.12:
        raise ValueError("等待与图像同步的实机关节反馈")
    k, w, h, _ = meta["k"]
    k = np.diag([shape[1] / w, shape[0] / h, 1.0]) @ np.reshape(k, (3, 3))
    pose = camera_model().transform("lift_link", OPTICAL[meta["cam"]], meta["positions"])
    return k, pose


class RosCameras:
    def __init__(self):
        src = Path(__file__).with_name("remote_cameras.py").read_text()
        cmd = shlex.join(
            [
                "docker",
                "exec",
                "-i",
                SDK_CONTAINER,
                "python3",
                "-u",
                "-c",
                RUNNER,
                src,
                "rua-cameras",
                "/proc/1/environ",
                "binary",
            ]
        )
        self.proc = subprocess.Popen(
            [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oStrictHostKeyChecking=yes",
                "-oUpdateHostKeys=no",
                "-oConnectTimeout=5",
                SSH_HOST,
                cmd,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.after_motion = 0.0
        self.joint_sample = None
        self.buf = {c: deque(maxlen=6) for c in (*CAMS, "depth")}
        self.stop = threading.Event()
        self.errors = deque(maxlen=3)
        self.lock = threading.Lock()
        for fn in (self._read, self._lease, self._stderr):
            threading.Thread(target=fn, daemon=True).start()

    def _stderr(self):
        for line in self.proc.stderr:
            self.errors.append(line.decode(errors="replace").strip())

    def _lease(self):
        while not self.stop.wait(1):
            try:
                self.proc.stdin.write(b"alive\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):
                return

    def _read(self):
        stream = self.proc.stdout
        try:
            while not self.stop.is_set():
                header = stream.read(8)
                if not header:
                    return
                a, b = struct.unpack("!II", header)
                meta = json.loads(stream.read(a))
                if meta["cam"] == "joints":
                    self.joint_sample = (meta["time"], meta["positions"])
                    continue
                data = np.frombuffer(stream.read(b), dtype=np.uint8)
                if meta["cam"] == "depth":
                    img = cv2.imdecode(data, -1).astype(np.float32) / 1000.0
                else:
                    img = cv2.cvtColor(cv2.imdecode(data, 1), cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.buf[meta["cam"]].append((meta, img, time.monotonic()))
        except Exception as exc:
            self.errors.append(str(exc))

    def decision_frame(self, state, names=CAMS):
        """Pair the two wrist streams by source time, retaining the measured offsets."""
        head = self.frame("head")
        frames = {"head": head}
        row = state()
        if head.positions is not None:
            row = exposure_row(head.positions)
        metadata = {}
        with self.lock:
            now = time.monotonic()
            depth = min(self.buf["depth"], key=lambda r: abs(r[0]["time"] - head.stamp), default=None)
            for name in names:
                if name == "head":
                    continue
                candidates = [
                    r for r in self.buf[name] if r[2] > self.after_motion and now - r[2] <= 1.
                ]
                if candidates:
                    meta, rgb, received = min(candidates, key=lambda r: abs(r[0]["time"] - head.stamp))
                    if abs(meta["time"] - head.stamp) <= .12:
                        frames[name] = Frame(rgb, meta["time"], received=received)
                        metadata[name] = meta
        if depth and abs(depth[0]["time"] - head.stamp) <= .12:
            for name, meta in metadata.items():
                frame = frames[name]
                try:
                    frame.k, frame.pose = calibration(meta, frame.rgb.shape)
                except (KeyError, ValueError, RuntimeError):
                    pass  # No matching wrist TF. Do not invent a pose.
        return frames, row

    def invalidate(self):
        # Receipt is local monotonic time. Device and host clocks need not agree.
        with self.lock:
            self.after_motion = time.monotonic()

    def preview(self, cam):
        """Nonblocking display-only sample. Never wait for post-motion images on the Qt thread."""
        with self.lock:
            q = self.buf[cam]
            if not q or q[-1][2] <= self.after_motion or time.monotonic() - q[-1][2] > 1.0:
                return None
            meta, rgb, received = q[-1]
            return Frame(rgb, meta["time"], received=received)

    def rates(self):
        """Pictures per second of each camera by their arrival, None when the last one is over a second old."""
        with self.lock:
            now = time.monotonic()
            times = {cam: [r[2] for r in self.buf[cam]] for cam in CAMS}
        return {cam: (len(t) - 1) / max(1e-3, t[-1] - t[0]) if len(t) > 1 and now - t[-1] <= 1.0 else None
                for cam, t in times.items()}

    def latest(self, cam):
        deadline = time.monotonic() + .35
        while True:
            with self.lock:
                q = self.buf[cam]
                if not q or time.monotonic() - q[-1][2] > 1.0:
                    raise RuntimeError(f"{cam} 无实时画面 " + " ".join(self.errors))
                if q[-1][2] > self.after_motion:
                    return q[-1]
            if time.monotonic() >= deadline or self.stop.wait(.01):
                raise ValueError(f"{cam} 尚未收到动作后的新画面")

    def frame(self, cam, geometry=True):
        meta, rgb, _ = self.latest(cam)
        frame = Frame(rgb, meta["time"])
        if not geometry:
            return frame
        dm, depth, received = self.latest("depth")
        if cam == "head":
            with self.lock:
                recent = [r for r in self.buf[cam] if r[2] > self.after_motion]
                if not recent:
                    raise ValueError("需要动作后的新画面")
                meta, rgb, rgb_received = min(recent, key=lambda r: abs(r[0]["time"] - dm["time"]))
            if abs(meta["time"] - dm["time"]) > 0.12:
                raise RuntimeError("头部彩色与深度图不同步")
            frame = Frame(rgb, meta["time"], received=min(received, rgb_received))
        try:
            frame.k, frame.pose = calibration(meta, rgb.shape)
            frame.positions = meta["positions"]
        except (RuntimeError, ValueError):
            if cam != "head":
                return frame
            raise
        if cam == "head":
            kd, td = calibration(dm, depth.shape)
            frame.depth_origin = td[:3, 3].copy()
            frame.depth_source = "sensor"
            frame.depth = register(depth, kd, frame.k, np.linalg.inv(frame.pose) @ td, rgb.shape[:2])
        return frame

    def close(self):
        self.stop.set()
        self.proc.stdin.close()
        try:
            self.proc.wait(3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()


class StillCameras:
    """One real recording. No artificial depth or inferred completion."""

    def __init__(self):
        self.frames = {
            c: Frame(cv2.cvtColor(cv2.imread(str(ASSETS / (c + ".jpg"))), cv2.COLOR_BGR2RGB), 0)
            for c in CAMS
        }

    def frame(self, cam, geometry=True):
        return self.frames[cam]

    def close(self):
        pass
