"""Sent over stdin-free SSH to the existing robot ROS container. Subscribe only."""

import json
import struct
import sys
import time
from collections import deque

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState

rclpy.init(args=["--ros-args", "--disable-external-lib-logs", "--disable-rosout-logs"])
node = rclpy.create_node("x1_rua_cameras")
samples = deque(maxlen=64)
intrinsics = {}
last = {}
out = sys.stdout.buffer


def joints(msg):
    stamp = msg.header.stamp
    samples.append((stamp.sec + 1e-9 * stamp.nanosec, dict(zip(msg.name, msg.position))))
    # Relay measured joints independently of RGB/depth inference, at the station's 50 Hz.
    now = time.monotonic()
    if now - last.get("joints", 0) >= 0.02:
        last["joints"] = now
        t, positions = samples[-1]
        info = json.dumps({"cam": "joints", "time": t, "positions": positions}).encode()
        out.write(struct.pack("!II", len(info), 0) + info)
        out.flush()


def send(cam, msg):
    now = time.monotonic()
    if now - last.get(cam, 0) < 0.08:
        return
    last[cam] = now
    stamp = msg.header.stamp
    meta = dict(
        cam=cam,
        time=stamp.sec + 1e-9 * stamp.nanosec,
        frame=msg.header.frame_id.lstrip("/"),
        k=intrinsics.get(cam),
    )
    if samples:
        meta["joint_time"], meta["positions"] = min(samples, key=lambda s: abs(s[0] - meta["time"]))
    if cam == "depth":
        dt = {"16UC1": "u2", "32FC1": "f4", "mono16": "u2"}[msg.encoding]
        z = np.ndarray(
            (msg.height, msg.width), dtype=dt, buffer=msg.data, strides=(msg.step, np.dtype(dt).itemsize)
        )
        if dt == "f4":
            z = np.nan_to_num(z * 1000).clip(0, 65535).astype(np.uint16)
        payload = cv2.imencode(".png", z, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    else:
        payload = bytes(msg.data)
    info = json.dumps(meta).encode()
    out.write(struct.pack("!II", len(info), len(payload)) + info + payload)
    out.flush()


for name, topic in {
    "head": "/camera_head_front/color/image_raw/compressed",
    "left_wrist": "/camera1/usb_cam1/image_raw/image_compressed",
    "right_wrist": "/camera3/usb_cam3/image_raw/image_compressed",
    "depth": "/camera_head_front/depth/image_raw",
}.items():
    node.create_subscription(
        Image if name == "depth" else CompressedImage,
        topic,
        lambda m, c=name: send(c, m),
        qos_profile_sensor_data,
    )
    info = topic.split("/image_raw")[0] + "/camera_info"
    node.create_subscription(
        CameraInfo,
        info,
        lambda m, c=name: intrinsics.update({c: [list(m.k), m.width, m.height, m.header.frame_id]}),
        qos_profile_sensor_data,
    )
node.create_subscription(JointState, "/joint_states", joints, qos_profile_sensor_data)
rclpy.spin(node)
