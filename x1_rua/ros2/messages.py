"""Conversions between camera frames and ROS 2 messages."""

from array import array

import numpy as np
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from x1_rua_interfaces.msg import Depth, Exposure

from ..l0.camera import OPTICAL
# Only the newest exposure matters. A slow subscriber skips frames instead of queueing them.
LATEST = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
FRAME_ID = OPTICAL["head"]


def image(pixels, encoding):
    pixels = np.ascontiguousarray(pixels)
    msg = Image(height=pixels.shape[0], width=pixels.shape[1], encoding=encoding, step=pixels.strides[0])
    data = array("B")
    data.frombytes(pixels.tobytes())
    msg.data = data
    return msg


def pixels(msg, encoding):
    dtype, channels = {"rgb8": (np.uint8, 3), "32FC1": (np.float32, 1)}[encoding]
    if msg.encoding != encoding or msg.is_bigendian:
        raise ValueError(f"图像编码应为 {encoding}")
    shape = (msg.height, msg.width, channels) if channels > 1 else (msg.height, msg.width)
    data = np.frombuffer(msg.data, dtype)
    if data.size != np.prod(shape):
        raise ValueError("图像数据长度不一致")
    return data.reshape(shape)


def exposure(frame, row, seq):
    if frame.depth_source != "sensor":
        raise ValueError("曝光只携带传感器深度")
    msg = Exposure(
        seq=seq,
        received=float(frame.received),
        rgb=image(frame.rgb, "rgb8"),
        sensor_depth=image(frame.depth.astype(np.float32, copy=False), "32FC1"),
        k=np.asarray(frame.k, float).ravel(),
        pose=np.asarray(frame.pose, float).ravel(),
        joints=np.asarray(row, float),
    )
    msg.header.frame_id = FRAME_ID
    msg.header.stamp = Time(nanoseconds=round(frame.stamp * 1e9)).to_msg()
    msg.rgb.header = msg.sensor_depth.header = msg.header
    return msg


def frame_of(msg):
    from ..l0.camera import Frame

    return Frame(
        pixels(msg.rgb, "rgb8"),
        Time.from_msg(msg.header.stamp).nanoseconds * 1e-9,
        np.array(msg.k).reshape(3, 3),
        np.array(msg.pose).reshape(4, 4),
        pixels(msg.sensor_depth, "32FC1"),
        received=msg.received,
        depth_source="sensor",
    )


def depth(source, dense=None, *, inference_ms=0.0, error=""):
    msg = Depth(header=source.header, seq=source.seq, received=source.received,
                inference_ms=float(inference_ms), error=error)
    if dense is not None:
        msg.depth = image(dense.astype(np.float32, copy=False), "32FC1")
        msg.depth.header = source.header
    return msg
