"""lingbot_depth node. Subscribes to head/exposure and publishes head/depth.

Run on its own with: native/rua_ros.sh -m x1_rua.ros2.depth_node --ros-args -r __ns:=/x1
"""

import os
import signal
import traceback
from contextlib import suppress
from threading import Event
from time import monotonic

import rclpy
import rclpy.signals
from rclpy.executors import ExternalShutdownException
from x1_rua_interfaces.msg import Depth, Exposure

from .messages import LATEST, depth, frame_of


class DepthNode:
    def __init__(self, model, **options):
        self.node = rclpy.create_node("lingbot_depth", **options)
        self.model = model
        self.out = self.node.create_publisher(Depth, "head/depth", LATEST)
        # Subscribe last. A visible subscription tells the camera side that the model is ready.
        self.node.create_subscription(Exposure, "head/exposure", self.receive, LATEST)

    def receive(self, msg):
        start = monotonic()
        try:
            dense, error = self.model(frame_of(msg)), ""
        except Exception as exc:  # noqa: BLE001 - publish the failure for this exposure
            traceback.print_exc()
            dense, error = None, str(exc) or type(exc).__name__
        self.out.publish(depth(msg, dense, inference_ms=(monotonic() - start) * 1000, error=error))


def main():
    from .processors import handler

    parent = int(os.environ.get("RUA_PARENT_PID", 0))
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    model = handler("lingbot_depth", None, None, None)
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    try:
        node = DepthNode(model).node
        print("lingbot_depth", os.getpid(), "ready", flush=True)
        with suppress(ExternalShutdownException):
            while not stop.is_set() and rclpy.ok() and (not parent or os.getppid() == parent):
                rclpy.spin_once(node, timeout_sec=0.5)
        node.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
