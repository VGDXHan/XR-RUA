"""Camera side of the depth topics: publish every exposure, use the newest finished depth."""

import os
import subprocess
import sys
from threading import Condition
from time import monotonic

from x1_rua_interfaces.msg import Depth, Exposure

from ..l0.device import Paused
from .messages import LATEST, exposure, pixels


class DepthClient:
    name = "lingbot_depth"
    KEEP = 16  # exposures waiting for depth, over a second at the camera rate

    def __init__(self, node, log):
        self.node = node
        self.cv = Condition()
        self.seq = 0
        self.reply = None
        self.sent = {}
        self.answered = 0
        self.publisher = node.create_publisher(Exposure, "head/exposure", LATEST)
        self.subscription = node.create_subscription(Depth, "head/depth", self.receive, LATEST)
        env = {k: v for k, v in os.environ.items() if "API_KEY" not in k}
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "x1_rua.ros2.depth_node",
             "--ros-args", "-r", f"__ns:={node.get_namespace()}"],
            stdout=log, stderr=subprocess.STDOUT, env=dict(env, RUA_PARENT_PID=str(os.getpid())),
        )

    def ready(self, cancelled):
        deadline = monotonic() + 45
        while not (self.publisher.get_subscription_count() and self.node.count_publishers(self.subscription.topic_name)):
            if cancelled():
                raise Paused()
            if self.proc.poll() is not None or monotonic() > deadline:
                raise RuntimeError(f"{self.name} 未就绪，请检查 nodes.log")
            with self.cv:
                self.cv.wait(0.1)

    def receive(self, msg):
        with self.cv:
            self.answered = max(self.answered, msg.seq)
            if msg.seq in self.sent:
                self.reply = msg
            self.cv.notify_all()

    def publish(self, frames, row):
        """Send one exposure without waiting. The node skips to the newest one by itself."""
        with self.cv:
            self.seq += 1
            seq = self.seq
        msg = exposure(frames["head"], row, seq)
        with self.cv:
            self.sent[seq] = frames, row
            waiting = self.reply.seq if self.reply else None
            for old in list(self.sent)[: -self.KEEP]:
                if old != waiting:
                    del self.sent[old]
        self.publisher.publish(msg)

    def idle(self, timeout):
        """Wait until the node has answered the last exposure, so the next one is captured fresh.

        A lost message only delays the next exposure by the timeout.
        """
        with self.cv:
            self.cv.wait_for(lambda: self.answered >= self.seq, timeout)

    def latest(self, timeout):
        """Newest unread depth with the images and joints of its own exposure, or None."""
        with self.cv:
            self.cv.wait_for(lambda: self.reply is not None, timeout)
            reply, self.reply = self.reply, None
            if reply is None:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"{self.name} 节点已退出")
                return None
            frames, row = self.sent[reply.seq]  # receive() accepts only waiting exposures
            for old in [k for k in self.sent if k <= reply.seq]:
                del self.sent[old]
        if reply.error:
            raise ValueError(reply.error)
        return frames, row, pixels(reply.depth, "32FC1"), reply.inference_ms

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()

    def close(self):
        try:
            self.proc.wait(3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.node.destroy_subscription(self.subscription)
        self.node.destroy_publisher(self.publisher)
