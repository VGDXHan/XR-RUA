"""Single-flight ROS 2 services for large, host-local snapshots.

Only the process pair inherits the anonymous buffer. DDS carries sequence and
size, never object bytes, file names, descriptors or Python callables. Each
endpoint has one fixed handler. A cancelled call retires its slot before reuse.
"""

import mmap
import os
import pickle
import struct
import subprocess
import sys
from threading import Event, Lock
from time import monotonic

import rclpy
import rclpy.signals
from x1_rua_interfaces.srv import LocalJob

from ..l0.device import Paused

CAPACITY = 64 * 1024 * 1024
HEADER = struct.Struct("<QI")
OFFSET = 64


def write(slot, seq, value):
    payload = pickle.dumps(value, protocol=5)
    if len(payload) > CAPACITY - OFFSET:
        raise ValueError("ROS 2 本地快照超出共享内存上限")
    slot[OFFSET : OFFSET + len(payload)] = payload
    HEADER.pack_into(slot, 0, seq, len(payload))
    return len(payload)


def read(slot, seq, size):
    if not 0 < size <= CAPACITY - OFFSET or HEADER.unpack_from(slot) != (seq, size):
        raise ValueError("ROS 2 快照版本或长度不一致")
    # Copy out all arrays before recycling the slot. Only our inherited peer
    # can write here. Never deserialize data from a ROS message.
    return pickle.loads(slot[OFFSET : OFFSET + size])


class Worker:
    def __init__(self, node, name, log):
        self.name = name
        self.lock = Lock()
        self.seq = 0
        self.client = node.create_client(LocalJob, name + "/process")
        fd = os.memfd_create(name)
        try:
            os.ftruncate(fd, CAPACITY)
            self.slot = mmap.mmap(fd, CAPACITY)
            self.proc = subprocess.Popen(
                [sys.executable, "-B", "-m", "x1_rua.ros2.local", node.get_namespace(), name, str(fd)],
                pass_fds=(fd,),
                stdout=log,
                stderr=subprocess.STDOUT,
                env={k: v for k, v in os.environ.items() if "API_KEY" not in k},
            )
        finally:
            os.close(fd)

    def ready(self, cancelled):
        deadline = monotonic() + 45
        while not self.client.wait_for_service(timeout_sec=0.1):
            if cancelled():
                raise Paused()
            if self.proc.poll() is not None or monotonic() > deadline:
                raise RuntimeError(f"{self.name} 未就绪，请检查 nodes.log")

    def __call__(self, *args, cancelled=lambda: False, timeout=15):
        with self.lock:
            if cancelled():
                raise Paused()
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} 节点已退出")
            seq = self.seq + 1
            self.slot[16] = 0
            size = write(self.slot, seq, args)
            self.seq = seq
            done = Event()
            future = self.client.call_async(LocalJob.Request(sequence=seq, size=size))
            future.add_done_callback(lambda _: done.set())
            deadline = monotonic() + timeout
            while not done.wait(0.01):
                if cancelled():
                    self.slot[16] = 1
                if self.proc.poll() is not None or monotonic() > deadline:
                    future.cancel()
                    self.proc.kill()
                    self.proc.wait()
                    raise RuntimeError(f"{self.name} 节点超时或退出")
            result = future.result()
            if cancelled() or self.slot[16]:
                raise Paused()
            if result.sequence != seq or result.error:
                raise ValueError(result.error or f"{self.name} 返回了错误的快照")
            return read(self.slot, seq, result.size)

    def stop(self):
        if self.proc.poll() is None:
            self.slot[16] = 1
            self.proc.terminate()

    def close(self):
        try:
            self.proc.wait(3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        with self.lock:
            self.slot.close()


def serve(ns, name, fd):
    import traceback
    from contextlib import ExitStack

    import cv2

    from .processors import handler

    cv2.setNumThreads(1)
    parent = os.getppid()
    with ExitStack() as stack:
        slot = stack.enter_context(mmap.mmap(fd, CAPACITY))
        os.close(fd)
        rclpy.init(args=[], signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
        stack.callback(rclpy.try_shutdown)
        node = rclpy.create_node(name, namespace=ns)
        stack.callback(node.destroy_node)
        process = handler(name, ns, stack, lambda: bool(slot[16]) or os.getppid() != parent)
        sequence = 0

        def receive(req, res):
            nonlocal sequence
            res.sequence = req.sequence
            try:
                if req.sequence != sequence + 1:
                    raise ValueError("过期请求")
                args = read(slot, req.sequence, req.size)
                sequence = req.sequence
                res.size = write(slot, sequence, process(*args))
            except Exception as exc:  # noqa: BLE001 - propagate node failures to the owner
                traceback.print_exc()
                res.error = f"{name} · {exc or type(exc).__name__}"
            return res

        node.create_service(LocalJob, name + "/process", receive)
        print(name, os.getpid(), "ready", flush=True)
        import signal

        shutdown = Event()
        signal.signal(signal.SIGTERM, lambda *_: shutdown.set())
        from contextlib import suppress

        from rclpy.executors import ExternalShutdownException

        with suppress(ExternalShutdownException):
            while not shutdown.is_set() and rclpy.ok() and os.getppid() == parent:
                rclpy.spin_once(node, timeout_sec=0.5)


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2], int(sys.argv[3]))
