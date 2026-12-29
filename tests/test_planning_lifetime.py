"""Local ROS nodes only. No device or simulator."""

import os
import select
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def connect(directory):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack

    from x1_rua.ros2.runtime import session

    with ExitStack() as stack:
        # The workbench connects on a thread that ends before disconnection.
        with ThreadPoolExecutor(1) as pool:
            pool.submit(stack.enter_context, session(directory)).result()
        print("connected", flush=True)
        sys.stdin.buffer.read(1)


def children(pid):
    output = subprocess.check_output(["ps", "--ppid", str(pid), "-o", "pid="])
    return [int(child) for child in output.split()]


class PlanningLifetimeTests(unittest.TestCase):
    def start_client(self):
        directory = self.enterContext(tempfile.TemporaryDirectory(dir="logs"))
        client = self.enterContext(subprocess.Popen(
            [sys.executable, "-B", __file__, "--connect", directory],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        ))
        self.assertTrue(select.select([client.stdout], [], [], 25)[0])
        self.assertEqual(client.stdout.readline(), b"connected\n")
        owner, = children(client.pid)
        nodes = children(owner)
        self.assertEqual({Path(f"/proc/{pid}/exe").resolve().name for pid in nodes},
                         {"x1_plan", "robot_state_publisher"})
        fd = os.pidfd_open(owner)
        self.addCleanup(os.close, fd)
        return client, fd, nodes, Path(directory)

    def check_exit(self, session, crash):
        client, fd, nodes, directory = session
        if crash:
            client.kill()
        else:
            client.stdin.close()
        self.assertEqual(client.wait(timeout=20), -signal.SIGKILL if crash else 0)
        self.assertTrue(select.select([fd], [], [], 20)[0])
        for pid in nodes:
            self.assertFalse(Path(f"/proc/{pid}").exists())
        for name in ("moveit", "robot_state_publisher"):
            self.assertIn("signal_handler", (directory / f"{name}.log").read_text())

    def test_disconnect(self):
        self.check_exit(self.start_client(), crash=False)

    def test_killed_client_only_stops_its_own_nodes(self):
        first = self.start_client()
        second = self.start_client()
        self.check_exit(first, crash=True)
        client, fd, nodes, _ = second
        self.assertIsNone(client.poll())
        self.assertFalse(select.select([fd], [], [], 0)[0])
        for pid in nodes:
            self.assertTrue(Path(f"/proc/{pid}/exe").exists())
        self.check_exit(second, crash=False)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--connect"]:
        connect(sys.argv[2])
    else:
        unittest.main()
