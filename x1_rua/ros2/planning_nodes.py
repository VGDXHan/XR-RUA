"""Own the two native ROS nodes for one connection. No SDK session."""

import json
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

from ..config import DESCRIPTION, ROBOT_URDF, ROOT


def stop(proc):
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=8)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run(directory, namespace):
    prefix = ROOT / ".cache/moveit"
    args = [
        str(prefix / "build/x1_plan"), str(DESCRIPTION),
        "--ros-args", "-r", f"__ns:={namespace}",
        "--params-file", str(ROOT / "ros2_ws/src/x1_moveit_config/planners.yaml"),
        "--params-file", str(ROOT / "ros2_ws/src/x1_moveit_config/grasp.yaml"),
    ]
    rsp = prefix / "root/opt/ros/jazzy/lib/robot_state_publisher/robot_state_publisher"
    state_args = [
        str(rsp), "--ros-args", "-r", f"__ns:={namespace}",
        "-r", "/tf:=tf", "-r", "/tf_static:=tf_static",
        "-p", "publish_frequency:=50.0", "-p", "robot_description:=" + json.dumps(ROBOT_URDF.read_text()),
    ]
    with ExitStack() as stack:
        for argv, name in ((state_args, "robot_state_publisher"), (args, "moveit")):
            log = stack.enter_context((directory / f"{name}.log").open("a"))
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            stack.callback(stop, proc)
        print("started", flush=True)
        sys.stdin.buffer.read(1)  # EOF on disconnect or when the workbench dies.


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
