"""One local bringup for the scripted MuJoCo graph or the LingBot-Depth node."""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def start(context):
    root = Path(os.environ["RUA_ROOT"])
    backend = LaunchConfiguration("backend").perform(context)
    if backend == "mujoco":
        cmd = [str(root / "sim.sh"), "--scripted", "--layout", LaunchConfiguration("layout").perform(context)]
    else:
        # Subscribes to /x1/head/exposure and publishes /x1/head/depth. Opens no device.
        cmd = [
            str(root / ".venv/bin/python"), "-B", "-m", "x1_rua.ros2.depth_node",
            "--ros-args", "-r", "__ns:=/x1",
        ]
    return [ExecuteProcess(cmd=cmd, cwd=str(root), output="screen")]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("backend", default_value="mujoco", choices=["mujoco", "depth"]),
            DeclareLaunchArgument("layout", default_value="default"),
            OpaqueFunction(function=start),
        ]
    )
