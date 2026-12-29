import os
from pathlib import Path

from .constraints.system.gripper_speed import GripperCloseSpeed

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INSTRUCTION = "观察桌面并描述物体，不要移动"
ASSETS = ROOT / "assets"
DESCRIPTION = ROOT / ".cache/moveit/model/share/x1_description"
ROBOT_URDF = DESCRIPTION / "x1.urdf"
CHECKPOINTS = Path(
    os.getenv("RUA_WEIGHTS", ROOT / "weights")
)
SSH_HOST = os.getenv("RUA_SSH", "robot.invalid")
SDK_CONTAINER = os.getenv("RUA_SDK_CONTAINER", "ex001-sdk_server-1")
SDK_ADDR = os.getenv("RUA_SDK", "robot.invalid:50051")
CAMS = ("head", "left_wrist", "right_wrist")
ARMS = ("left", "right")
HZ = 50
HISTORY_COMPRESSION = False
GRIPPER_FULL_OPEN = 1.53  # X1 SDK / ROS position at opening ratio 1.
SYSTEM_CONSTRAINTS = (GripperCloseSpeed(max_ratio_per_sec=1.875),)
LIFT_REFERENCE_M = 0.304
DEPTH_MODEL = Path(
    os.getenv(
        "RUA_DEPTH_MODEL", ROOT / "weights/lingbot-depth/model.pt"
    )
)
