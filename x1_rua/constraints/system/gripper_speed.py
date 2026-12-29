"""Limit only decreasing gripper position commands, in full strokes per second."""

import math
from dataclasses import dataclass

from ..base import Constraint


@dataclass(frozen=True)
class GripperCloseSpeed(Constraint):
    max_ratio_per_sec: float

    def __post_init__(self):
        if not math.isfinite(self.max_ratio_per_sec) or self.max_ratio_per_sec <= 0:
            raise ValueError("夹爪闭合速度应为有限正数")

    def gripper_target(self, arm, previous, target, elapsed_s):
        if target >= previous:
            return target
        return max(target, previous - self.max_ratio_per_sec * elapsed_s)
