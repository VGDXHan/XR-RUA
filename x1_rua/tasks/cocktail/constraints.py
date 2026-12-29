"""Rules local to the recorded cocktail shake."""

from dataclasses import dataclass

from ...config import ARMS
from ...constraints.base import Constraint


class ShakeOnce(Constraint):
    def check(self, action, *, state, completed):
        if action == "task.shake" and completed:
            return "duplicate"


@dataclass(frozen=True)
class ShakeReadiness(Constraint):
    max_opening: float
    arms: tuple = ARMS  # hands that hold something during the stroke

    def __post_init__(self):
        if not 0 < self.max_opening <= 1:
            raise ValueError("摇酒前夹爪开度阈值应在 (0, 1] 范围内")

    def check(self, action, *, state, completed):
        if action == "task.shake" and not all(0 <= state[s].gripper < self.max_opening for s in self.arms):
            return "not_ready"
