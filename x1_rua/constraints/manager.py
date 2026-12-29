"""Compose a session's plugins without changing the global configuration."""

from ..config import SYSTEM_CONSTRAINTS
from .base import Constraint


class ConstraintManager:
    def __init__(self, task: tuple[Constraint, ...] = ()):
        self.plugins = (*task, *SYSTEM_CONSTRAINTS)

    def check(self, action, *, state, completed=False):
        for plugin in self.plugins:
            reason = plugin.check(action, state=state, completed=completed)
            if reason is not None:
                return reason
        return None

    def gripper_target(self, arm, previous, target, elapsed_s):
        for plugin in self.plugins:
            step = plugin.gripper_target(arm, previous, target, elapsed_s)
            if not min(previous, target) <= step <= max(previous, target):
                raise RuntimeError(f"{type(plugin).__name__} 返回的夹爪目标无效")
            target = step
        return target
