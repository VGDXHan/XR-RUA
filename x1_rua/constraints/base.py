"""Stateless plugins. Each task owns its execution state."""


class Constraint:
    def check(self, action: str, *, state, completed: bool) -> str | None:
        """Return a feedback key to decline an action, or None to allow it."""
        return None

    def gripper_target(self, arm: str, previous: float, target: float, elapsed_s: float) -> float:
        """Return the next setpoint between the previous command and the requested target."""
        return target
