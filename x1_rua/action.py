"""One originating action per dispatch, propagated across worker and ROS boundaries."""

from contextvars import ContextVar

monitor_scope = ContextVar("monitor_scope", default=None)
current = ContextVar("rua_action", default=None)


def origin_turn(robot):
    action = current.get()
    return action["turn"] if action else robot.records.turn


def finding(value):
    return {k: value[k] for k in ("id", "label", "found", "reason", "refreshed", "refresh_reason", "geometry_missing", "geometry_version") if value.get(k) is not None}
