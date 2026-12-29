"""Model-facing proxy for the shared ROS 2 station. Only plain data crosses RPC."""

from types import SimpleNamespace

import numpy as np

from ...robot.proxy import Robot as Base

VECTORS = ("center", "top", "bottom", "first_pickup_center", "last_pickup_center", "size", "velocity", "axis", "nearest")


def readable(name, value):
    """Positions and sizes come back as arrays, so they can be copied, added and scaled directly."""
    return np.array(value, float) if name in VECTORS and isinstance(value, (tuple, list)) else value


def vector(value):
    """Plain numbers for the call. Anything else goes through for the host to explain."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return [float(v) if isinstance(v, np.number) else v for v in value] if isinstance(value, (list, tuple)) else value


class TrackedObject:
    def __init__(self, call, item):
        self._call = call
        self._initial = item

    def _resolve(self):
        if "find_ticket" in self._initial:
            self._initial = self._call("find_result", (self._initial["find_ticket"],), {})
        return self._initial

    @property
    def id(self):
        return self._resolve()["id"]

    @property
    def label(self):
        return self._resolve()["label"]

    def _current(self):
        if self.id is None:
            return self._initial
        return self._call("tracked_object", (self.id,), {})

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in ("refreshed", "refresh_reason"):
            return self._resolve().get(name)
        item = self._current()
        if name == "reason" and not item.get("found") and self._initial.get("reason"):
            return self._initial["reason"]
        if name not in item:
            raise AttributeError(name)
        return readable(name, item[name])

    def __repr__(self):
        return str(self._current())


class MotionResult:
    """Read through to the task until the command has a terminal outcome."""

    def __init__(self, call, ticket, arm, submitted, dry_run, goal=None):
        self._call, self._ticket = call, ticket
        self.arm, self.submitted, self.dry_run = arm, submitted, dry_run
        if goal is not None:
            self.goal = goal
        self._final = None

    def _read(self):
        if self._final is not None:
            return self._final
        result = self._call("motion_status", (self._ticket,), {})
        if result["status"] != "running":
            self._final = result
        return result

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return readable(name, getattr(SimpleNamespace(**self._read()), name))

    def __repr__(self):
        return f"Motion({self.arm}, {self._read()})"


class Robot:
    __init__ = Base.__init__

    def find(self, target=None, *, prompt=None, at=None, box=None, refresh=False, wait=True):
        """Find by name with an English SAM3 prompt. Use wait=False for a batch, then wait() or read a field."""
        options = {"prompt": prompt, "at": at, "box": box, "wait": wait}
        if refresh:
            options["refresh"] = refresh
            if isinstance(target, TrackedObject):
                target = target.id
        return TrackedObject(self._call, self._call("find", (target,), options))

    def _key(self, target):
        """The object a name or a result of find stands for."""
        if isinstance(target, str):
            target = self.find(target)
        if not isinstance(target, TrackedObject):
            raise TypeError("物体用名称或 robot.find 的结果")
        if target.id is None:
            raise ValueError(f"未找到{target.label} {target._initial.get('reason') or ''}".strip())
        return target.id

    def grasp(self, target, arm=None, *, pitch=None, yaw=None, wait=True):
        """Grasp an object by name or by the result of find. The tool follows it and avoids obstacles.
        Without angles it chooses the direction. pitch=90 comes from straight above."""
        return self._result(self._call("grasp", (self._key(target), arm), {"pitch": pitch, "yaw": yaw, "wait": wait}))

    def goto(
        self,
        arm,
        target=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        point="grip",
        path="auto",
        gentle=False,
        contact=False,
        initial=False,
        dry_run=False,
        wait=True,
    ):
        """Move and turn one hand. Without a position it turns in place about `point`.
        `point` is the hand ('grip') or the 'center' or 'top' of what it holds. Angles are absolute.
        contact=True lowers the held object vertically, keeping the grip closed."""
        key = None
        if isinstance(target, (str, TrackedObject)):
            # Approach the object. The planner chooses how to hold it.
            key, target = self._key(target), None
        target, by = vector(target), vector(by)
        return self._result(
            self._call(
                "goto",
                (arm, target),
                dict(
                    by=by,
                    pitch=pitch,
                    yaw=yaw,
                    roll=roll,
                    point=point,
                    path=path,
                    gentle=gentle,
                    contact=contact,
                    initial=initial,
                    key=key,
                    dry_run=dry_run,
                    wait=wait,
                ),
            )
        )

    def __getattr__(self, name):
        if name in vars(SkillMethods):
            raise AttributeError("接口尚未开放，请先用原生工具 skill 读取相应手册")
        raise AttributeError(name)

    def gripper(self, arm, opening, *, wait=True):
        """Set the opening from 0 to 1. Closing on a tracked object binds it to the hand."""
        result = self._call("gripper", (arm, opening), {"wait": wait})
        return self._result(result) if isinstance(result, dict) else result

    def _result(self, result):
        if "ticket" in result:
            return MotionResult(self._call, **result)
        return SimpleNamespace(**{name: readable(name, value) for name, value in result.items()})


class SkillMethods:
    """Bound on Robot by the worker once the corresponding handbook is visible."""

    def pour(self, arm, into, *, seconds=None, ml=None, level=None):
        """Pour what the hand holds into another vessel, which the other hand holds or which stands on the table.
        By default, reverse at horizontal without a hold and retrace at the same speed. `level` is the share of the height to fill."""
        return self._result(self._call("pour", (arm, self._key(into)), {"seconds": seconds, "ml": ml, "level": level}))

    def shake(self, arm, name, *, wait=True):
        """Play a recorded motion with what the hand holds, from a place where there is room for it."""
        return self._result(self._call("shake", (arm, name), {"wait": wait}))
