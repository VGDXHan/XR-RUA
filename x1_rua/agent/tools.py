"""Session capability list. Resolve every RPC, including calls inside loops."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType

from rua_harness.kernel.host import CallFailed


class Effect(StrEnum):
    OBSERVE = "observe"
    TRIAL = "trial"
    SESSION = "session"
    MOTION = "motion"
    WAIT = "wait"


READ_ONLY = frozenset(
    {
        "state",
        "look",
        "image",
        "camera",
        "find",
        "measure",
        "things",
        "to_world",
        "to_pixel",
    }
)
SIM_ONLY = frozenset({"task.parallel", "task.status", "task.join"})
MOVING_METHODS = frozenset({"execute"})  # of the objects a tool returns
SCENE_OPS = {
    None: Effect.SESSION,
    "track": Effect.SESSION,
    "plan": Effect.SESSION,
    "attach": Effect.SESSION,
    "detach": Effect.SESSION,
    "stop": Effect.SESSION,
    "close": Effect.SESSION,
    "snapshot": Effect.OBSERVE,
    "execute": Effect.MOTION,
    "pair": Effect.TRIAL,
}


@dataclass(frozen=True)
class ToolSpec:
    handler: Callable
    effect: Effect
    skill: str | None = None


class ToolRegistry:
    def __init__(self, robot):
        self.simulated = getattr(robot.device, "simulated", False)
        self._tools = {}
        self._active_skills = frozenset()
        self._frozen = False
        for name in READ_ONLY:
            owner = robot if name == "state" else robot.vision
            self.register(
                name,
                getattr(owner, name),
                Effect.OBSERVE,
            )
        self.register("task", robot.task, Effect.OBSERVE)
        self.register("scene", robot.scene, Effect.SESSION)
        self.register("wait", robot.wait, Effect.WAIT)
        for name in ("goto", "gripper"):
            self.register(name, getattr(robot, name), Effect.MOTION)

    def register(self, name, handler, effect, *, skill=None):
        if self._frozen or name in self._tools:
            raise ValueError(f"工具重复或会话已启动 {name}")
        if name in SIM_ONLY and not self.simulated:
            raise ValueError(f"仅限仿真 {name}")
        self._tools[name] = ToolSpec(handler, effect, skill)

    def activate(self, skills):
        """Return only newly visible methods. The frozen task allowlist never grows."""
        added = set(skills) - self._active_skills
        self._active_skills |= added
        return tuple(name for name, spec in self._tools.items() if spec.skill in added)

    def bind(self, name, handler):
        if self._frozen:
            raise ValueError("工具表已冻结")
        self._tools[name] = replace(self._tools[name], handler=handler)

    def freeze(self, allowed=None):
        if allowed is not None:
            missing = allowed - self._tools.keys()
            if missing:
                raise ValueError(f"任务缺少工具 {sorted(missing)}")
            self._tools = {k: self._tools[k] for k in allowed}
        self._tools = MappingProxyType(self._tools)
        self._frozen = True

    def __iter__(self):
        return iter(self._tools)

    def __getitem__(self, name):
        return self._tools[name].handler

    def skill_methods(self, names):
        """Only the methods already included in the frozen task allowlist can be disclosed."""
        return [(spec.skill, name) for name, spec in self._tools.items() if spec.skill in names]

    def motions(self):
        """Method names that move the robot, for reading code before it runs."""
        moving = {name.split(".")[-1] for name, spec in self._tools.items() if spec.effect == Effect.MOTION}
        return MOVING_METHODS | moving

    def resolve(self, name, args, kwargs):
        spec = self._tools.get(name)
        if spec is None:
            raise CallFailed("NotExecuted", f"No such bimanual tool: {name}")
        if spec.skill and spec.skill not in self._active_skills:
            raise CallFailed("NotExecuted", f"接口尚未开放，请先用原生工具 skill 读取 {spec.skill}")
        if name == "goto" and kwargs.get("dry_run") is True:
            return replace(spec, effect=Effect.TRIAL)
        if name == "task.tilt" and kwargs.get("dry_run", True) is True:
            return replace(spec, effect=Effect.TRIAL)
        if name == "scene":
            op = args[1] if len(args) > 1 else kwargs.get("op")
            if op not in SCENE_OPS:
                raise CallFailed("NotExecuted", "未知场景操作")
            effect = SCENE_OPS[op]
            if op == "pair" and kwargs.get("dry_run") is False:
                effect = Effect.MOTION
            return replace(spec, effect=effect)
        return spec
