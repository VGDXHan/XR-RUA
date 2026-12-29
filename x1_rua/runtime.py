"""Compatibility entry points used by the workbench and simulator."""

from contextlib import suppress

from .agent.runner import Runner
from .agent.session import Session
from .config import ROOT
from .l1.services import VisionServices
from .model import ChatModel, configured_key, selected_model
from .tasks.catalog import TASKS


class Engines:
    """Reusable workbench configuration. A session captures its model at startup."""

    def __init__(self, *, policy=None, vision=None):
        self.policy = policy
        self.model_name = None
        vision = vision or VisionServices()
        self.segment = vision.segment
        self.dense = getattr(vision, "dense", None)

    def configure(self, key, *, model=None):
        self.model_name = model or selected_model()
        self.policy = None
        if key.strip():
            self.policy = ChatModel(key, model=self.model_name)

    def require_monitor(self):
        name = selected_model("RUA_MONITOR_MODEL")
        if name == self.model_name:
            return self.require_policy()
        return ChatModel(configured_key(name), model=name)

    def require_policy(self):
        if self.policy is None and self.model_name is None:
            self.configure(configured_key())
        if self.policy is None:
            raise RuntimeError(f"请先配置 {self.model_name} 的 API Key。")
        return self.policy


def run_session(
    device,
    instruction,
    cancel,
    engines,
    notify,
    show,
    *,
    max_turns=None,
    state_file=None,
    draw_scene=None,
    draw_perception=None,
    on_session=None,
    task_factory=None,
    task_name="cocktail",
    log_root=None,
    inbox=None,
    conversation=None,
):
    if device is None or not device.live:
        raise ValueError("请先连接 X1 机器人")
    from .l0.device import X1
    if isinstance(device, X1) and not getattr(device.graph,"world_model",None):
        raise RuntimeError("X1 任务需要完整的 ROS 2 感知与规划节点，请重新连接工作台")
    spec = TASKS[task_name]
    get_model = getattr(engines, "require_policy", None)
    model = get_model() if get_model else None
    session = Session(
        device,
        instruction,
        cancel,
        engines,
        notify,
        show,
        task_factory=task_factory or spec.factory,
        spec=spec,
        log_root=log_root or ROOT / "logs",
        state_file=state_file,
        draw_scene=draw_scene,
        draw_perception=draw_perception,
        model=model,
        inbox=inbox,
        conversation=conversation,
    )
    chat = session.conversation
    if chat is not None:
        session.task_no = chat.start_task(session.directory, instruction)
    with session.events as events:
        if on_session is not None:
            with suppress(Exception):
                on_session(session.directory)
        events.emit(
            "start",
            task=spec.name,
            conversation=chat.id if chat else None, task_no=session.task_no,
            backend="mujoco" if getattr(device, "simulated", False) else "x1",
            limit=max_turns or 48,
        )
        try:
            result = Runner().run(session, max_turns or 48)
        except Exception as exc:
            session.end_task(str(exc), "error")
            events.emit(
                "stop", turn=session.turn, reason="error", error=type(exc).__name__
            )
            raise
        else:
            session.end_task(result.summary, result.stop_reason)
        finally:
            if chat is not None and conversation is None:
                chat.close()
        events.emit(
            "stop",
            turn=result.turns,
            reason=result.stop_reason,
            verdict=result.verdict,
            evidence=result.evidence,
        )
    if events.incomplete:
        notify("本次任务的时间线不完整")
    return result


def run(*args, **kwargs):
    return run_session(*args, **kwargs).summary
