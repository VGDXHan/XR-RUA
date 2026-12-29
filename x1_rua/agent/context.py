"""Freeze the exact multimodal input before starting a request."""

from dataclasses import dataclass, field
from time import monotonic_ns

from .. import rap
from ..config import CAMS
from ..l1.perception_log import log_cameras, log_scene_snapshot
from ..model import message
from ..session_state import Snapshot, exposure
from ..session_state import capture as capture_state
from ..words import same_name


@dataclass(frozen=True)
class DecisionInput:
    request: list
    block: str
    latest: dict | None
    tools: list
    version: str
    cameras: tuple
    sampled_ns: int
    scene_frame: object = None
    state_views: tuple = ()
    lost_targets: frozenset = frozenset()
    views: dict = field(default_factory=dict)
    view_stamps: dict = field(default_factory=dict)
    snapshot: object = None


def camera_parts(frames, lenses, sizes=None):
    images, cam_poses = [], []
    for name in lenses:
        frame = frames[name]
        if frame.pose is not None:
            position = rap._xyz(frame.pose[:3, 3])
            forward = rap._xyz(frame.pose[:3, 2])
            up = rap._xyz(-frame.pose[:3, 1])
            cam_poses.append(f"lift_link → {name}：位置={position} 视线={forward} 画面向上={up}")
        label, picture = message(
            "user", f"\n\n### 现场图像 · {name} · t={frame.stamp:.6f}s", [frame.rgb], image_sizes=sizes
        )["content"]
        images.extend([label, picture])
    return images, cam_poses


def live_observations(robot, task, state, scene, frames, missing, records, cam_poses):
    held = robot.live_scene.held.copy() if robot.live_scene else {}
    text = rap.observations(robot, state, scene, held, records, task=task, frames=frames,
                            missing=missing, cam_poses=cam_poses)
    queues = getattr(task, "queues", None)
    doing = [line() for line in list(getattr(queues, "doing", ()))]
    if doing:
        text += "\n\n### 还在做或排队\n" + "\n".join(doing)
    for path in robot.descents.copy().values():
        text += "\n" + path.observation()
    return text


class ContextBuilder:
    def __init__(self, robot, task, instruction, images, *, conversation=None, compress=None, log=None):
        self.conversation, self.compress, self.log = conversation, compress, log
        self.skill_files = []
        self.robot, self.task = robot, task
        self.instruction = instruction
        self.last_lost = frozenset()

    def build(self, latest, summary="", *, turn, variables, selected=None, in_flight=False, cancel=None):
        robot, task = self.robot, self.task
        started = monotonic_ns()
        timing = {"capture": 0.0, "observe": 0.0}
        selections = []
        sizes = None if getattr(robot.device, "simulated", False) else []
        origin = "scene"
        missing = []
        records = ""
        wanted = selected if selected is not None else ("head",)
        lenses = tuple(name for name in CAMS if name in wanted) or ("head",)
        source = robot.device.cameras
        capture = getattr(source, "decision_frame", None)
        frames = {}
        scene = tracked = preview = None
        snapshot = None
        if robot.live_scene:
            live = robot.live_scene
            with live.cv:
                try:
                    # Written ahead, the next block does not wait for a picture from after the motion.
                    tracked = live.frame if in_flight else live.fresh()
                except ValueError:
                    pass
                if tracked and (in_flight or tracked.received >= getattr(source, "after_motion", 0.0)):
                    scene, frames = tracked, live.camera_frames
                    if self.conversation and hasattr(live, "frame_masks"):
                        snapshot = capture_state(live, self.conversation.ids, frame=tracked)
                    if robot.perception is not None:
                        preview = live.preview

        if capture and not frames:
            from ..l1.tracking import Tracker, observe

            origin = "initial" if turn == 1 else "fallback" if robot.live_scene else "decision"
            start = monotonic_ns()
            frames, row = capture(robot.device.state, lenses)
            captured = monotonic_ns()
            timing["capture"] = (captured - start) / 1e6
            # The live tracker and single-frame SAM use the same inference lock.
            # During a late capture, supply current camera images and raw depth
            # only. A second segmentation would hold up the next live frame.
            raw_only = origin == "fallback" and sizes is not None and bool(getattr(robot.live_scene, "trackers", None))
            trackers = {} if raw_only else {label: Tracker(label) for label in task.targets}
            if raw_only:
                records += "\n跟踪刷新中，备用画面仅含原始观测。"
            if sizes is not None:
                for key, tracker in trackers.items():
                    # Retain only detached summaries until the decision's sample ID is known.
                    tracker.on_selection = lambda target=key, **data: selections.append({"target": target, **data})
                    tracker.preview_enabled = robot.perception is not None
            scene = observe(
                robot.plan.kin,
                frames["head"],
                row,
                trackers,
                {},
                robot.vision.segment,
                None,
                turn,
                stroke=getattr(robot.device, 'stroke', None),
            )
            if origin == "initial" and sizes is not None:
                # Hand off only image evidence. The live tracker must confirm it
                # against new RGB and fit the geometry on current depth.
                robot.vision.initial_tracks = {
                    same_name(t.label): (t.mask, t.gray, t.score, t.anchor)
                    for t in trackers.values() if t.mask is not None
                }
            timing["observe"] = (monotonic_ns() - captured) / 1e6
            if robot.perception is not None and not raw_only:
                robot.perception.submit(scene, frames["head"], trackers, origin, turn)
        elif not capture and (selected is not None or not self.conversation):
            origin = "legacy"
            start = monotonic_ns()
            frames = {name: source.frame(name, False) for name in lenses}
            timing["capture"] = (monotonic_ns() - start) / 1e6

        cameras = ()
        images = []
        cam_poses = []
        start = monotonic_ns()
        if frames:
            missing = [name for name in lenses if name not in frames]
            lenses = tuple(name for name in lenses if name in frames) or ("head",)
            images, cam_poses = camera_parts(frames, lenses, sizes)
        timing["projection"] = 0.
        timing["encode"] = (monotonic_ns() - start) / 1e6
        state_views = lenses if frames else ()
        state = robot.state()
        sampled = monotonic_ns()
        if snapshot is None and scene is not None and frames and self.conversation and hasattr(scene.world, "body_joints"):
            # A fallback image is evidence of this decision, not an empty tracker inventory.
            snapshot = Snapshot(exposure(scene, frames), {}, {}, {}, complete=False)
        if snapshot:
            for arm, status in state.arms.items():
                snapshot.observation["grippers"][arm].update(
                    {k: getattr(status, k, None) for k in ("width_m", "effort", "holding")})
        prompts = task.prompts
        chat = self.conversation
        lost = frozenset()
        summary = chat.context(station=True) if chat else ""
        block, user = self.station_input(state, scene, frames, missing, records, summary, turn,
                                         variables, latest, in_flight, cam_poses=cam_poses)
        if sizes:
            timing["total"] = (monotonic_ns() - started) / 1e6
            log_cameras(
                robot.emit, turn, sampled, frames, lenses, sizes, user["content"],
                source=origin, timing=timing, selections=selections,
            )
            if preview is not None and preview.scene is scene and "head" in lenses:
                log_scene_snapshot(robot.emit, turn, sampled, preview)
        user["content"].extend(images)
        if self.skill_files and not in_flight:
            user["content"].extend(self.skill_files)
        request = [message("system", prompts.system), user]
        if chat:
            while chat.budget(request, prompts.tools, self.compress, self.log, cancel=cancel, ahead=in_flight):
                updated = chat.context(station=True)
                for part in user["content"]:
                    if part.get("text") == "\n\n" + summary:
                        part["text"] = "\n\n" + updated
                        break
                summary = updated
        return DecisionInput(
            request,
            block,
            latest,
            prompts.tools,
            prompts.version,
            cameras,
            sampled,
            tracked,
            state_views,
            lost,
            dict(zip(state_views, images[1::2], strict=True)),
            {name: frames[name].stamp if name in frames else scene.stamp for name in state_views},
            snapshot,
        )

    def station_input(self, state, scene, frames, missing, records, summary, turn, variables, latest, in_flight, *, cam_poses=()):
        robot, task, chat = self.robot, self.task, self.conversation
        round_no = chat.turn_number(turn) if chat else turn
        doing = getattr(getattr(task, "queues", None), "doing", ())
        title = f"[Instruction · 第 {round_no} 轮" + (" · 运动中]" if in_flight or doing else "]")
        declarations = rap.declarations(task)
        parts = [{"type": "text", "text": title + "\n" + self.instruction}]
        if summary:
            parts.append({"type": "text", "text": "\n\n" + summary})
        parts.append({"type": "text", "text": "\n\n" + declarations})
        sections = [live_observations(robot, task, state, scene, frames, missing, records, cam_poses)]
        if chat:
            if not in_flight and (change := chat.measured_change(state, turn, monotonic_ns())):
                sections.append(change)
            if latest:
                notice = latest.get("notice", "")
                if in_flight:
                    notice = "\n".join(filter(None, (latest.get("code"), latest.get("execution"),
                                                      latest["content"][0]["text"], notice)))
                elif latest["role"] == "user":
                    notice = latest["content"][0]["text"] + notice
                if notice and notice not in "\n".join(sections):
                    sections.append("### 执行提示\n" + notice)
        parts.append({"type": "text", "text": "\n\n" + "\n\n".join(sections)})
        if not chat and latest:
            if latest.get("code"):
                parts.append({"type": "text", "text": "\n\n[Previous code]\n" + latest["code"]})
            if latest.get("execution"):
                parts.append({"type": "text", "text": "\n\n" + latest["execution"]})
            parts.append({"type": "text", "text": "\n\n[Latest observation]\n" + latest["content"][0]["text"]})
            parts.extend(latest["content"][1:])
        block = "".join(part.get("text", "") for part in parts[1:]).strip()
        return block, {"role": "user", "content": parts}
