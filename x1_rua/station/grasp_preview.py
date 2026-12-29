"""Read-only X1 grasp diagnostic. No agent, task binding, execution endpoint or control session."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic

import numpy as np

from ..config import ARMS, HZ, ROOT
from ..constraints.manager import ConstraintManager
from ..l0 import aperture
from ..l0.motion import GraspCollision
from ..l0.planner import Planner
from .coordinator import GRIP_TICKS
from .motion import OPEN_RATIO
from .planning import StationPlanner


def _snapshot(folder, frame):
    """Store the measured pose and the geometry used for planning. Replay needs no ROS or device."""
    boxes = [b for b in (frame.world.table, *frame.world.objects, *frame.world.fixtures) if b is not None]
    np.savez_compressed(
        folder / "scene.npz",
        row=frame.row,
        stroke=json.dumps(frame.world.stroke),
        models=json.dumps({k: asdict(model) for k, model in frame.world.models.items()}, default=lambda v: v.tolist()),
        body_names=np.asarray(list(frame.world.body_joints), dtype=str),
        body_positions=np.asarray(list(frame.world.body_joints.values()), dtype=float),
        xyz=frame.xyz,
        colors=frame.colors,
        names=[b.name for b in boxes],
        centers=[b.center for b in boxes],
        axes=[b.axes for b in boxes],
        half=[b.half for b in boxes],
        cylinder=[b.cylinder for b in boxes],
        table=frame.world.table is not None,
        objects=len(frame.world.objects),
    )


def plan(frame, targets, client, stop):
    # Model the same open-before-approach decision as Motion._grasp. Keep feedback immutable.
    row = frame.row.copy()
    opening = {}
    for arm in targets:
        j = 7 * ARMS.index(arm) + 6
        if row[j] < OPEN_RATIO:
            opening[arm] = 1.0
            row[j] = opening[arm]
    kin = Planner()
    limits = ConstraintManager()

    def solve(arm):
        key = targets[arm]
        j = 7 * ARMS.index(arm)
        start_row = row.copy()
        command = opening.get(arm)
        info = {"target": key}

        def search():
            info["modeled_gap_mm"] = 1000 * aperture.width(start_row[j + 6])
            goal = StationPlanner.goal(frame, key, arm, row=start_row)
            return client.plan(start_row, frame.world, {arm: goal}, cancelled=stop.is_set, label=str(frame.seq))

        start = monotonic()
        try:
            try:
                route = search()
            except GraspCollision:
                command = StationPlanner.narrow_opening(frame, key, start_row[j + 6])
                if command is None:
                    raise
                start_row[j + 6] = aperture.planned_ratio(command)
                route = search()
        except ValueError as exc:
            hit = getattr(exc, "check", None)
            if hit is not None and hit.point is not None:
                info["rejected_sample"] = {"sample": hit.sample, "point_m": hit.point, "pair": hit.pair}
            info.update(error=str(exc), planning_s=monotonic() - start)
            return info, None
        ratio = start_row[j + 6]
        q = route.rows[arm]
        info["grasps"] = route.grasps[arm]
        tcp = kin.fk(arm, q[-1])
        width = route.grasps[arm][0]["width"]
        close = aperture.grip_command(width)
        info.update(
            planning_s=monotonic() - start,
            path_samples=len(q),
            approach_s=(len(q) - 1) / HZ,
            tcp_m=tcp[:3, 3].tolist(),
            rotation=tcp[:3, :3].tolist(),
            width_mm=1000 * width,
            close_command=close,
            clearance_mm=route.clearance * 1000,
            closest=route.nearest,
            contact=route.contact,
        )
        # Include the measured initial pose, a modeled opening, approach and constrained closing.
        # The two gripper intervals use the station's feedback time allowance, not measured timing.
        wide = GRIP_TICKS if arm in opening else 0
        pre = wide + (GRIP_TICKS if command is not None and command < 1 else 0)
        track = np.tile(frame.row[j : j + 7], (pre + len(q) + GRIP_TICKS, 1))
        track[:wide, 6] = np.linspace(frame.row[j + 6], row[j + 6], wide, endpoint=False)
        track[wide:pre, 6] = np.linspace(row[j + 6], ratio, pre - wide, endpoint=False)
        track[pre : pre + len(q), :6] = q
        track[pre : pre + len(q), 6] = ratio
        track[pre + len(q) :, :6] = q[-1]
        previous = command if command is not None else ratio
        for i in range(pre + len(q), len(track)):
            previous = limits.gripper_target(arm, previous, close, 1 / HZ)
            track[i, 6] = aperture.planned_ratio(previous)
        info.update(start=pre, arrival=pre + len(q) - 1, end=len(track) - 1)
        return info, track

    arms, tracks = {}, {}
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        for arm, (info, track) in zip(targets, pool.map(solve, targets), strict=True):
            arms[arm] = info
            if track is not None:
                tracks[arm] = track
    result = {"arms": arms, "coordination": "no_path", "hz": HZ}
    paired = np.tile(frame.row, (max((len(t) for t in tracks.values()), default=1), 1))
    for arm, track in tracks.items():
        j = 7 * ARMS.index(arm)
        paired[: len(track), j : j + 7] = track
        paired[len(track) :, j : j + 7] = track[-1]
    if tracks:
        try:
            client.coordinate(frame.row, frame.world, paired, stop.is_set)
            result["coordination"] = "passed" if len(tracks) == len(targets) else "partial"
        except ValueError as exc:
            result.update(coordination="blocked", reason=str(exc))
        # Preview the whole grasp (including modeled finger motion), not just
        # the open-hand approach. Inspect the 20 ms ticks and their midpoints.
        samples = np.empty((2 * len(paired) - 1, paired.shape[1]))
        samples[::2] = paired
        samples[1::2] = (paired[:-1] + paired[1:]) / 2
        check = client.check_paired(
            frame.row, frame.world, samples, {a: targets[a] for a in tracks}, stop.is_set
        )
        result["environment"] = {"passed": check.ok, "samples": len(samples), "hz": 2 * HZ}
        if not check.ok:
            result["environment"].update(
                reason=check.reason, sample=check.sample, pair=check.pair, point_m=check.point
            )
            result["reason"] = check.reason
            if check.point is not None and check.arm in arms:
                arms[check.arm]["witness"] = {
                    "tick": round(check.sample / 2),
                    "time_s": check.sample / (2 * HZ),
                    "point_m": check.point,
                    "pair": check.pair,
                    "depth_mm": -1000 * check.clearance,
                }
    return result, paired


def capture(folder, labels, prompts):
    from ..l0.device import X1
    from ..l0.robot_scripts.sdk_task_state import wait_sdk_idle
    from ..l1.robot import Robot
    from ..ros2.runtime import station_graph
    from .scene import StationScene

    stop = Event()
    report = {"mode": "plan_only", "labels": labels, "checker": "MoveIt 2"}
    try:
        with closing(X1(cancel=stop)) as device:
            report["sdk_before"] = wait_sdk_idle(device.feedback.read_sdk_task, timeout=3)
            report["before"] = device.state().tolist()
            try:
                with station_graph(device, folder, stop.is_set) as graph:
                    device.cameras.frame("head")
                    robot = Robot(device, "", stop, graph.sam3, print, lambda *_: None)
                    with closing(StationScene(robot, 1)) as scene:
                        scene.current()
                        targets = {}
                        for arm, label in labels.items():
                            obj = scene.find(label, prompt=prompts[arm])
                            if not obj["found"]:
                                raise ValueError(f"{label} · {obj['reason']}")
                            targets[arm] = obj["id"]
                        frame = scene.current(after=monotonic())
                        if frame.raw.depth_source != "lingbot":
                            raise ValueError("需要同帧 LingBot-Depth 观测")
                        report.update(
                            seq=frame.seq,
                            stamp=frame.stamp,
                            depth=frame.raw.depth_source,
                            items={
                                k: {
                                    n: v.get(n)
                                    for n in ("label", "center", "size", "visible", "shape", "wall_height")
                                }
                                for k, v in frame.items.items()
                            },
                        )
                        print("Captured", report["items"], flush=True)
                        result, paired = plan(frame, targets, graph.planner, stop)
                        report.update(result)
                        _snapshot(folder, frame)
                        np.save(folder / "preview.npy", paired)
            finally:
                report.update(
                    after=device.state().tolist(),
                    sdk_after=wait_sdk_idle(device.feedback.read_sdk_task, timeout=3),
                    no_control=device.lock is None and device.robot is None,
                )
    finally:
        stop.set()
        (folder / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=lambda v: v.tolist()) + "\n"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2, default=lambda v: v.tolist()), flush=True)


def _model(record):
    """Restore the original local sections, poses and evidence without fitting again."""
    from ..l1.object_geometry import ObjectGeometry, Primitive, Section
    from ..l1.object_model import Identity, LocalFeature, ObjectModel, ObjectPose

    geometry, pose = record["geometry"], record["pose"]
    geometry["parts"] = tuple(
        Primitive(p["shape"], tuple(p["center"]), tuple(p["size"]), tuple(map(tuple, p["rotation"])))
        for p in geometry["parts"]
    )
    geometry["sections"] = tuple(Section(**(s | {"center_xy": tuple(s["center_xy"])})) for s in geometry["sections"])
    geometry["grasp_bands"] = tuple(map(tuple, geometry["grasp_bands"]))
    for key in ("missing", "size"):
        geometry[key] = tuple(geometry[key])
    pose.update(transform=np.array(pose["transform"]), velocity=tuple(pose["velocity"]),
                observed_axes=tuple(pose["observed_axes"]))
    record.update(identity=Identity(**record["identity"]), geometry=ObjectGeometry(**geometry), pose=ObjectPose(**pose),
                  center_offset=tuple(record["center_offset"]),
                  measured_surface=np.array(record["measured_surface"], np.float32).reshape(-1, 3),
                  features=tuple(LocalFeature(**(f | {"xyz": tuple(f["xyz"])})) for f in record["features"]))
    return ObjectModel(**record)


def load(folder):
    """Recover the captured scene in lift_link, without starting sensor or planning processes."""
    from scipy.spatial import cKDTree

    from ..l0.geometry import Box, World
    from ..l1.tracking import SceneFrame

    info = json.loads((folder / "report.json").read_text())
    with np.load(folder / "scene.npz", allow_pickle=False) as data:
        boxes = [
            Box(str(n), c, r, h, cylinder=bool(cy))
            for n, c, r, h, cy in zip(
                *(data[k] for k in ("names", "centers", "axes", "half", "cylinder")), strict=True
            )
        ]
        table = boxes.pop(0) if data["table"] else None
        n = int(data["objects"])
        models = {k: _model(v) for k, v in json.loads(data["models"].item()).items()} if "models" in data else {}
        items = {k: v.copy() for k, v in info["items"].items()}
        for key, model in models.items():
            items[key].update(model=model, geometry=model.geometry, payload_size=model.geometry.size)
        world = World(
            table,
            tuple(boxes[:n]),
            cKDTree(np.empty((0, 3))),
            {},
            refine_mesh=True,
            models=models,
            stroke=json.loads(data["stroke"].item()) if "stroke" in data else None,
            fixtures=tuple(boxes[n:]),
            body_joints=dict(zip(data["body_names"].tolist(), data["body_positions"].tolist()))
            if "body_names" in data else {},
        )
        frame = SceneFrame(
            info["seq"], 0.0, info["stamp"], data["row"], data["xyz"], data["colors"], items, world, models=models
        )
    return frame, np.load(folder / "preview.npy", allow_pickle=False), info


def main():
    parser = argparse.ArgumentParser(description="X1 抓取规划预览，只读采集或打开本地记录")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replan", type=Path, metavar="记录目录", help="用原始真机快照重新规划，不连接设备")
    parser.add_argument("--left", metavar="物体")
    parser.add_argument("--right", metavar="物体")
    for arm in ARMS:
        parser.add_argument(f"--{arm}-prompt", metavar="英文外观词")
    mode.add_argument("--replay", type=Path, metavar="记录目录", help="仅查看已保存的轨迹，不连接设备")
    parser.add_argument("--export", action="store_true", help="导出场景图和视频，完成后退出")
    args = parser.parse_args()
    if args.replay is not None:
        folder = args.replay.resolve()
    elif args.replan is not None:
        from ..ros2.runtime import session

        source = args.replan.resolve()
        frame, _, recorded = load(source)
        if recorded["depth"] != "lingbot":
            parser.error("重算需使用 LingBot-Depth 真机快照")
        folder = Path(
            tempfile.mkdtemp(prefix=datetime.now().strftime("moveit-grasp-%Y%m%d-%H%M%S-"), dir=ROOT / "logs")
        )
        print(folder, flush=True)
        report = {k: recorded[k] for k in ("labels", "seq", "stamp", "depth", "items")}
        targets = {arm: detail["target"] for arm, detail in recorded["arms"].items()}
        with session(folder) as graph:
            result, paired = plan(frame, targets, graph.planner, Event())
        report.update(
            result, mode="snapshot_plan_only", source=str(source), checker="MoveIt 2", no_control=True
        )
        _snapshot(folder, frame)
        np.save(folder / "preview.npy", paired)
        (folder / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        labels = {a: getattr(args, a) for a in ARMS if getattr(args, a)}
        if not labels:
            parser.error("请用 --left / --right 指定目标，或用 --replay 打开本地记录")
        folder = Path(
            tempfile.mkdtemp(
                prefix=datetime.now().strftime("readonly-grasp-x1-%Y%m%d-%H%M%S-"), dir=ROOT / "logs"
            )
        )
        print(folder, flush=True)
        prompts = {arm: getattr(args, arm + "_prompt") for arm in labels}
        if not all(prompts.values()):
            parser.error("采集时请为各目标提供 --left-prompt 或 --right-prompt")
        capture(folder, labels, prompts)
    if args.export and not folder.is_relative_to((ROOT / "logs").resolve()):
        parser.error("导出目录须在 RUA 的 logs 内")
    from ..grasp_view import show

    show(folder, *load(folder), export=args.export)


if __name__ == "__main__":
    main()
