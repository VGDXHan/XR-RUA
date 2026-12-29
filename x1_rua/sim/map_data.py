"""Sparse head RGB-D snapshots and arm targets for the read-only Qt map."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from ..config import ARMS, CAMS, HZ, ROOT
from ..l1.tracking import Tracker, observe

INTERVAL = HZ // 4


def save_cameras(env, directory, frame_index, *, frames=None):
    """One atomically published JPEG, all three cameras from the same replica tick."""
    folder = directory / "cameras"
    if folder.is_symlink():
        raise ValueError("相机目录不能是软链接")
    folder.mkdir(exist_ok=True, mode=0o700)
    rgb = np.concatenate(
        [frames[cam].rgb if frames else env.render(cam, 640, 360) for cam in CAMS], axis=1
    )
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        try:
            Image.fromarray(rgb).save(stream, format="JPEG", quality=86)
            stream.flush()
            temp.replace(folder / f"{frame_index:08d}.jpg")
        finally:
            temp.unlink(missing_ok=True)


def capture(env, directory, frame_index, plans, *, replay=False):
    """All camera buffers, robot state and plan references come from one replica."""
    frame = env.frame("head")
    h, w = frame.rgb.shape[:2]
    bodies = env.body_ids("head", w, h)
    targets = {"shaker": "雪克壶", "cup": "透明塑料杯"}
    masks = {name: bodies == env.model.body(name).id for name in targets}

    def segment(_rgb, query, *_args):
        name = "cup" if "cup" in query else "shaker"
        return [(masks[name], 1.0)] if masks[name].any() else []

    row = env.state()
    scene = observe(
        env.robot.plan.kin,
        frame,
        row,
        {k: Tracker(label) for k, label in targets.items()},
        {},
        segment,
        None,
        frame_index,
        stroke=env.stroke,
    )
    save_scene(scene, directory, frame_index, plans, replay=replay)


def save_scene(scene, directory, frame_index, plans, *, replay=False):
    fields = {
        "frame": frame_index,
        "state": scene.row,
        "scene_seq": scene.seq,
        "stamp": scene.stamp,
        "replay": replay,
        "points": scene.xyz[::3].astype(np.float32),
        "colors": scene.colors[::3],
    }
    if scene.world.table:
        table = scene.world.table
        fields["table"] = np.r_[table.center[0], table.half * 2]
    for name, item in scene.items.items():
        key = {"雪克壶": "shaker", "透明塑料杯": "cup"}.get(item["label"], name)
        if item["visible"] or item.get("attached") or item.get("remembered"):
            fields[key] = np.r_[item["center"], item["size"]]
        if not replay:
            source = "attached" if item.get("attached") else item.get("source", "head" if item["visible"] else "lost")
            fields[f"{key}_source"] = source
            fields[f"{key}_sources"] = ",".join(item.get("sources", ()))
            if item.get("remembered"):
                box = next(b for b in scene.world.objects if b.name == name)
                fields[f"{key}_obstacle"] = box.half * 2
    for arm, (key, local, _) in scene.world.held.items():
        label = scene.items[key]["label"]
        name = {"雪克壶": "shaker", "透明塑料杯": "cup"}[label]
        fields[f"{name}_arm"] = arm
        fields[f"{name}_local"] = local
    for side, path in plans.items():
        fields[side] = np.asarray(path, dtype=np.float32)

    folder = directory / "map"
    if folder.is_symlink():
        raise ValueError("地图目录不能是软链接")
    folder.mkdir(exist_ok=True, mode=0o700)
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez_compressed(stream, **fields)
            stream.flush()
            temp.replace(folder / f"{frame_index:08d}.npz")
        finally:
            temp.unlink(missing_ok=True)


def rebuild(directory):
    """Re-render old trajectories locally. Historical commands are not proposed paths."""
    from .env import CocktailEnv
    from .replay import set_frame
    from .workbench import read_json

    directory = directory.resolve()
    source = directory / "trajectory.npz"
    if not directory.is_relative_to(ROOT) or source.is_symlink():
        raise ValueError("仅支持项目内仿真轨迹")
    folder = directory / "map"
    if folder.is_symlink():
        raise ValueError("地图目录不能是软链接")
    folder.mkdir(mode=0o700, exist_ok=True)
    marker = folder / ".rebuilding"
    if marker.is_symlink():
        raise ValueError("地图标记不能是软链接")
    marker.touch()
    report = read_json(directory / "report.json")
    with np.load(source, allow_pickle=False) as raw:
        data = {name: raw[name] for name in ("qpos", "command", "released")}
    count = len(data["command"])
    from .layouts import recorded_layout

    with CocktailEnv(
        shake_forward_mm=report["shake_forward_mm"],
        layout=recorded_layout(report, directory),
        obstacle_style=report.get("obstacle_style", "boxes"),
    ) as env:
        camera_dir = directory / "cameras"
        if camera_dir.is_symlink():
            raise ValueError("相机目录不能是软链接")
        rebuild_cameras = not any(camera_dir.glob("*.jpg")) or (camera_dir / ".rebuilding").exists()
        if rebuild_cameras:
            camera_dir.mkdir(mode=0o700, exist_ok=True)
            if (camera_dir / ".rebuilding").is_symlink():
                raise ValueError("重建标记不能是软链接")
            (camera_dir / ".rebuilding").touch()
        for i in range(0, count, INTERVAL):
            need_map = not (folder / f"{i:08d}.npz").exists()
            need_cameras = rebuild_cameras and not (camera_dir / f"{i:08d}.jpg").exists()
            if not (need_map or need_cameras):
                continue
            set_frame(env, data, i)
            if need_cameras:
                save_cameras(env, directory, i)
            if not need_map:
                continue
            paths = {
                side: data["command"][max(0, i - HZ) : i + 3 * HZ, j * 7 : j * 7 + 6]
                for j, side in enumerate(ARMS)
            }
            capture(env, directory, i, paths, replay=True)
    if rebuild_cameras:
        (camera_dir / ".rebuilding").unlink(missing_ok=True)
    marker.unlink(missing_ok=True)
    print(f"已从 {count} 帧轨迹重建感知与指令地图")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    rebuild(parser.parse_args().directory)
