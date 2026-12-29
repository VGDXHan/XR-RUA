"""Read-only review of a selected session against one new, numbered head exposure."""

import json
from collections import Counter
from time import monotonic, time

import cv2
import numpy as np
from PIL import Image

from .config import CAMS
from .identify import SAME_OUTLINE, Identifier, numbered, pooled
from .l0.device import checkpoint
from .l1.robot import Robot
from .l1.tracking import mask_iou
from .model import message
from .prompts import read
from .recovery import basis, rebase
from .session_state import encode
from .skills import references
from .station.scene import StationScene
from .words import same_name


def matches(reply, objects, count):
    """Only a unique selection from this exposure can establish correspondence."""
    result = json.loads(reply)
    if not isinstance(result, dict):
        raise TypeError("目标复核没有返回编号对应关系")
    valid = {
        key: picks
        for key, picks in result.items()
        if key in objects
        and isinstance(picks, list)
        and picks
        and all(type(i) is int and 1 <= i <= count for i in picks)
    }
    used = Counter(i for picks in valid.values() for i in picks)
    return {
        key: picks for key, picks in valid.items() if all(used[i] == 1 for i in picks)
    }


def review(
    folder, old, objects, current, wrists, segment, model, cancel, recent, state
):
    candidates = {}
    for obj in objects.values():
        query = obj["query"]
        if query and query not in candidates:
            checkpoint(cancel)
            candidates[query] = segment(current, query, None, None, None)
    found = pooled(candidates)
    labels, masks = [], []
    for key in objects:
        path = folder / "masks" / (key + ".png")
        if path.is_file():
            with Image.open(path) as image:
                masks.append(np.asarray(image) > 0)
            labels.append(key)
    photos = []
    names = []
    for cam in CAMS:
        path = folder / "images" / (cam + ".jpg")
        if path.is_file():
            with Image.open(path) as image:
                photos.append(np.asarray(image.convert("RGB")))
            names.append(cam)
    if masks:
        photos.append(numbered(photos[0], masks))
    text = json.dumps(
        {
            "上次现场": old,
            "历史目标": objects,
            "历史相机": names,
            "历史轮廓编号顺序": labels,
            "最近执行记录": recent,
        },
        ensure_ascii=False,
        default=encode,
    )
    previous = message("user", text, photos)
    now = message(
        "user",
        "当前实测：" + str(state) + "\n当前头图及当前候选编号图。只选当前编号。",
        [current, numbered(current, [m for m, _ in found])],
    )
    previous["content"].extend(now["content"])
    for cam, image in wrists.items():
        previous["content"].extend(message("user", f"当前 {cam}", [image])["content"])
    reply = model.answer(
        [message("system", read("runtime/restore.txt")), previous], cancel, timeout=30
    )
    checkpoint(cancel)
    return found, matches(reply or "{}", objects, len(found))


def associate(scene, ids, objects, found, selected, rgb, record):
    """Seed with current masks only. The tracker must publish a fresh 3-D measurement."""
    confirmed = {}
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for token, picks in selected.items():
        checkpoint(scene.robot.cancel)
        obj = objects[token]
        label = obj["label"]
        mask = np.any([found[i - 1][0] for i in picks], axis=0)
        score = max(found[i - 1][1] for i in picks)
        # A verified physical grasp always wins over a historical object.
        arm = obj.get("attached")
        if arm and arm in scene.held:
            key = scene.held[arm][0]
            if same_name(scene.trackers[key].label) != same_name(label):
                continue
        else:
            with scene.cv:
                existing = next(
                    (
                        k
                        for k, t in scene.trackers.items()
                        if same_name(t.label) == same_name(label)
                    ),
                    None,
                )
                if existing:
                    live = scene.measured_masks.get(existing)
                    if live is None or mask_iou(mask, live) < SAME_OUTLINE:
                        continue
            if existing:
                key = existing
            else:
                key = scene.rpc(
                    scene.generation,
                    "track",
                    label=label,
                    query=obj["query"],
                    seen=(mask, score, gray),
                )
                result = scene._measured(key, label)
                if not result["found"] or result["id"] != key:
                    continue
            current = scene.current()
            fresh = current.items.get(key, {})
            if not StationScene._independent(fresh) or fresh.get("center") is None:
                continue
            if record and obj.get("bases") and key not in scene.homes:
                origin = basis(current, scene.robot.plan.kin, record.workspace)
                first, last = obj["bases"]
                with scene.cv:
                    scene.homes[key] = rebase(
                        obj.get("first_pickup_center"), first, origin
                    )
                    scene.last_homes[key] = rebase(
                        obj.get("last_pickup_center"), last, origin
                    )
                    scene.home_bases[key] = origin, origin
                    scene.relation_version += 1
                    scene.cv.notify_all()
        if key not in confirmed.values():
            ids.bind(key, token)
            confirmed[token] = key
    return confirmed


def restore_session(chat, device, model, cancel, notify):
    """No SDK begin/activate, task kernel, action client binding or ordinary decision turn."""
    started = monotonic()
    chat.store.flush()
    folder = chat.path / "snapshots" / chat.store.snapshot
    objects = json.loads((folder / "objects.json").read_text())
    chat.ids.links.clear()
    chat.ids.reserved.update(objects)
    physical = device.physical
    notify("已读取上次观测，正在核对当前现场")
    robot = Robot(device, "", cancel, device.graph.sam3, notify, lambda *_: None)
    robot.api.freeze(())
    robot.perception = physical.display
    robot.identify = Identifier(model, references, chat.path, notify, cancel)
    physical.restore(robot)
    report = {"snapshot": folder.name, "time": time(), "selected": {}, "confirmed": {}}
    try:
        scene = physical.attach(robot)
        with scene.cv:
            frame = scene.current()
            wrists = {
                name: f.rgb
                for name, f in getattr(scene, "camera_frames", {}).items()
                if name in ("left_wrist", "right_wrist")
            }
        # Use one source exposure for every candidate and the image seen by the model.
        rgb = frame.raw.rgb
        if objects:
            old = json.loads((folder / "observation.json").read_text())
            found, selected = review(
                folder,
                old,
                objects,
                rgb,
                wrists,
                device.graph.sam3,
                model,
                cancel,
                chat.recent_actions(),
                robot.state(),
            )
            report["selected"] = selected
            record = physical.record
            if (
                not record
                or old.get("device") != record.device_id
                or old.get("urdf") != record.model
            ):
                record = None
            report["confirmed"] = associate(
                scene, chat.ids, objects, found, selected, rgb, record
            )
        checkpoint(cancel)
        chat.needs_review = False
        count = len(report["confirmed"])
        return f"已恢复 {count} 个目标，{len(objects) - count} 个未确认"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        if robot.live_scene is not None:
            physical.detach(robot)
        report["elapsed_s"] = round(monotonic() - started, 3)
        with (chat.path / "reviews.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, default=encode, ensure_ascii=False) + "\n")
