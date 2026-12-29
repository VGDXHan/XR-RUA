"""Connection-independent observations. No planner, kernel or dispatch state is serialized."""

import base64
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import RLock
from uuid import uuid4

import numpy as np
from PIL import Image

from .config import ARMS, CAMS


class ObjectIds:
    """A tracker token belongs to one connection. O numbers in history belong to one chat."""

    def __init__(self):
        self.lock = RLock()
        self.links = {}
        self.reserved = set()

    def public(self, key):
        with self.lock:
            return self._assign(key)

    def _assign(self, key):
        if key in self.links:
            return self.links[key]
        name = key
        n = 0
        while name in self.reserved or name in self.links.values():
            n += 1
            name = f"O{n}"
        self.links[key] = name
        return name

    def bind(self, key, token):
        with self.lock:
            self.links[key] = token

    def arguments(self, name, args, kwargs, scene=None):
        with self.lock:
            internal = {v: k for k, v in self.links.items()}

        def resolve(token):
            if name == "find" and isinstance(token, str):
                token = token.strip()
                if token.startswith("O") and token[1:].isdigit() and token not in internal:
                    raise ValueError("该会话物体编号未确认，请使用当前观测中的编号或名称")
            key = internal.get(token, token)
            return scene.canonical(key) if scene is not None else key

        i = {"tracked_object": 0, "grasp": 0, "bind": 1, "pour": 1}.get(name)
        if name == "find" and kwargs.get("refresh"):
            i = 0
            if "target" in kwargs:
                kwargs = dict(kwargs, target=resolve(kwargs["target"]))
        if i is not None and len(args) > i:
            args = list(args)
            args[i] = resolve(args[i])
        if name == "goto" and kwargs.get("key"):
            kwargs = dict(kwargs, key=resolve(kwargs["key"]))
        return args, kwargs

    def result(self, name, data):
        if not isinstance(data, dict):
            return data
        if name == "wait":
            return {k: self.result("motion_status", v) for k, v in data.items()}
        if name in ("tracked_object", "find", "find_result"):
            return dict(data, id=self.public(data["id"])) if data.get("id") else data
        if isinstance(data.get("attached"), str):
            return dict(data, attached=self.public(data["attached"]))
        return data


@dataclass(frozen=True)
class Snapshot:
    observation: dict
    objects: dict
    images: dict
    masks: dict
    complete: bool = True


def exposure(frame, frames):
    return {
        "scene": frame.seq,
        "stamp": frame.stamp,
        "row": frame.row.tolist(),
        "body_joints": dict(frame.world.body_joints),
        "cameras": {
            k: {"stamp": f.stamp, "pose": f.pose}
            for k, f in frames.items()
            if k in CAMS
        },
        "grippers": {
            a: {"gripper": float(frame.row[i * 7 + 6])} for i, a in enumerate(ARMS)
        },
    }


def capture(scene, ids, *, frame=None):
    """Published arrays are replaced, never modified. Keep the exposure and its own masks together."""
    if scene is None:
        return None
    with scene.cv:
        current = scene.frame
        if current is None or frame is not None and current is not frame:
            return None
        relations = getattr(current, "relations", None)
        if relations and relations.version != scene.relation_version:
            return None
        if (
            set(current.items) != set(scene.trackers)
            or current.world.held.keys() != scene.held.keys()
            or any(
                body[0] != scene.held[arm][0]
                for arm, body in current.world.held.items()
            )
        ):
            return None
        frames = getattr(scene, "camera_frames", {})
        if "head" not in frames or frames["head"].stamp != current.stamp:
            return None
        images = {k: f.rgb for k, f in frames.items() if k in CAMS}
        obs = exposure(current, frames)
        physical = relations or scene
        if relations:
            obs.update(epoch=current.epoch, relation_version=relations.version)
        for arm, body in physical.held.items():
            obs["grippers"][arm]["attached"] = ids.public(body[0])
        record = getattr(getattr(scene.robot.device, "physical", None), "record", None)
        if record:
            obs.update(device=record.device_id, urdf=record.model)
        masks, objects = {}, {}
        for key, item in current.items.items():
            tracker = scene.trackers.get(key)
            if tracker is None:
                continue
            token = ids.public(key)
            obj = {
                k: item.get(k)
                for k in ("label", "shape", "center", "size", "visible", "attached")
            }
            model = getattr(current, "models", {}).get(key)
            if model:
                obj.update(model.public())
            measured = (item.get("visible") and not item.get("remembered") and not item.get("attached")
                        and item.get("source") not in ("released", "occluded", "memory"))
            obj.update(
                query=model.identity.segmentation_prompt if model else tracker.query,
                first_pickup_center=physical.homes.get(key),
                last_pickup_center=physical.last_homes.get(key),
                bases=physical.home_bases.get(key),
                last_seen=(model.identity.last_confirmed_stamp if model else current.stamp) if measured else None,
            )
            if arm := item.get("attached"):
                if arm in physical.held and physical.held[arm][0] == key:
                    body = physical.held[arm]
                    obj["flange_from_object"] = body[1].tolist()
                    if relations:
                        obj["binding_id"] = body.binding_id
            elif (
                measured
                and (mask := (scene.measured_masks if relations else scene.frame_masks).get(key)) is not None
            ):
                masks[token] = mask
            objects[token] = obj
        return Snapshot(obs, objects, images, masks)


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def dump(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, default=encode, allow_nan=False),
        encoding="utf-8",
    )


class SessionWriter:
    """FIFO, independent of compression. Only this worker publishes session metadata."""

    def __init__(self, path, snapshot=None, archive_end=None):
        self.path = path
        self.archive_end = archive_end
        self.snapshot = snapshot
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="session-store")
        self.pending = None
        self.error = None
        self.images = {}

    def submit(self, meta, item=None, views=None, snapshot=None, revision=None):
        self.pending = self.pool.submit(self.write, meta, item, views, snapshot, revision)

    def flush(self):
        if self.pending:
            self.pending.result()

    def close(self):
        self.pool.shutdown(wait=True)
        self.flush()

    def write(self, meta, item, views, snapshot, revision=None):
        if self.error:
            raise self.error
        try:
            self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
            if item:
                if views:
                    directory = self.path / "views" / f"T{item['seq']}"
                    directory.mkdir(parents=True, exist_ok=True)
                    for name, url in views.items():
                        path = directory / (name + ".jpg")
                        path.write_bytes(base64.b64decode(url.split(",", 1)[1]))
                        if name in item["data"].get("view_stamps", {}):
                            self.images[name] = item["data"]["view_stamps"][name], path
                # A crash can leave a partial JSON line. Keep all complete events.
                with (self.path / "turns.jsonl").open("ab") as out:
                    if self.archive_end is not None:
                        out.truncate(self.archive_end)
                        self.archive_end = None
                    out.write(
                        (
                            json.dumps(item, ensure_ascii=False, default=encode) + "\n"
                        ).encode()
                    )
            if revision:
                path = self.path / "turns.jsonl"
                tmp = self.path / "turns.tmp"
                with path.open("rb") as source, tmp.open("wb") as out:
                    for seq, line in enumerate(source, 1):
                        if seq == revision["seq"]:
                            line = (json.dumps(revision, ensure_ascii=False, default=encode) + "\n").encode()
                        out.write(line)
                os.replace(tmp, path)
            previous = self.snapshot
            if snapshot and snapshot.complete:
                self.snapshot = self.save_snapshot(snapshot)
            if self.snapshot:
                meta["snapshot"] = self.snapshot
            tmp = self.path / "session.tmp"
            dump(tmp, meta)
            os.replace(tmp, self.path / "session.json")
            if previous and previous != self.snapshot:
                old = self.path / "snapshots" / previous
                if old.parent == self.path / "snapshots" and old.resolve() == old:
                    shutil.rmtree(old)
        except Exception as exc:
            self.error = exc
            raise

    def save_snapshot(self, data):
        key = uuid4().hex
        directory = self.path / "snapshots" / key
        for sub in ("images", "masks"):
            (directory / sub).mkdir(parents=True)
        objects = {key: dict(value) for key, value in data.objects.items()}
        if self.snapshot:
            previous = self.path / "snapshots" / self.snapshot
            old = json.loads((previous / "objects.json").read_text())
            for token, obj in objects.items():
                if obj["last_seen"] is None and token in old:
                    obj["last_seen"] = old[token].get("last_seen")
        saved = {}
        for name, rgb in data.images.items():
            path = directory / "images" / (name + ".jpg")
            stamp = data.observation["cameras"][name]["stamp"]
            if name in self.images and self.images[name][0] == stamp:
                os.link(self.images[name][1], path)
            else:
                Image.fromarray(rgb).save(path, quality=90)
            saved[name] = stamp, path
        self.images = saved
        for token, mask in data.masks.items():
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                directory / "masks" / (token + ".png")
            )
        dump(directory / "observation.json", data.observation)
        dump(directory / "objects.json", objects)
        return key
