"""Small, detached perception events. Never send diagnostics back to the policy."""

from base64 import b64encode
from contextlib import suppress
from zlib import compress

import cv2
import numpy as np


def log_cameras(emit, turn, sampled, frames, lenses, sizes, preceding, *, source, timing, selections):
    # Pixel centres are offset by half a pixel in the resize operation.
    with suppress(Exception):
        index = sum(p["type"] == "image_url" for p in preceding)
        cameras = {}
        for name, size in zip(lenses, sizes, strict=True):
            frame = frames[name]
            raw_size = frame.rgb.shape[1::-1]
            scale = [a / b for a, b in zip(raw_size, size, strict=True)]
            index += 1
            cameras[name] = {
                "stamp": float(frame.stamp),
                "image_index": index,
                "source_size_px": raw_size,
                "model_size_px": size,
                "model_to_source_scale": scale,
                "model_to_source_offset_px": [(s - 1) / 2 for s in scale],
            }
        timing["segment"] = sum(record["segment_ms"] for record in selections)
        identity = {"turn": turn, "pose_sample_ns": sampled, "source": source}
        emit("camera_geometry", **identity, timing_ms=timing, cameras=cameras)
        for record in selections:
            emit("track_selection", **identity, origin="decision", rpc=None, **record)


def _candidate(rank, pixels, score, at):
    # Inclusive bounds, like Mask.box. Restrict work to the mask's bounding rectangle.
    x, y, w, h = cv2.boundingRect(pixels.view(np.uint8))
    crop = pixels[y : y + h, x : x + w]
    moments = cv2.moments(crop.view(np.uint8), binaryImage=True)
    area = int(moments["m00"])
    candidate = {
        "rank": rank,
        "score": float(score),
        "bbox_px": [x, y, x + w - 1, y + h - 1] if area else None,
        "centroid_px": [x + moments["m10"] / area, y + moments["m01"] / area] if area else None,
        "area_px": area,
        "hit_at": None
        if at is None
        else bool(x <= at[0] < x + w and y <= at[1] < y + h and pixels[at[1], at[0]]),
    }
    # Store the exact crop as row-major bits (MSB first). Bound noisy-mask log volume.
    packed = compress(np.packbits(crop).tobytes(), level=1)
    candidate["mask_packbits_zlib_b64"] = (
        b64encode(packed).decode("ascii") if len(packed) <= 2048 else None
    )
    return candidate


def log_scene_snapshot(emit, turn, sampled, packet):
    """Archive only existing head-camera detections reused by this particular decision."""
    for item in packet.detections:
        # First selection was already logged by the originating RPC on the same frame.
        if item["first_selection"] or not item["candidates"]:
            continue
        with suppress(Exception):
            rows = [_candidate(c["rank"], c["mask"], c["score"], None) for c in item["candidates"]]
            emit(
                "track_selection", turn=turn, pose_sample_ns=sampled, origin="decision", source="scene",
                target=item["target"], scene=packet.scene.seq, camera="head", stamp=packet.stamp,
                source_size_px=packet.head.shape[1::-1], label=item["label"], num=item["num"],
                center=item["center"], size=item["size"], geometry_version=item.get("geometry_version"),
                geometry_missing=item.get("geometry_missing", ()), status=item["status"], prompt_mode=item["prompt_mode"],
                query=item["query"] if item["prompt_mode"] == "text" else None,
                candidate_count=len(rows), candidates=rows,
                selected_rank=item["selected_rank"], at_px=None, hit_count=None,
            )


def _detection(camera, frame, label, at, candidates):
    return {
        "camera": camera,
        "stamp": float(frame.stamp),
        "source_size_px": frame.rgb.shape[1::-1],
        "label": label,
        "at_px": at,
        "candidate_count": len(candidates),
        "hit_count": None if at is None else sum(c["hit_at"] for c in candidates),
        "candidates": candidates,
    }


def log_find(emit, camera, frame, seq, label, at, masks, *, query, points, labels, box, segment_ms):
    with suppress(Exception):
        pixel = None if at is None else tuple(map(round, at))
        rows = [
            {**_candidate(i, mask.pixels, mask.score, pixel), "mask_id": mask.id}
            for i, mask in enumerate(masks, 1)
        ]
        data = _detection(camera, frame, label, pixel, rows)
        # Mirror the real Segmenter.find branch: text takes precedence over point/box inputs.
        if query:
            mode = "text"
        else:
            mode = "box" if points is None else "point" if box is None else "point_box"
            if points is not None:
                xy = np.asarray(points, dtype=float).reshape(-1, 2)
                data["point_count"] = len(xy)
                data["points_px"] = xy[:128].tolist()
                data["point_labels"] = (
                    [1] * min(len(xy), 128)
                    if labels is None
                    else (np.asarray(labels, dtype=int).ravel()[:128].tolist())
                )
            if box is not None:
                data["box_px"] = np.asarray(box, dtype=float).ravel()[:4].tolist()
        emit(
            vision_seq=seq,
            query=query,
            prompt_mode=mode,
            segment_ms=segment_ms,
            at_role=None if at is None else "ignored" if mode == "text" else "prompt",
            **data,
        )


def log_selection(emit, frame, label, at, options, selected, item, query, segment_ms, pending=False):
    # Use the worker's actual segmentation pass and selection. No additional inference.
    with suppress(Exception):
        rows = [_candidate(i, mask, score, at) for i, (mask, score) in enumerate(options, 1)]
        data = _detection("head", frame, label, at, rows)
        rank = next((i for i, (m, _) in enumerate(options, 1) if m is selected), None)
        if selected is not None:
            status = "depth_pending" if pending else "tracked" if item is not None else "fit_failed"
        elif at is not None and not all(
            0 <= p < n for p, n in zip(at, data["source_size_px"], strict=True)
        ):
            status = "out_of_bounds"
        elif not rows:
            status = "no_candidates"
        elif at is None:
            status = "ambiguous"
        else:
            status = "multiple_hits" if data["hit_count"] else "no_hit"
        emit(
            status=status,
            selected_rank=rank,
            query=query,
            prompt_mode="text",
            segment_ms=segment_ms,
            at_role="candidate_filter" if at is not None else None,
            **data,
        )
