"""One read-only capture. No task session, control lock or cloud policy."""

import json
from contextlib import closing
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
from rua_harness.vision.overlay import render

from .config import ARMS, CAMS, LIFT_REFERENCE_M, ROOT
from .l0.camera import Frame
from .l0.device import X1
from .l0.kinematics import X1BimanualKinematics
from .l0.robot_scripts.sdk_task_state import wait_sdk_idle
from .l1.depth import predicted
from .l1.services import VisionServices
from .l1.tracking import Tracker, mask_iou, observe
from .tasks.cocktail import Cocktail
from .words import english


def capture(report, services):
    with closing(X1()) as device:
        wait_sdk_idle(device.feedback.read_sdk_task, timeout=3)
        height = device.height()
        frames, row = device.cameras.decision_frame(device.state)
    # Release the subscriptions before loading the vision models.
    head = frames["head"]
    issues = report["issues"]
    if row.shape != (14,) or not np.isfinite(row).all():
        raise ValueError("双臂或夹爪反馈无效")
    report.update(sdk_idle=True, lift_m=height, arms={}, cameras={})
    if abs(height - LIFT_REFERENCE_M) > 0.005:
        issues.append(f"升降台 {height:.3f} m，参考高度 {LIFT_REFERENCE_M:.3f} m")
    kin = X1BimanualKinematics()
    for side, arm in zip(ARMS, row.reshape(2, 7)):
        lo, hi = kin.limits(side)
        if np.any((arm[:6] < lo) | (arm[:6] > hi)):
            issues.append(f"{side} 关节读数超出 URDF 限位")
        report["arms"][side] = {"joints_rad": arm[:6].tolist(), "opening": float(arm[6])}
    for name in CAMS:
        if name not in frames:
            issues.append(f"{name} 缺少同步画面")
            continue
        frame = frames[name]
        report["cameras"][name] = {
            "size_px": list(frame.rgb.shape[1::-1]),
            "offset_ms": round((frame.stamp - head.stamp) * 1000, 2),
            "calibrated": frame.pose is not None and frame.k is not None,
        }
    if head.depth is None or not report["cameras"]["head"]["calibrated"]:
        raise ValueError("头部相机缺少深度、内参或 TF")
    try:
        head = predicted(head, services.dense)
    except (ValueError, RuntimeError) as exc:
        issues.append(f"无有效预测，无法估计桌面 · {exc}")
        return replace(head,depth=None)
    report["depth_source"] = "lingbot"
    scene = observe(kin, head, row, {}, {}, None, None, 1)
    table = scene.world.table
    if table is None:
        issues.append("预测深度未识别到桌面")
    else:
        report["table_z_m"] = float(table.center[0, 2] + table.half[2])
    return head


def inspect_targets(frame, services, report):
    """Keep all candidates on one exposure. A photo never supplies geometry."""
    issues = report["issues"]
    candidates = report["candidates"] = []
    masks = []
    panels = []
    if frame.depth is not None:
        valid = (frame.depth > 0.05) & (frame.depth < 3)
        report["predicted_depth_fraction"] = float(valid.mean())
        if not valid.any():
            issues.append("头部没有有效深度")
    for label in Cocktail.targets:
        query = english(label)
        matches = services.segment(frame.rgb, query, None, None, None)
        outlines = []
        if len(matches) != 1:
            issues.append(f"{label} 有 {len(matches)} 个候选，未确认唯一目标")
        for mask, score in matches:
            y, x = np.nonzero(mask)
            tag = f"#{len(candidates) + 1}"
            outlines.append((mask, f"{tag} {score:.2f}"))
            item = {
                "id": tag,
                "label": label,
                "score": float(score),
                "box_px": [int(x.min()), int(y.min()), int(x.max()), int(y.max())],
            }
            for other, pixels in zip(candidates, masks):
                if other["label"] != label and (iou := mask_iou(mask, pixels)) > 0.5:
                    issues.append(f"{other['id']} 和 {tag} 的掩膜重叠，交并比 {iou:.1%}")
            masks.append(mask)
            candidates.append(item)
            if frame.depth is None:
                continue
            item["predicted_depth_fraction"] = float(valid[mask].mean())
            fit = Tracker(label).fit(frame, mask, frame.stamp)
            if fit is None:
                issues.append(f"{tag} {label} 三维拟合失败")
            else:
                item.update(center_m=fit["center"], size_m=fit["size"])
                if not item["predicted_depth_fraction"]:
                    issues.append(f"{tag} {label} 掩膜内无有效预测深度")
        # One object can match two queries. Draw them separately so neither ID disappears.
        panels.append(render(frame.rgb, cam=query, outlines=outlines)[0])
    return np.vstack(panels)


def run(photo=None):
    source = "photo" if photo is not None else "x1"
    report = {"source": source, "issues": []}
    services = VisionServices()
    if photo is None:
        frame = capture(report, services)
    else:
        bgr = cv2.imread(str(photo))
        if bgr is None:
            raise ValueError("无法读取本地照片")
        frame = Frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 0)
    marked = inspect_targets(frame, services, report)
    prefix = datetime.now().strftime(f"preflight-{source}-%Y%m%d-%H%M%S-")
    folder = Path(mkdtemp(dir=ROOT / "logs", prefix=prefix))
    if not cv2.imwrite(str(folder / "candidates.png"), cv2.cvtColor(marked, cv2.COLOR_RGB2BGR)):
        raise OSError("写入候选图失败")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    (folder / "report.json").write_text(data + "\n", encoding="utf-8")
    print(data)
    print(folder)
    print(
        "照片仅作二维核对，未连接设备。"
        if photo is not None
        else "仅检查本次观测，未接管控制或验证运动。"
    )
    return 2 if report["issues"] else 0
