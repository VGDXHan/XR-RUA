"""LingBot depth completion, normalized intrinsics as in the original X1 RGB-D worker."""

import cv2
import numpy as np

from ..config import DEPTH_MODEL


def valid(depth):
    return (depth > 0.05) & (depth < 3.0)


class Completion:
    def __init__(self):
        from mdm.model.v2 import MDMModel

        self.net = MDMModel.from_pretrained(str(DEPTH_MODEL))
        self.net.enable_pytorch_native_sdpa()
        self.net.cuda().eval()

    def __call__(self, f):
        import torch

        h, w = f.rgb.shape[:2]
        k = np.diag([1 / w, 1 / h, 1]) @ f.k
        rgb = cv2.resize(f.rgb, (640, 360), interpolation=cv2.INTER_AREA)
        # Normalize close-range scenes before inference and restore metres on output.
        scale = 1.6
        # Preserve sparse returns in each 2x2 bin.
        z = cv2.resize(
            cv2.dilate(f.depth * scale, np.ones((2, 2), np.uint8)),
            (640, 360),
            interpolation=cv2.INTER_NEAREST,
        )
        with torch.inference_mode():
            out = self.net.infer(
                torch.as_tensor(rgb, device="cuda").permute(2, 0, 1)[None].float() / 255.0,
                depth_in=torch.as_tensor(z, device="cuda")[None],
                intrinsics=torch.as_tensor(k, device="cuda", dtype=torch.float32)[None],
                resolution_level=7,
                use_fp16=True,
            )
            dense = out["depth"][0].float().cpu().numpy() / scale
        return cv2.resize(
            np.where((dense > 0.05) & (dense < 3), dense, 0.0), (w, h), interpolation=cv2.INTER_NEAREST
        )


def predicted(frame, infer):
    """The sole boundary between registered sensor input and 3D consumers."""
    from dataclasses import replace

    if frame.depth_source == "lingbot" and frame.depth is not None:
        return frame
    if frame.depth is None or frame.k is None or not callable(infer):
        raise ValueError("LingBot-Depth 缺少推理输入或服务")
    if not np.any((frame.depth > 0.05) & (frame.depth < 3.0)):
        raise ValueError("LingBot-Depth 没有有效深度输入")
    dense = np.asarray(infer(frame), dtype=np.float32)
    if dense.shape != frame.rgb.shape[:2]:
        raise ValueError("LingBot-Depth 输出尺寸与图像不一致")
    good = (dense > 0.05) & (dense < 3.0)
    if not good.any():
        raise ValueError("LingBot-Depth 没有有效深度输出")
    return replace(
        frame,
        depth=np.where(good, dense, 0.0),
        sensor_depth=frame.depth,
        depth_source="lingbot",
        depth_origin=frame.pose[:3, 3].copy() if frame.pose is not None else None,
    )
