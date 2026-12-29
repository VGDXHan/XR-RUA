"""Turn an observed target into a request. The planner node lists the grasps, ranks them and finds the path."""

from dataclasses import dataclass

import numpy as np

from ..config import ARMS
from ..l0 import aperture
from ..l0.grasp import projected_width
from ..l0.motion import Goal, Target
from ..l1.object_geometry import ObjectGeometry
from ..l1.scene import SHIFT

PATHS = 3  # the best grasps get a path each before one is chosen


class TargetMoved(ValueError):
    """The plan no longer fits the target. Plan again from the current observation."""


@dataclass(frozen=True)
class Approach:
    """Only a changed contact region or collision shape invalidates a geometry update."""

    center: tuple
    width: float
    geometry: ObjectGeometry | None

    def check(self, item):
        old, new = self.geometry, item.get("geometry")
        if old is None:
            return
        if (new is None or old.shape != new.shape or old.parts != new.parts or old.grasp_bands != new.grasp_bands
                or {"grasp", "width"}.intersection(new.missing)):
            raise TargetMoved("接近期间目标轮廓或夹持区域变化，重新规划")


class StationPlanner:
    """Turns observed targets into goals. Dispatches nothing."""

    def __init__(self, robot, scene):
        self.robot, self.scene = robot, scene

    @staticmethod
    def narrow_opening(frame, key, ratio):
        """A second opening for a round body when the wider hand collides."""
        item = frame.items[key]
        if frame.world.stroke is not None or item["shape"] not in ("cylinder", "sphere"):
            return None
        size = item.get("payload_size", item["size"])
        width = max(size) if item["shape"] == "sphere" else max(size[:2])
        # Leave the insertion margin plus the allowed shift of the target on either side.
        gap = width + aperture.GRASP_MARGIN + 2 * SHIFT
        return aperture.command_for(gap) if gap < aperture.available(ratio) else None

    @staticmethod
    def goal(frame, key, arm, yaw=None, pitch=None, *, moving=False, row=None):
        """The target for one empty, open hand. A moving target leaves no time to compare paths.

        `row` holds the opening the hand will have, otherwise it is as in the picture.
        """
        if arm not in ARMS:
            raise ValueError("选择 left 或 right")
        if arm in frame.world.held:
            raise ValueError(f"{arm} 已持物，不能再去接近物体。放回原处可将持物的 .last_pickup_center 作为 goto 的 target，使用 point='center' 和 contact=True")
        item = frame.items.get(key)
        if not item or not item.get("visible") or item.get("remembered"):
            raise ValueError("当前没有该目标的可见几何观测")
        geometry = item.get("geometry")
        if geometry and ("width" in geometry.missing or "grasp" in geometry.missing):
            raise ValueError("未观测到可靠的夹持宽度或可夹区域，请让相机看清目标侧壁")
        bands = geometry.grasp_bands if geometry and geometry.shape == "cylinder" else ()
        ratio = (frame.row if row is None else row)[7 * ARMS.index(arm) + 6]
        gap = aperture.available(ratio) if frame.world.stroke is None else ratio * frame.world.stroke
        turned = np.radians(yaw or 0)
        closing = np.array([-np.sin(turned), np.cos(turned), 0.0])
        if bands:
            width = min(b[2] for b in bands)
        elif geometry and geometry.shape == "box":
            part, = geometry.parts
            width = float(abs(closing @ part.rotation) @ part.size)
        else:
            width = projected_width(item, closing)
        needed = width + aperture.GRASP_MARGIN
        if gap < needed and (yaw is not None or item["shape"] in ("cylinder", "sphere")):
            raise ValueError(f"{arm} 可用净宽 {gap * 1000:.1f} mm，进爪需要 {needed * 1000:.1f} mm")
        target = Target(
            key, item["shape"], tuple(map(float, item["center"])), tuple(map(float, item["size"])),
            float(item.get("wall_height") or 0), float(gap - aperture.GRASP_MARGIN), yaw, pitch, bands,
        )
        return Goal(grasp=target, tries=1 if moving else PATHS)
