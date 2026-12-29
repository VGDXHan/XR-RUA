"""Image choices for the next decision, independent of execution and memory."""

import re

from .config import CAMS

PROJECTIONS = ("XY", "YZ", "ISO")
STATE_VIEWS = (*CAMS, *PROJECTIONS)
# Earlier archives used a standalone [Camera] label.
CAMERA_LABEL = re.compile(r"(?:### 现场图像 · |\[Camera\] )(" + "|".join(CAMS) + r")(?: · t=[\d.]+s)?")


def select_views(requested):
    """Return a canonical subset with at least one native camera."""
    if not isinstance(requested, list) or any(name not in STATE_VIEWS for name in requested):
        raise ValueError("views 需要原生相机或三维视角名称的列表")
    wanted = set(requested)
    if wanted.isdisjoint(CAMS):
        wanted.add("head")
    return tuple(name for name in STATE_VIEWS if name in wanted)
