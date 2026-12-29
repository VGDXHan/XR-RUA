"""Per-exposure evidence and the compact, immutable object published in a scene."""

from dataclasses import dataclass

import numpy as np

from .object_geometry import ObjectGeometry


@dataclass(frozen=True)
class ObjectObservation:
    """The mask and points belong to this exposure, never to the next optical-flow frame."""
    frame_seq: int
    stamp: float
    mask_source: str
    mask_source_seq: int
    mask: np.ndarray
    points: np.ndarray
    occluded_region: np.ndarray | None
    camera: str = "head"


@dataclass(frozen=True)
class Identity:
    label: str
    segmentation_prompt: str | None
    last_confirmed_stamp: float


@dataclass(frozen=True)
class ObjectPose:
    transform: np.ndarray  # lift_link <- stable object frame
    velocity: tuple
    source: str
    stamp: float
    observed_axes: tuple


@dataclass(frozen=True)
class LocalFeature:
    name: str
    xyz: tuple
    stamp: float
    camera: str


@dataclass(frozen=True)
class ObjectModel:
    """World and attached shapes use the same local geometry. Dense history stays in fusion."""
    id: str
    identity: Identity
    geometry: ObjectGeometry
    pose: ObjectPose
    center_offset: tuple  # envelope centre relative to the original local origin
    frame_seq: int
    mask_source: str
    mask_source_seq: int
    measured_surface: np.ndarray  # sparse local support for depth ownership
    camera: str = "head"
    features: tuple[LocalFeature, ...] = ()

    @property
    def rotation(self):
        return self.pose.transform[:3, :3]

    @property
    def center(self):
        return tuple((self.pose.transform[:3, 3] + self.rotation @ self.center_offset).tolist())

    @property
    def revision(self):
        return self.geometry.revision

    def point(self, end):
        if end in self.geometry.missing:
            return None
        direction = 1 if end == "top" else -1
        return tuple((self.center + self.rotation[:, 2] * (direction * self.geometry.size[2] / 2)).tolist())

    def public(self):
        missing = self.geometry.missing
        incomplete = not self.geometry.center_known
        return {
            "size": None if incomplete else self.geometry.size,
            "center": None if incomplete else self.center,
            "shape": self.geometry.shape, "top": self.point("top"), "bottom": self.point("bottom"),
            "geometry_missing": missing, "geometry_version": self.revision, "observation_source": self.pose.source,
        }


def model_of(key, tracker, item, seq, stamp, rotation, surface):
    geometry = item["geometry"]
    offset = item.get("center_offset", (0., 0., 0.))
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = item["center"] - rotation @ offset
    source = item.get("source", "head")
    axes = ("x", "y", "z") if source == "attached" else (("z",) if geometry.shape == "cylinder" else ())
    return ObjectModel(
        key, Identity(item["label"], getattr(tracker, "query", None), item.get("confirmed_stamp", stamp)),
        geometry, ObjectPose(transform, item.get("velocity", (0., 0., 0.)), source, stamp, axes),
        offset, seq, item.get("mask_source", "none"), item.get("mask_source_seq", 0), surface,
        features=getattr(tracker, "features", ()),
    )
