"""Fixed, device-free handlers for the local ROS 2 processing nodes."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np


def handler(name, ns, stack, cancelled):
    if name == "lingbot_depth":
        from ..l0.camera import Frame
        from ..l1.depth import Completion

        model = Completion()
        model(
            Frame(
                np.zeros((360, 640, 3), np.uint8),
                0.0,
                np.diag([480.0, 480.0, 1.0]),
                depth=np.ones((360, 640), np.float32),
            )
        )
        return model
    if name == "sam3":
        from ..l1.sam import Segmenter

        model = Segmenter()
        for _ in range(2):  # the first calls are slow, and the first scene waits for the outlines
            model.see_through(np.zeros((720, 1280, 3), np.uint8))
        return lambda rgb, *query: model.find(rgb, *query) if query else model.see_through(rgb)
    if name == "tracker":
        return track
    if name == "object_fusion":
        return ObjectFusion()
    if name == "world_model":
        return WorldModel()
    if name == "shake_planner":
        # The worker blocks on a local service callback. Spin its plan-only client
        # independently so MoveIt can respond during the stroke search.
        from threading import Thread

        import rclpy
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import SingleThreadedExecutor

        from ..l0.motion import use_planner
        from .planning import MoveIt

        node = rclpy.create_node("shake_planning_client", namespace=ns)
        stack.callback(node.destroy_node)
        client = MoveIt(node, ReentrantCallbackGroup())
        stack.callback(client.client.destroy)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = Thread(target=executor.spin, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(executor.shutdown)
        stack.enter_context(use_planner(client))
        return ShakePlanner(cancelled)
    from functools import partial

    from ..l0.kinematics import X1BimanualKinematics

    kin = X1BimanualKinematics()
    if name == "pointcloud":
        from ..l1.tracking import project_scene

        return partial(project_scene, kin)
    raise ValueError(name)


def track(frame, tracks, held, seq, ready, source, logging):
    from ..l1.tracking import measure_targets

    events = {}
    index = {t: k for k, t in tracks.items()}
    requests = {}
    worker = SimpleNamespace(
        source=source,
        ready={tracks[k]: v for k, v in ready.items()},
        request=lambda t, q: requests.update({index[t]: q}),
        begin=lambda *_: None,
        finish=lambda *_: None,
    )
    for k in logging:
        tracks[k].on_selection = lambda key=k, **data: events.update({key: data})
    items = measure_targets(frame, tracks, held, None, None, seq, segment_worker=worker, outlines_only=True)
    for t in tracks.values():
        t.on_selection = None
    for item in items.values():
        item.update(depth_source="lingbot", target_scene=seq, target_stamp=frame.stamp)
    return tracks, items, requests, events


class ObjectFusion:
    """Where each target is. The world model consumes this and never changes it."""

    def __init__(self):
        self.epoch = None

    def __call__(self, epoch, frame, tracks, held, items, seq, projection, releases=None):
        from ..l1 import object_fusion

        if self.epoch != epoch:
            self.fusion = object_fusion.ObjectFusion()
            self.epoch = epoch
        published, support = self.fusion(frame, tracks, held, items, projection, seq=seq, releases=releases)
        for item in published.values():
            item["target_scene"] = seq
        return published, support


class WorldModel:
    def __init__(self):
        self.epoch = None

    def __call__(self, epoch, frame, row, tracks, held, fused, seq, stroke, projection, glass):
        from ..l1.glass import BestView
        from ..l1.occupancy import DynamicOccupancy
        from ..l1.tracking import observe

        if self.epoch != epoch:
            self.best_view = BestView()
            self.occupancy = DynamicOccupancy()
            self.epoch = epoch
        scene = observe(
            None,
            frame,
            row,
            tracks,
            held,
            None,
            None,
            seq,
            target_provider=lambda: (fused[0], tracks),
            fused=fused,
            stroke=stroke,
            projection=projection,
            occupancy=self.occupancy,
            glass=glass,
            best_view=self.best_view,
        )
        return replace(scene, raw=None), self.occupancy.counts


class ShakePlanner:
    """Where the recorded stroke fits. Runs apart from perception because the search takes seconds."""

    def __init__(self, cancelled):
        from ..l0.planner import Planner

        self.plan = Planner()
        self.cancelled = cancelled

    def __call__(self, frame, recipe, tool, grips):
        from ..station.shake import place_stroke

        return place_stroke(self.plan, frame, recipe, tool, grips, self.cancelled)
