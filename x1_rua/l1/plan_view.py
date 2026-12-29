"""Connection-scoped live view and the scene of each arm's last formal planning request."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from threading import Lock

from ..l0.geometry import Check
from ..l0.planner import RouteBlocked
from .perception_view import PerceptionFrame, PerceptionRenderer
from .tracking import SceneFrame


@dataclass(frozen=True, eq=False)
class PlanView:
    frame: SceneFrame
    arms: tuple
    voxels: tuple | None = None
    paths: dict | None = None
    collision: Check | None = None
    reason: str = ""


class StationDisplay(PerceptionRenderer):
    """Keep live annotations flowing even when the operator is inspecting an older request."""

    def __init__(self, kin):
        super().__init__(self._receive, kin)
        self.live = None
        self.lock = Lock()
        self.plans = {}
        self.active = {}
        self.planned = {}  # arm -> (owner, reviewed joint rows)
        self.streams = {}  # arm -> execution clock, including time waiting for admission
        self.routes_changed = lambda: None

    def _receive(self, packet):
        # A model decision can have RGB-D but no occupancy map.
        if packet is None or packet.source == "scene":
            self.live = packet

    def clear(self):
        self.live = None
        super().clear()

    def request(self, owner, plan):
        """Keep the planning inputs available for inspection, including failed checks."""
        with self.lock:
            for arm in plan.arms:
                self.plans[arm] = plan
            self.active.pop(owner, None)
            self.active[owner] = plan

    def reviewed(self, owner, paths):
        with self.lock:
            for arm, rows in paths.items():
                self.planned[arm] = owner, rows
        self.routes_changed()

    def show(self, owner, plan):
        self.request(owner, plan)
        if plan.paths:
            self.reviewed(owner, plan.paths)

    @contextmanager
    def executing(self, stream):
        """The submitting thread registers the stream. The 50 Hz writer never calls the UI."""
        with self.lock:
            for arm in stream.paths:
                self.streams[arm] = stream
        self.routes_changed()
        try:
            yield
        finally:
            with self.lock:
                for arm in stream.paths:
                    self.streams.pop(arm)
                    self.planned.pop(arm, None)
            self.routes_changed()

    def routes(self):
        """Full paths indexed by execution sample. Corrections replace the suffix in the running stream."""
        with self.lock:
            routes = {arm: (rows, 0) for arm, (_, rows) in self.planned.items()}
            for arm, stream in self.streams.items():
                planned = routes.get(arm, (None, 0))[0]
                routes[arm] = stream.preview(arm, planned)
            return routes

    def finish(self, owner):
        with self.lock:
            self.active.pop(owner, None)
            self.planned = {arm: item for arm, item in self.planned.items() if item[0] != owner}
        self.routes_changed()

    def reset(self):
        with self.lock:
            self.plans.clear()
            self.active.clear()
            self.planned.clear()
        self.routes_changed()

    def selection(self, mode):
        with self.lock:
            if mode == "auto":
                return next(reversed(self.active.values()), None)
            return self.plans.get(mode)

    def render_plan(self, plan):
        """Called off the Qt and planning threads. Use the request's geometry and its source exposure."""
        f = plan.frame
        label = "双臂" if len(plan.arms) == 2 else {"left": "左臂", "right": "右臂"}[plan.arms[0]]
        packet = PerceptionFrame(
            f, None, (), "plan", 0, plan_label=label, voxels=plan.voxels, reason=plan.reason,
            collision=plan.collision, collision_seq=f.seq if plan.collision else None,
        )
        arm = plan.arms[0]
        return self._draw(packet, arm, plan.paths.get(arm) if plan.paths else None)


# PlanPath and its CheckPath run synchronously on the calling arm's worker.
# Candidate searches and arm-only coordination never enter this scope.
_request = ContextVar("scene_request", default=None)


@contextmanager
def planning_view(robot, frame, owner, *, on_success=False):
    """Associate a request with the observation selected before starting the search."""
    display = getattr(robot, "perception", None)
    if not isinstance(display, StationDisplay):
        yield
        return
    pending = RequestView(display, frame, owner, on_success)
    token = _request.set(pending)
    try:
        yield
    except ValueError as exc:
        blocked = exc if isinstance(exc, RouteBlocked) else exc.__cause__
        if not on_success and pending.plan is not None and isinstance(blocked, RouteBlocked):
            display.request(owner, replace(pending.plan, collision=blocked.check, reason=str(exc)))
        raise
    else:
        if on_success and pending.plan is not None:
            display.show(owner, pending.plan)
        elif pending.plan is not None and pending.plan.paths:
            display.reviewed(owner, pending.plan.paths)
    finally:
        _request.reset(token)


class RequestView:
    def __init__(self, display, frame, owner, on_success):
        self.display, self.frame, self.owner = display, frame, owner
        self.on_success = on_success
        self.plan = None

    def submit(self, row, world, arms, request, paths=None):
        # The ROS request owns these arrays, and nothing mutates them after submission.
        scene = replace(self.frame, row=row.copy(), world=world, raw=None)
        self.plan = PlanView(scene, tuple(arms), tuple(request.voxels), paths)
        if not self.on_success:
            self.display.request(self.owner, self.plan)


def show_request(row, world, arms, request, paths=None):
    if view := _request.get():
        view.submit(row, world, arms, request, paths)
