"""RoboTwin-compatible tools for X1. In lift_link, +x is forward, +y left and +z up.
Positions are in metres, angles in degrees. Pixels are (column, row) from the top left.
"""

from __future__ import annotations

from ...robot import proxy as _dojo
from ...robot.proxy import NotExecuted, RobotError  # noqa: F401 - the exceptions a cell may catch


class Robot(_dojo.Robot):
    def gripper(self, arm, opening):
        """Set a position from 0 (closed) to 1 (open), or pass 'open' or 'close'.
        Grip has .opening, .goal, estimated .width_m, signed .effort and .holding.
        Negative effort resists closing. Check contact and verify lifting separately."""
        return self._call("gripper", (arm, opening), {})


    def wait(self, n):
        """Wait n steps at 50 Hz (0 to 200 steps)."""
        return self._call("wait", (n,), {})

    def measure(self, target, *, cams="auto"):
        """Measure from head depth using text, a head Mask, a list of Masks, ('head', pixel), or a Thing.
        Check .found before .center, .top, .size, .grip_yaw and .views. Verify reflective and clear objects visually."""
        return self._call("measure", (target,), {"cams": cams})

    def to_world(self, cam, xy, *, z=None, pair=None):
        """Use head depth, the plane z (metres), or pair=(other_cam, pixel) for triangulation.
        Check the returned Spot's .xyz and .warning."""
        return self._call("to_world", (cam, xy), {"z": z, "pair": pair})

    def scene(self):
        """Open or reuse this task's live RGB-D scene. Call close() to release it."""
        return _Scene(self._call, self._call("scene", (), {}))


class _Reference:
    """Pass only opaque IDs over the existing sandbox boundary."""

    def __init__(self, call, generation, key=None):
        self._call, self._generation, self.id = call, generation, key

    def _rpc(self, op, **kwargs):
        return self._call("scene", (self._generation, op, self.id), kwargs)

    def snapshot(self, *, cloud=False, wait=0.):
        return self._rpc("snapshot", cloud=cloud, wait=wait)

    def stop(self):
        return self._rpc("stop")

    def __repr__(self):
        return f"{type(self).__name__}({self.id or self._generation})"


class _Scene(_Reference):
    def track(self, label, *, at=None):
        return _Track(self._call, self._generation, self._rpc("track", label=label, at=at))

    def plan_grasp(self, target, arm, *, approach=None, closing=None, height=None):
        if not isinstance(target, _Track) or target._generation != self._generation:
            raise ValueError("需要同一场景的跟踪对象")
        key = target._rpc("plan", arm=arm, approach=approach, closing=closing, height=height)
        return _Plan(self._call, self._generation, key)

    def pair(self, left, left_version, right, right_version, *, dry_run=True):
        """Validate synchronized plans. Only dry_run=False submits both trajectories."""
        if any(not isinstance(p, _Plan) or p._generation != self._generation for p in (left, right)):
            raise ValueError("需要同一场景的左右臂计划")
        return self._rpc("pair", left=(left.id, left_version), right=(right.id, right_version), dry_run=dry_run)

    def close(self):
        return self._rpc("close")


class _Track(_Reference):
    def attach(self, arm):
        return self._rpc("attach", arm=arm)

    def detach(self, arm):
        return self._rpc("detach", arm=arm)


class _Plan(_Reference):
    def execute(self, version):
        """Execute the checked opening and approach. Never auto-close or lift."""
        return self._rpc("execute", version=version)
