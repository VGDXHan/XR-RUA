"""X1 robot proxy. Calls go to the host and return plain robot.results objects.
In lift_link, +x is forward, +y left and +z up. Use metres and degrees.
"""

from __future__ import annotations

from typing import Any, Callable


class RobotError(Exception):
    """A robot call could not be carried out; the message says why."""


class NotExecuted(RobotError):
    """A motion that cannot be done as asked (out of reach, below the table top, no clear path):
    nothing moved; the message gives the reason and nearby poses that are reachable."""


class Blocked(RobotError):
    """An explicit motion block. Ordinary X1 pose errors alone do not raise this."""


class Dropped(RobotError):
    """What the gripper held slipped out while a goto carried it (not in the last 2 cm of a descent):
    the rest of the motion and of the cell were skipped; the message is the Move."""


class Robot:
    def __init__(self, call: Callable[[str, tuple, dict], Any]):
        self._call = call

    # -- motion (uses the step budget) -----------------------------------------------------------
    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             path="auto", dry_run=False, contact=False, gentle=False, initial=False):
        """Move the centre between the pads of the left or right arm. Use xyz or an offset by.
        Unspecified angles keep their measured values. Pitch 0 is level, 90 down. Positive yaw turns left.
        grip starts changing at the start of motion. Use gripper() after arrival to release.
        'auto' and 'line' plan a line. 'swing' interpolates joints. gentle or contact slows the approach.
        initial=True targets the session starting joints. dry_run checks the active scene if present.
        After motion .reached is None. Check .at, .angles, .err_mm and .err_deg even if .ok is True."""
        return self._call("goto", (arm, xyz), dict(initial=initial, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip,
                                                    path=path, dry_run=dry_run, contact=contact, gentle=gentle))

    def gripper(self, arm, opening):
        """Open or close a gripper: 'open', 'close' or 0..1 (1 = fully open, ~8.9 cm gap).
        Returns a Grip (.opening, .width_m, .holding: True, False, or None when the fingers did not
        close).  Closing keeps squeezing until changed.  An open of a gripper that holds something
        that stops well short, less than 2 cm wider than what it held, raises Blocked (it may still
        be caught between the fingers)."""
        return self._call("gripper", (arm, opening), {})

    def wait(self, n):
        """Hold everything still for n steps (one step = 0.04 s of simulated time), n <= 200."""
        return self._call("wait", (n,), {})

    # -- perception (free: no steps) -------------------------------------------------------------
    def find(self, cam="head", text=None, *, at=None, points=None, labels=None, box=None):
        """Outline objects in one camera's current picture with SAM3.

        text: a short noun phrase ('red cup'); returns every instance found, best first.
        at=(x, y): the object under that pixel.  points=[(x, y), ...] with labels=[1, 0, ...]
        (1 = on the object, 0 = not on it).  box=(x0, y0, x1, y1).  Returns a list of Mask.
        """
        return self._call("find", (cam, text), dict(at=at, points=points, labels=labels, box=box))

    def measure(self, target, *, cams="auto"):
        """Measure an object in 3-D from the cameras that see it.

        target: text ('red cup'), a Mask, (cam, (x, y)), a list of Masks of the same object in
        different cameras, or a Thing measured before (re-measured where it is now).
        cams: 'auto' (all cameras that see it) or a list of camera names.  Returns a Thing
        (.center, .top, .size, .grip_yaw, .on_z, .views).
        """
        return self._call("measure", (target,), dict(cams=cams))

    def to_world(self, cam, xy, *, z=None, pair=None):
        """The world point seen at pixel ``xy`` of camera ``cam``.

        Default: the surface under the pixel - matched between two cameras' pictures where it has
        texture, else on the measured object outlined there, else on the table; the Spot says which.
        z=0.80: where the pixel's ray meets the plane z = 0.80.
        pair=(cam2, (x2, y2)): triangulate with the same point seen in a second camera.
        Returns a Spot (.xyz, .source, .warning).
        """
        return self._call("to_world", (cam, xy), dict(z=z, pair=pair))

    def to_pixel(self, xyz, cam="head"):
        """Pixel (x, y) where world point ``xyz`` appears in ``cam``, or None if out of view."""
        return self._call("to_pixel", (xyz, cam), {})

    # -- reading ---------------------------------------------------------------------------------
    @property
    def task(self):
        """User instruction and starting poses."""
        return self._call("task", (), {})

    def state(self):
        """Read .left and .right. Each arm has .at, .angles, .joints (rad), .gripper, .goal,
        .effort (signed or None) and .holding (estimated contact, False or unknown)."""
        return self._call("state", (), {})

    def image(self, cam="head"):
        """The current RGB picture of a camera as a numpy array (H, W, 3), uint8."""
        return self._call("image", (cam,), {})

    def look(self, cams="head", *, grid=False, marks=None, masks=None, crop=None, zoom=None,
             tile=False, note=None):
        """Attach the current picture(s) to this cell's result, so you can see them.

        cams: a camera name or a list ('head', 'left_wrist', 'right_wrist'); 'all' = the three.
        grid=True: coordinate grid with pixel labels.  marks: points to draw, each (x, y) or
        (x, y, 'label'), or world points as ('world', (x, y, z), 'label').  masks: Masks or Things
        to outline.  crop=(x0, y0, x1, y1) and zoom (e.g. 3): enlarge a region; labels keep the
        full picture's pixel coordinates.  tile=True: the cameras side by side in one image (one
        image of the budget).  Pictures are taken at the moment of the call.
        """
        return self._call("look", (cams,), dict(grid=grid, marks=marks, masks=masks, crop=crop, zoom=zoom,
                                                tile=tile, note=note))

    def camera(self, cam="head"):
        """Camera model: focal length (px), image centre, pose in the world now."""
        return self._call("camera", (cam,), {})

    @property
    def things(self):
        """Every object measured so far in this episode (latest measurement of each)."""
        return self._call("things", (), {})

    def __repr__(self) -> str:
        return ("robot: goto, gripper, wait | find, measure, to_world, to_pixel | "
                "task, state, image, look, camera, things")
