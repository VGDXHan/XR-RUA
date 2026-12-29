"""Notice while a hand carries something that it has lost its hold. Only the resistance of the gripper decides."""

from threading import Event, Thread
from time import monotonic

from ..l1.feedback import KEPT_THRESHOLD

LOST_S = 0.3  # held bodies stayed under the threshold for 0.05 s at most, lost ones for 0.7 s and more
PERIOD = 0.02  # the gripper reports every 0.05 s


def same_grasp(previous, current):
    """Refining the geometry of a held object does not interrupt its effort history."""
    return previous is current or (
        hasattr(previous, "binding_id") and previous.binding_id == getattr(current, "binding_id", None)
    )


class Slip:
    """One hold. True once when the resistance has been too low for too long, and again only after it was back."""

    def __init__(self):
        self.since = None
        self.told = False

    def __call__(self, at, effort):
        if -effort >= KEPT_THRESHOLD:
            self.since, self.told = None, False
            return False
        if self.since is None:
            self.since = at
        if self.told or at - self.since <= LOST_S:
            return False
        self.told = True
        return True


class SlipWatch:
    """Reads the grippers of the hands that hold something. `lost(arm, resistance)` is called from its own thread."""

    def __init__(self, device, scene, lost, *, unavailable=None):
        self.device, self.scene, self.lost = device, scene, lost
        self.unavailable = unavailable
        self.missing = set()
        self.opening = set()  # hands that let go on purpose
        self.holds = {}  # per arm the hold, its judge and the time up to which frames were read
        self.over = Event()
        self.thread = Thread(target=self._run, name="station-slip", daemon=True)
        self.thread.start()

    def close(self):
        self.over.set()
        self.thread.join()

    def look(self, arm, held):
        if held is None or arm in self.opening:
            self.holds.pop(arm, None)
            return
        if arm not in self.holds or not same_grasp(self.holds[arm][0], held):
            self.holds[arm] = [held, Slip(), monotonic()]
        hold = self.holds[arm]
        for frame in self.device.gripper_frames(arm):
            if frame.effort is None or frame.received <= hold[2]:
                continue
            hold[2] = frame.received
            if hold[1](frame.received, frame.effort):
                self.lost(arm, -frame.effort)

    def _run(self):
        while not self.over.wait(PERIOD):
            held = self.scene.held.copy()
            for arm in {*held, *self.holds}:
                try:
                    self.look(arm, held.get(arm))
                    self.missing.discard(arm)
                except RuntimeError as exc:  # the executor reports failures while moving
                    if self.unavailable and arm not in self.missing:
                        self.missing.add(arm)
                        self.unavailable(arm, str(exc))
