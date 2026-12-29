"""X1 gripper contact, joint feedback freshness and end-of-motion settling."""

import time
from itertools import pairwise

import numpy as np

from ..config import GRIPPER_FULL_OPEN, HZ
from ..l0.device import checkpoint

FEEDBACK_WAIT_S = 0.30
SETTLE_RAD = 0.01
EFFORT_THRESHOLD = 0.3  # resistance that proves contact
KEPT_THRESHOLD = 0.15  # below it a body that was felt is gone. A soft cup settles at 0.25, an empty hand at rest stays under 0.1


def gripper_contact(goal, real, frames, changed_at, threshold=EFFORT_THRESHOLD):
    """Negative effort resists closing. Neither end stop proves contact with an object."""
    if real <= 0.05 or real > 0.92:
        return False
    if len(frames) < 3 or frames[0].received < changed_at or goal > real + 0.02:
        return None
    openings = [f.position / GRIPPER_FULL_OPEN for f in frames]
    if any(not 0.05 < ratio <= 0.92 for ratio in openings):
        return None
    if any(b > a + 0.02 for a, b in pairwise(openings)):
        return None
    if any(f.effort is None for f in frames):
        return None
    loaded = [f.effort < -threshold for f in frames]
    if all(loaded):
        return True
    return None if any(loaded) else False


class FeedbackClock:
    """Check source freshness independently of arm movement."""

    def __init__(self):
        self.stamp = None
        self.changed_at = None

    def check(self, side, sample):
        stamp = sample.source_timestamp_ns
        now = time.monotonic()
        if self.stamp is not None and (stamp is None or stamp < self.stamp):
            raise RuntimeError(f"{side} 关节反馈时间戳回退")
        if stamp is None or stamp != self.stamp:
            self.stamp, self.changed_at = stamp, now
            return True
        if now - self.changed_at >= FEEDBACK_WAIT_S:
            raise RuntimeError(f"{side} 关节反馈时间戳未更新")
        return False


def settle(device, paths, cancel, clocks):
    """Briefly allow the final reading to settle without judging pose accuracy."""
    # The offline backend advances virtual time during wait(), independently of CPU speed.
    now = getattr(cancel, "monotonic", time.monotonic)
    for side, path in paths.items():
        deadline = now() + FEEDBACK_WAIT_S
        while True:
            checkpoint(cancel)
            sample = device.joint_feedback(side)
            if clocks[side].check(side, sample) and np.max(np.abs(sample.joints - path[-1])) <= SETTLE_RAD:
                break
            remaining = deadline - now()
            if remaining <= 0:
                break
            cancel.wait(min(1 / HZ, remaining))


def confirm_rest(device, arms, cancel, *, timeout=0.8):
    """Confirm rest from consecutive new source samples, including after an interrupted stream."""
    last = {}
    counts = dict.fromkeys(arms, 0)
    clocks = {arm: FeedbackClock() for arm in arms}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        checkpoint(cancel)
        for arm, clock in clocks.items():
            sample = device.joint_feedback(arm)
            if not clock.check(arm, sample):
                continue
            current = sample.joints
            stable = arm in last and np.max(np.abs(current - last[arm])) < 0.02 / HZ
            counts[arm] = counts[arm] + 1 if stable else 0
            last[arm] = current.copy()
        if all(n >= 6 for n in counts.values()):
            return device.state()
        cancel.wait(1 / HZ)
    raise ValueError("未确认关节停稳")
