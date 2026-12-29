"""Close a hand until it feels what it takes, and let go as gently. How wide a thing was fitted does not matter."""

import numpy as np

from ..config import HZ
from ..l0 import aperture
from ..l1.robot import holding

SPEED = 0.08  # metres a second, the same all the way. Much slower and the fingers stick and jump
FELT = 0.6  # low-passed resistance at which the hand stops, in the gripper's own unit. In the air it stays below 0.14.
# Soft cups that gave 0.4 were held with 0.1 to 0.3 afterwards, those that gave 0.6 with 0.4
SMOOTH_S = 0.05
SETTLE_S, ENOUGH, MORE_M = 0.3, 0.3, 0.01  # so long after the stop a hand that feels less closes on, once, by this at most
REST_S = 0.2  # the hand is about 0.1 s behind its setpoints
HOLD_MM = 3  # the hand moves about this far while its report is under way
NARROWEST = aperture.POINTS[0][2]  # the smallest calibrated gap


class Closing:
    """Gripper setpoints that end where the body is felt. The execution loop owns it while it runs."""

    def __init__(self, *, threshold=FELT, hold_mm=HOLD_MM):
        self.threshold = threshold
        self.hold_m = hold_mm / 1000
        self.steps, self.begin = [], 0
        self.felt = self.resting = False
        self.again = True
        self.level = self.at = None

    def __float__(self):
        return float(self.steps[-1])

    @staticmethod
    def _down(command, most=1.0):
        begin = aperture.width(command, command=True)
        end = min(begin, max(NARROWEST, begin - most))  # close never opens a hand already below calibration
        return [aperture.command_at(gap) for gap in (*np.arange(begin, end, -SPEED / HZ)[1:], end)]

    def plan(self, limited, previous, start):
        """All setpoints from the present opening to the narrowest gap at one speed. `limited` is the allowed speed."""
        self.steps, self.begin = [None] * start, start
        for command in self._down(previous):
            previous = limited(previous, command)
            self.steps.append(previous)
        return self.steps

    def _push(self, frames, ratio, tick):
        if not frames or frames[-1].effort is None:
            return 1.0 if holding(self.steps[tick - 1], ratio) is True else 0.0  # no effort is measured in simulation
        for frame in frames:
            push = -frame.effort
            if self.at is None:
                self.at, self.level = frame.received, push
            elif frame.received > self.at:
                self.level += (push - self.level) * (1 - np.exp(-(frame.received - self.at) / SMOOTH_S))
                self.at = frame.received
        return self.level

    def feel(self, frames, ratio, tick):
        """Stop where the hand is once there is resistance. The setpoints run 8 mm ahead of it.

        The grasp counts from then on. A soft body gives way a little after that, so the hand looks once more while the
        arm already goes on.
        """
        if tick <= self.begin or tick >= len(self.steps):
            return
        push = self._push(frames, ratio, tick)
        if self.resting:
            if tick == len(self.steps) - 1 and push < ENOUGH and self.again:
                self.again = self.resting = False
                self.steps += self._down(self.steps[-1], MORE_M)
        elif push > self.threshold:
            self.felt = self.resting = True
            stop = aperture.command_at(max(aperture.width(ratio) - self.hold_m, NARROWEST))
            self.steps[tick:] = [max(stop, self.steps[tick - 1])] * round(SETTLE_S * HZ)


class Release:
    """Gripper setpoints that open a hand around what it holds, as fast as it closes."""

    def __init__(self, goal):
        self.goal = goal

    def __float__(self):
        return float(self.goal)

    def plan(self, limited, previous, start):
        gaps = np.arange(aperture.width(previous, command=True), aperture.width(self.goal, command=True), SPEED / HZ)[1:]
        rest = [self.goal] * round(REST_S * HZ)
        return [None] * start + [aperture.command_at(gap) for gap in gaps] + rest

    def feel(self, frames, ratio, tick):
        pass
