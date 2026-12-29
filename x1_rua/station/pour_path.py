"""Change the tilt and brake along a reviewed pour trajectory."""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from ..config import HZ
from ..l0.joint_planner import A_MAX, MAX_SECONDS, V_MAX, _rate_ratio
from ..l1.follow import BRAKE, LivePath
from .coordinator import Retraced

# Limit each extension to one geometric step. At 50 Hz this allows 20 new
# targets before accounting for the remaining travel during reversal.
STEP = np.radians(3)
PROBE_RATE = np.radians(7.5)
PROBE_TICKS = round(STEP * HZ / PROBE_RATE)
DEFAULT_OUTWARD_SPEED = 0.85 * 1.5  # 50% faster than the previous default


class PourPath(LivePath):
    def __init__(self, rows):
        super().__init__(rows, None, None)
        self.braking = False

    def brake(self):
        """Called by the observer. The writer only reads snapshots and marks sent ticks."""
        with self._lock:
            if self.braking:
                return
            self.braking = True
            rows = self._rows
            if self.sent < 0:
                self._rows = np.repeat(rows[:1], 2, axis=0)
                return

        # The first unsent row may already be in the writer's snapshot. Keep it
        # exactly, then reduce progress to zero. A shorter remaining path already
        # comes to rest sooner. Include the splice and the final hold in the rates.
        samples = np.arange(len(rows))
        ticks = BRAKE
        while (start := self.sent + 1) + ticks < len(rows):
            at = start - 1 + np.cumsum(np.linspace(1, 0, ticks))
            tail = np.column_stack([np.interp(at, samples, q) for q in rows.T])
            if _rate_ratio(np.vstack((rows[start - 1], tail))) > 1:
                ticks += 1
            elif self.splice(start, tail):
                return


def _smooth(cursor):
    """Average path progress, not joint angles. A reversal takes one braking interval."""
    return np.convolve(np.pad(cursor, (BRAKE - 1, BRAKE), mode="edge"), np.ones(BRAKE) / BRAKE, "valid")


def _sample(rows, indices, at):
    return np.column_stack([np.interp(at, indices, q) for q in rows.T])


def pace_for_return(rows, planned, angles, previous=None, cruise=None):
    """Cruise at the same tilt per tick on both sides of the lip check, then retrace at 1.5x."""
    delta = np.abs(np.diff(angles))
    distance = np.r_[0., np.cumsum(delta)]
    groups = round(len(delta) / (3 * DEFAULT_OUTWARD_SPEED))
    ramp = 1.5 * BRAKE  # one braking interval on the faster return
    if cruise is not None:
        # Match the pretilt speed by adjusting the duration of the ramps.
        groups = max(groups, int(np.ceil((distance[-1] / cruise + BRAKE) / 3)))
        ramp = 3 * groups - distance[-1] / cruise
    ramp = min(ramp, 3 * groups / 2)
    cruise = distance[-1] / (3 * groups - ramp)

    # Invert a trapezoidal tilt profile to assign each reviewed pose its time.
    edge = np.minimum(distance, distance[-1] - distance) / cruise
    time = np.where(edge < ramp / 2, np.sqrt(2 * ramp * edge), edge + ramp / 2)
    clock = np.where(distance < distance[-1] / 2, time, 3 * groups - time)
    # A rim correction can translate the upright vessel. Blend in the original
    # timing where cruising by angle alone would exceed joint speed limits.
    joint_ticks = np.max(np.abs(np.diff(rows, axis=0)), axis=1) * HZ / V_MAX
    align = uniform_filter1d((delta < joint_ticks * cruise).astype(float), BRAKE)
    indices = np.r_[0., np.cumsum(np.diff(clock) * (1 - align) + align)]
    after = rows[0] if previous is None else Retraced.back(previous)[0]
    while 3 * groups <= MAX_SECONDS * HZ:
        at = np.linspace(0, indices[-1], 3 * groups + 1)
        outward = _sample(rows, indices, at)
        ratio = _rate_ratio(np.vstack((outward[0], outward, Retraced.back(outward), after)))
        if ratio <= 1:
            return outward, _sample(planned, indices, at), cruise * indices[-1] / (3 * groups)
        groups = int(np.ceil(groups * ratio))
    raise ValueError("轨迹无法满足速度和加速度限制")


class LevelPath(LivePath):
    """One stream from the lip check to the maximum reviewed tilt. The observer moves its endpoint."""

    def __init__(self, rows, angles, target, ticks, *, probe=False, rate=np.inf):
        super().__init__(rows, None, None)
        self.guide = rows
        self.indices = np.arange(len(rows))
        self.angles = np.maximum.accumulate(angles)
        # Bound the second joint difference even when changing from full forward to full reverse.
        step = np.max(abs(np.diff(rows, axis=0)))
        bend = np.max(abs(np.diff(rows, n=2, axis=0)))
        self.speed = min(1., V_MAX / (HZ * step), A_MAX / (HZ**2 * (bend + 2 * step / BRAKE)))
        # Probe by actual tilt distance. The reviewed guide already eases into motion.
        delta = np.abs(np.diff(angles))
        self.probe_clock = np.r_[0., np.cumsum(np.maximum(1 / self.speed, HZ * delta / PROBE_RATE))]
        # Keep the conservative slew limit for closed-loop corrections after handoff.
        slope = maximum_filter1d(delta, 2 * BRAKE + 1)
        self.clock = np.r_[0., np.cumsum(np.maximum(1 / self.speed, HZ * slope / rate))]
        self.ticks = ticks
        self.deadline = int(np.ceil(self.clock[-1])) + ticks
        self.cursor = np.zeros(1)
        self.at = self.cursor
        self._move(target, probe)

    @property
    def returning(self):
        return self.sent + 1 >= self.back

    @property
    def handoff(self):
        """Continue from the in-flight setpoint, not an exposure taken several ticks ago."""
        return float(np.interp(self.cursor[min(self.sent + 1, self.back - 1)], self.indices, self.angles))

    def _publish(self, forward):
        """Always include the turn back to the lip-check position, even if no more images arrive."""
        self.back = len(forward)
        n = int(np.ceil(forward[-1] / self.speed))
        reverse = np.maximum(0., forward[-1] - self.speed * np.arange(1, n + 1))
        self.cursor = np.r_[forward, reverse]
        self.at = _smooth(self.cursor)
        self._rows = _sample(self.guide, self.indices, self.at)

    def _probe_window(self, prefix, points):
        """Limit travel from the last command through the peak of the smoothed reversal."""
        sent = self.at[max(0, self.sent)]
        limit = np.interp(sent, self.indices, self.angles) + STEP
        # Each return sample replaces the oldest term of the moving average.
        # The mean peaks when the descending return first falls below that term.
        history = np.pad(prefix, (BRAKE - 1, 0), mode="edge")[1 - BRAKE:]
        windows = np.lib.stride_tricks.sliding_window_view(np.r_[history, points], BRAKE)
        reverse = points[:, None] - self.speed * np.arange(1, BRAKE + 1)
        peaks = np.maximum(windows, reverse).mean(axis=1)
        return points[:np.searchsorted(np.interp(peaks, self.indices, self.angles), limit, side="right")]

    def _move(self, target, probe=False):
        first = self.sent + 2
        prefix = self.cursor[:first]
        start = prefix[-1]
        end = start if target is None else np.interp(target, self.angles, self.indices)
        if end >= start:
            clock = self.probe_clock if probe else self.clock
            t = np.interp(start, self.indices, clock)
            count = int(np.ceil(np.interp(end, self.indices, clock) - t))
            if probe:
                count = min(count, PROBE_TICKS)
            points = np.interp(t + np.arange(1, count + 1), clock, self.indices)
            points = np.minimum(end, points)
            if probe and count:
                points = self._probe_window(prefix, points)
        else:
            points = np.maximum(end, start - self.speed * np.arange(1, int(np.ceil((start - end) / self.speed)) + 1))
        # No blind dwell. Only time at a commanded steady tilt counts against the hold budget.
        used = np.count_nonzero(np.diff(prefix) == 0)
        hold = 0 if probe else max(0, self.ticks - used)
        self._publish(np.r_[prefix, points, np.full(hold, end)][:self.deadline + 1])

    def aim(self, target):
        """Keep the writer's in-flight sample. A return is irrevocable."""
        with self._lock:
            if not self.returning:
                self._move(target)

    def probe(self):
        """Continue the reviewed sweep by one observation window, never restart a return."""
        with self._lock:
            if not self.returning:
                self._move(self.angles[-1], probe=True)
                return float(np.interp(self.cursor[self.back - 1], self.indices, self.angles))

    def brake(self):
        """Switch directly to the return ramp. Smooth across the turn, without a settle at peak tilt."""
        with self._lock:
            if not self.returning:
                self._publish(self.cursor[:self.sent + 2])

    def return_seconds(self, onset):
        """Time to retreat along the checked joint path to the observed onset of flow."""
        cutoff = np.interp(onset, self.angles, self.indices)
        remaining = max(0., self.cursor[min(self.sent + 1, self.back - 1)] - cutoff)
        return (BRAKE / 2 + remaining / self.speed) / HZ

    def held(self, count):
        return int(np.count_nonzero(np.diff(self.cursor[:min(count, self.back)]) == 0))

    def outward(self, deviations):
        """A single outward sweep to the last command. Never re-pour by reversing corrections or holds."""
        sent = self.at[:len(deviations)]
        count = int(np.ceil(sent[-1] / self.speed))
        if not count:
            return self.guide[:1], deviations[-1:]
        at = _smooth(np.linspace(0, sent[-1], count + 1))
        at[-1] = sent[-1]
        order = np.argsort(sent, kind="stable")
        off = _sample(np.asarray(deviations)[order], sent[order], at)
        return _sample(self.guide, self.indices, at), off
