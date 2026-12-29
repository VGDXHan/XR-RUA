"""Shared X1 fingertip calibration, metres. Independent of the SDK's ratio scale."""

from itertools import pairwise

# Measured on the left gripper, assuming symmetric jaws.
# Columns: command, measured SDK position / 1.53, pad-to-pad gap.
POINTS = (
    (0.25, 0.24596444921555863, 0.043),
    (0.50, 0.49753874735115400, 0.080),
    (0.75, 0.74587179944406150, 0.110),
)
SIM_STROKE = 0.0975
MAX_WIDTH = POINTS[-1][2]
GRASP_MARGIN = 0.008
_SEGMENTS = tuple(pairwise(((0., 0., 0.), *POINTS)))


def _interpolate(value, source, target):
    """Piecewise linear between measured points, using the last slope above them."""
    for left, right in _SEGMENTS:
        if value <= right[source]:
            break
    fraction = (value - left[source]) / (right[source] - left[source])
    return left[target] + fraction * (right[target] - left[target])


def width(ratio, *, command=False):
    """Estimate geometry. Outside calibration only use the extrapolation for envelopes."""
    if not 0 <= ratio <= 1:
        raise ValueError("开度比例须在 0 到 1 之间")
    return _interpolate(ratio, 0 if command else 1, 2)


def measured_width(ratio):
    """Report only within measured limits. Do not imply a calibrated end stop."""
    return width(ratio) if POINTS[0][1] <= ratio <= POINTS[-1][1] else None


def available(ratio):
    # An uncalibrated small opening cannot be relied upon for insertion.
    return min(width(ratio), MAX_WIDTH) if ratio >= POINTS[0][1] else 0.0


def command_for(required, *, extra=0.0):
    if not 0 < required <= MAX_WIDTH + 1e-12:
        raise ValueError(f"需净宽 {required*1000:.1f} mm，超出张爪标定上限 {MAX_WIDTH*1000:.0f} mm")
    gap = min(MAX_WIDTH, max(POINTS[0][2], required + extra))
    # Check the rounded tick in width space to avoid advancing a full tick
    # when the inverse of an exact command lands just above an integer.
    ticks = round(_interpolate(gap, 2, 0) * 1000)
    if width(ticks / 1000, command=True) < gap:
        ticks += 1
    return ticks / 1000


def grip_command(size, *, squeeze=0.0015):
    """Command that closes slightly past a body of this width."""
    return round(_interpolate(min(MAX_WIDTH, max(POINTS[0][2], size - squeeze)), 2, 0), 3)


def command_at(gap):
    """The command for a gap, unrounded, so that a slow closing stays even."""
    return _interpolate(gap, 2, 0)


def planned_ratio(command):
    """Represent a calibrated command in a planning row of expected feedback ratios."""
    return _interpolate(min(POINTS[-1][0], max(POINTS[0][0], command)), 0, 1)
