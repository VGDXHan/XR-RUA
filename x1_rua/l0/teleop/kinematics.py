"""Validate joint vectors exchanged with the controller."""

import numpy as np


def vector(value, length=6):
    result = np.asarray(value, dtype=float)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f"expected {length} finite values")
    return result
