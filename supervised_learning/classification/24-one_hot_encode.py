#!/usr/bin/env python3
"""Module defining one_hot_encode function."""

import numpy as np


def one_hot_encode(Y, classes):
    """Convert a numeric label vector into a one-hot matrix."""
    if not isinstance(Y, np.ndarray) or Y.ndim != 1 or Y.size == 0:
        return None
    if not np.issubdtype(Y.dtype, np.integer):
        return None
    if not isinstance(classes, int) or isinstance(classes, bool):
        return None
    if classes <= np.max(Y):
        return None

    m = Y.shape[0]
    one_hot = np.zeros((classes, m), dtype=float)
    one_hot[Y, np.arange(m)] = 1.0
    return one_hot
