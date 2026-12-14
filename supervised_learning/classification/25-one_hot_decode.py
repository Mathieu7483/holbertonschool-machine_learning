#!/usr/bin/env python3
"""Module defining one_hot_decode function."""

import numpy as np


def one_hot_decode(one_hot):
    """Convert a one-hot matrix into a vector of numeric labels."""
    if not isinstance(one_hot, np.ndarray) or one_hot.ndim != 2:
        return None
    if one_hot.shape[0] == 0 or one_hot.shape[1] == 0:
        return None

    return np.argmax(one_hot, axis=0)
