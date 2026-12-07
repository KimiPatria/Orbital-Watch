"""Boosted trees exported from sklearn to flat arrays, scored in numpy (inference
only; the export is training/_trees.py)."""
from __future__ import annotations

import numpy as np


def tree_scores(t: dict, x: np.ndarray) -> np.ndarray:
    """Sum of every tree's leaf over the rows of x, plus the baseline."""
    node = np.tile(t["root"], (len(x), 1))
    row = np.arange(len(x))[:, None]
    while True:
        leaf = t["left"][node] < 0
        if leaf.all():
            break
        v = x[row, t["feature"][node]]
        go_left = np.where(np.isnan(v), t["nan_left"][node], v <= t["threshold"][node])
        node = np.where(leaf, node, np.where(go_left, t["left"][node], t["right"][node]))
    return t["baseline"] + t["value"][node].sum(1) / t["models"]
