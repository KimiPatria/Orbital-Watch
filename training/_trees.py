"""sklearn boosted trees -> flat arrays for backend/app/ml/trees.py."""
from __future__ import annotations

import numpy as np


def export_trees(models: list) -> dict:
    """sklearn's boosted trees as flat arrays (its node table is private API;
    `final` checks the export against sklearn's own scores)."""
    out: dict = {k: [] for k in ("root", "feature", "threshold", "nan_left", "left", "right", "value")}
    for m in models:
        for (tree,) in m._predictors:
            base, n = len(out["left"]), tree.nodes
            leaf = n["is_leaf"].astype(bool)
            out["root"].append(base)
            out["feature"] += n["feature_idx"].tolist()
            # full precision: split points are data values, and a rounded one flips branches
            out["threshold"] += [0.0 if x else float(v) for x, v in zip(leaf, n["num_threshold"])]
            out["nan_left"] += n["missing_go_to_left"].astype(bool).tolist()
            out["left"] += np.where(leaf, -1, n["left"].astype(int) + base).tolist()
            out["right"] += np.where(leaf, -1, n["right"].astype(int) + base).tolist()
            out["value"] += [float(f"{v:.6g}") for v in n["value"]]
    return {**out, "baseline": float(np.mean([m._baseline_prediction for m in models])), "models": len(models)}
