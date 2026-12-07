"""Sequence maneuver detector, inference only: a small transformer and boosted
trees, averaged, both run in numpy from one frozen JSON artifact
(`training/train_maneuver.py final`; protocol and results in docs/maneuver.md).

Two settings. A step with at least REVIEW_STEPS newer TLEs behind it is scored in
*review* (it sees them); a newer step is scored *live* (it sees only the past).
Each setting has its own trees and its own alarm threshold."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..astro.tle import ParsedTLE
from ..core.config import ARTIFACT_DIR
from .maneuver_features import N_INPUTS, RESIDUALS, WINDOW, series_steps, thin, window_inputs
from .trees import tree_scores

ARTIFACT = "maneuver_model.json"
MIN_STEPS = 8            # the shortest history the networks were trained on
REVIEW_STEPS = 4
BACK_STEPS = 4           # steps of history the trees see
MERGE_DAYS = 3.0         # closer alarms are one maneuver
MAX_STEP_DAYS = 4.0      # a longer gap between TLEs is outside the training data: not scored


def step_windows(d: dict, right: int, steps: np.ndarray | None = None) -> tuple[list, np.ndarray]:
    """One input window per step, ending `right` steps after it, and the step's
    place in it. Training scores with this same function."""
    n = len(d["dt"])
    xs, at = [], []
    for k in range(n) if steps is None else steps:
        end = min(k + right, n - 1) + 1
        a = max(0, end - WINDOW)
        xs.append(window_inputs(d["res"][a:end], d["dt"][a:end], d["orb"][a:end]))
        at.append(k - a)
    return xs, np.array(at, int)


def tree_rows(xs: list, at: np.ndarray, right: int) -> np.ndarray:
    """The same windows flattened for the trees; steps that do not exist are NaN."""
    rows = np.full((len(xs), (BACK_STEPS + 1 + right) * N_INPUTS), np.nan)
    for i, (w, k) in enumerate(zip(xs, at)):
        a, b = max(0, k - BACK_STEPS), min(len(w), k + right + 1)
        rows[i, (a - k + BACK_STEPS) * N_INPUTS:(b - k + BACK_STEPS) * N_INPUTS] = w[a:b].ravel()
    return rows


def alarms(t: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Step indices of separate alarms, strongest first (greedy suppression, so
    the alarms above any threshold are a prefix of this list)."""
    taken: list[int] = []
    free = np.isfinite(score)
    for k in np.argsort(-score, kind="stable"):
        if free[k]:
            taken.append(int(k))
            free &= np.abs(t - t[k]) > MERGE_DAYS
    return np.array(taken, int)


# ------------------------------------------------------------ networks ---
def _norm(x, w, b):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5) * w + b


def net_logits(p: dict, heads: int, x: np.ndarray, pad: np.ndarray) -> np.ndarray:
    """[B,n,N_INPUTS], pad [B,n] -> [B,n]. Mirrors training/maneuver_model.py."""
    b, n, _ = x.shape
    h = x @ p["inp.weight"].T + p["inp.bias"]
    i = np.arange(n)
    rel = i[None] - i[:, None] + WINDOW - 1
    d = h.shape[-1]
    layer = 0
    while f"blocks.{layer}.rel" in p:
        q = {k[len(f"blocks.{layer}."):]: v for k, v in p.items() if k.startswith(f"blocks.{layer}.")}
        z = _norm(h, q["n1.weight"], q["n1.bias"]) @ q["qkv.weight"].T + q["qkv.bias"]
        qq, kk, vv = z.reshape(b, n, 3, heads, d // heads).transpose(2, 0, 3, 1, 4)
        att = qq @ kk.transpose(0, 1, 3, 2) / math.sqrt(d // heads) + q["rel"][:, rel]
        att = np.where(pad[:, None, None], -1e9, att)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        h = h + (att @ vv).transpose(0, 2, 1, 3).reshape(b, n, d) @ q["out.weight"].T + q["out.bias"]
        y = np.maximum(_norm(h, q["n2.weight"], q["n2.bias"]) @ q["f1.weight"].T + q["f1.bias"], 0.0)
        h = h + y @ q["f2.weight"].T + q["f2.bias"]
        layer += 1
    return (_norm(h, p["norm.weight"], p["norm.bias"]) @ p["head.weight"].T + p["head.bias"])[..., 0]


# ------------------------------------------------------------ detector ---
class SequenceDetector:
    def __init__(self, art: dict):
        if art["inputs"] != [RESIDUALS, N_INPUTS, WINDOW]:
            raise ValueError("maneuver artifact does not match the feature code: retrain")
        self.art = art
        self.nets = [{k: np.array(v) for k, v in n.items()} for n in art["nets"]]
        self.trees = {m: {k: np.array(v) for k, v in t.items()} for m, t in art["trees"].items()}

    def parts(self, d: dict, mode: str, steps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(transformer logit, tree log-odds) per step."""
        right = REVIEW_STEPS if mode == "review" else 0
        xs, at = step_windows(d, right, steps)
        net, tree = [], []
        for i in range(0, len(xs), 256):
            part, a = xs[i:i + 256], at[i:i + 256]
            x = np.zeros((len(part), WINDOW, N_INPUTS))
            pad = np.ones((len(part), WINDOW), bool)
            for j, w in enumerate(part):
                x[j, :len(w)], pad[j, :len(w)] = w, False
            z = np.mean([net_logits(p, self.art["heads"], x, pad) for p in self.nets], axis=0)
            net.append(z[np.arange(len(part)), a])
            tree.append(tree_scores(self.trees[mode], tree_rows(part, a, right)))
        return np.concatenate(net), np.concatenate(tree)

    def scan(self, tles: list[ParsedTLE]) -> dict | None:
        """Maneuvers in one epoch-sorted history, or None when it is too short."""
        d = series_steps(thin(tles))
        n = len(d["dt"])
        if n < MIN_STEPS:
            return None
        margin = np.empty(n)   # score above its own setting's threshold
        review = np.arange(n) < n - REVIEW_STEPS
        for mode, mask in (("review", review), ("live", ~review)):
            if mask.any():
                net, tree = self.parts(d, mode, np.flatnonzero(mask))
                margin[mask] = (net + tree) / 2 - self.art["thresholds"][mode]
        margin[d["dt"] > MAX_STEP_DAYS] = np.nan
        found = sorted(int(k) for k in alarms(d["t1"], margin) if margin[k] >= 0)
        return {
            "t": d["t1"], "margin": margin, "review": review,
            "found": [{"after": d["t0"][k], "by": d["t1"][k], "da_km": float(d["res"][k, 0]),
                       "margin": float(margin[k]), "confirmed": bool(review[k]),
                       "real_share": self._real_share("review" if review[k] else "live", margin[k])}
                      for k in found],
        }

    def _real_share(self, mode: str, margin: float) -> float:
        """Share of alarms about this strong that were logged burns, on the 15 labelled satellites."""
        bins = self.art["real_share"][mode]
        return next(b["share"] for b in reversed(bins) if margin >= b["from"])


@lru_cache(maxsize=1)
def load_detector() -> SequenceDetector | None:
    path = Path(ARTIFACT_DIR) / ARTIFACT
    return SequenceDetector(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None
