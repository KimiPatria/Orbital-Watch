"""Risk forecaster, inference only: the chance that an encounter's final collision
probability ends at or above 1e-6, and the 10/50/90% quantiles of its final log10 Pc,
from the warnings so far. Trained on ESA's 2015-2019 conjunction messages with
scale-free inputs (risk_features.py); protocol and results in docs/risk-forecast.md.

The artifact holds a causal transformer (numpy mirror of training/risk_model.py),
boosted trees (trees.py), or both, averaged."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..core.config import ARTIFACT_DIR
from .risk_features import PORTABLE, portable_rows
from .trees import tree_scores

ARTIFACT = "risk_model.json"
LEAD_DAYS = 2.0           # the model forecasts from warnings at least this far ahead
MAX_LEN = 32


def _norm(x, w, b):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5) * w + b


def net_last(p: dict, heads: int, x: np.ndarray) -> np.ndarray:
    """Head output [1 + 3] at the last warning of one sequence x [n, F]."""
    n = len(x)
    h = x @ p["inp.weight"].T + p["inp.bias"] + p["pos.weight"][:n]
    d = h.shape[-1]
    future = np.triu(np.ones((n, n), bool), 1)
    layer = 0
    while f"blocks.{layer}.qkv.weight" in p:
        q = {k[len(f"blocks.{layer}."):]: v for k, v in p.items() if k.startswith(f"blocks.{layer}.")}
        z = _norm(h, q["n1.weight"], q["n1.bias"]) @ q["qkv.weight"].T + q["qkv.bias"]
        qq, kk, vv = z.reshape(n, 3, heads, d // heads).transpose(1, 2, 0, 3)
        att = np.where(future, -1e9, qq @ kk.transpose(0, 2, 1) / math.sqrt(d // heads))
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        h = h + (att @ vv).transpose(1, 0, 2).reshape(n, d) @ q["out.weight"].T + q["out.bias"]
        y = np.maximum(_norm(h, q["n2.weight"], q["n2.bias"]) @ q["f1.weight"].T + q["f1.bias"], 0.0)
        h = h + y @ q["f2.weight"].T + q["f2.bias"]
        layer += 1
    return _norm(h, p["norm.weight"], p["norm.bias"])[-1] @ p["head.weight"].T + p["head.bias"]


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


class RiskForecaster:
    def __init__(self, art: dict):
        if art["inputs"] != PORTABLE:
            raise ValueError("risk artifact does not match the feature code: retrain")
        self.art = art
        self.nets = [{k: np.array(v) for k, v in n.items()} for n in art.get("nets", [])]
        self.trees = {k: [{a: np.array(b) for a, b in t.items()} for t in v] if isinstance(v, list)
                      else {a: np.array(b) for a, b in v.items()} for k, v in art.get("trees", {}).items()}

    def parts(self, x: np.ndarray) -> list[tuple[float, np.ndarray]]:
        """(P(high), quantiles) from each model in the artifact, for one sequence."""
        out = []
        if self.nets:
            raw = np.mean([net_last(p, self.art["heads"], x[-MAX_LEN:]) for p in self.nets], axis=0)
            q = np.concatenate([raw[1:2], raw[1:2] + np.cumsum(_softplus(raw[2:]))]) * 10
            out.append((1 / (1 + math.exp(-raw[0])), q))
        if self.trees:
            row = x[-1:]
            logit = float(tree_scores(self.trees["clf"], row)[0])
            q = np.sort([float(tree_scores(t, row)[0]) for t in self.trees["q"]])
            out.append((1 / (1 + math.exp(-logit)), q))
        return out

    def forecast(self, cdms: list[dict]) -> dict | None:
        """From warnings at least LEAD_DAYS before closest approach, oldest first."""
        early = [c for c in cdms if float(c["time_to_tca"]) >= LEAD_DAYS]
        if not early:
            return None
        parts = self.parts(portable_rows(early))
        p = float(np.mean([a for a, _ in parts]))
        q = np.mean([b for _, b in parts], axis=0)
        return {"p_high": p, "final_log_pc": {"q10": float(q[0]), "q50": float(q[1]), "q90": float(q[2])},
                "called_high": p >= self.art["threshold"], "warnings_used": len(early),
                "latest_log_pc": float(early[-1]["risk"]), "as_of": early[-1].get("update_epoch")}


@lru_cache(maxsize=1)
def load_forecaster() -> RiskForecaster | None:
    path = Path(ARTIFACT_DIR) / ARTIFACT
    return RiskForecaster(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None
