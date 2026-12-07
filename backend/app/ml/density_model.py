"""The learned density correction, served in numpy (docs/density.md).

A small network (three seeds, averaged) predicts `ln(rho_true / rho_app)` from the
inputs in `density_features`. It was trained on ESA Swarm densities from 2014-2022,
chosen on 2023, and tested once on 2024 onward, where it halved the app model's error.
Its 1-sigma band per Ap level comes from 2023 residuals and covered 68.4% on test.

It is valid only inside the altitudes Swarm flew (`alt_km` in the artifact); outside,
`covers` is False and callers keep `atmosphere.density_kg_m3`. The artifact also
carries the app model's own measured band, so an in-range fallback can state its
true error instead of the assumed one.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from .artifacts import ARTIFACT_DIR
from .density_features import FEATURES

ARTIFACT = "density_model.json"


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


class DensityModel:
    def __init__(self, art: dict):
        if art.get("features") != FEATURES:
            raise ValueError("density artifact features do not match density_features.FEATURES")
        self.art = art
        self.mu = np.asarray(art["mu"], float)
        self.sd = np.asarray(art["sd"], float)
        self.nets = [[(np.asarray(l["w"], float), np.asarray(l["b"], float)) for l in net] for net in art["nets"]]
        self.alt_lo, self.alt_hi = (float(v) for v in art["alt_km"])
        self.bands = art["bands"]

    def covers(self, alt_km: float) -> bool:
        return self.alt_lo <= alt_km <= self.alt_hi

    def predict(self, X: np.ndarray) -> np.ndarray:
        """ln(rho_true / rho_app) per row."""
        z = (np.atleast_2d(X) - self.mu) / self.sd
        out = []
        for net in self.nets:
            h = z
            for i, (w, b) in enumerate(net):
                h = h @ w.T + b
                if i < len(net) - 1:
                    h = _silu(h)
            out.append(h[:, 0])
        return np.mean(out, axis=0)

    def sigma(self, ap: float, which: str = "learned") -> float:
        """Measured 1-sigma error (log, ~fractional) of the learned model or of the
        app model (`which="app"`) at this Ap level."""
        for b in self.bands[which]:
            if b["ap_lo"] <= ap < (b["ap_hi"] if b["ap_hi"] is not None else math.inf):
                return float(b["half_width"])
        return float(self.bands[which][-1]["half_width"])


@lru_cache(maxsize=1)
def load_density_model() -> DensityModel | None:
    path = Path(ARTIFACT_DIR) / ARTIFACT
    if not path.exists():
        return None
    return DensityModel(json.loads(path.read_text()))
