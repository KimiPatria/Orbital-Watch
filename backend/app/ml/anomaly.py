"""Maneuver / anomaly detector — inference only.

Consecutive TLEs of a quiet object drift smoothly; a maneuver shows up as
a jump in the per-day element rates. The artifact holds robust per-regime
statistics (median + MAD scale learned offline from the TLE archive) and
a decision threshold. Score = largest robust z-score across features."""
from __future__ import annotations

import numpy as np

from ..astro.tle import ParsedTLE
from .artifacts import load_anomaly_artifact
from .features import ANOMALY_FEATURES, anomaly_pair_features, regime_of

# In-plane features: a genuine burn moves these first.
_IN_PLANE = {"dn_rev_day2", "de_per_day"}


class ManeuverDetector:
    def __init__(self, artifact: dict | None = None):
        self.art = artifact or load_anomaly_artifact()
        if self.art.get("features") != ANOMALY_FEATURES:
            raise ValueError("Anomaly artifact feature list doesn't match code — retrain.")
        self.regimes = self.art["regimes"]
        self.threshold = float(self.art["threshold"])

    @property
    def provenance(self) -> dict:
        return {
            "artifact": self.art.get("_artifact_file"),
            "data_source": self.art.get("data_source"),
            "trained_at": self.art.get("trained_at"),
            "n_samples": self.art.get("n_samples", 0),
            "threshold": self.threshold,
        }

    def score_pair(self, prev: ParsedTLE, cur: ParsedTLE) -> dict | None:
        """Score one consecutive-TLE pair. Returns None if unusable, else
        {'score', 'flag', 'kind', 'z': {feature: z}}."""
        feats = anomaly_pair_features(prev, cur)
        if feats is None:
            return None
        reg = regime_of(feats["perigee_alt_km"], self.regimes)
        center = np.asarray(reg["center"], float)
        scale = np.asarray(reg["scale"], float)
        x = np.array([feats[name] for name in ANOMALY_FEATURES])
        z = (x - center) / scale
        abs_z = np.abs(z)
        score = float(abs_z.max())
        top = ANOMALY_FEATURES[int(abs_z.argmax())]
        flag = score >= self.threshold
        kind = "maneuver" if (flag and top in _IN_PLANE) else ("attitude/unknown" if flag else "")
        return {
            "score": score,
            "flag": flag,
            "kind": kind,
            "regime": reg["name"],
            "z": {name: float(zi) for name, zi in zip(ANOMALY_FEATURES, z)},
            "dt_days": feats["dt_days"],
        }

    def scan_series(self, tles: list[ParsedTLE]) -> list[dict]:
        """Score every consecutive pair in an epoch-sorted TLE series."""
        results = []
        for prev, cur in zip(tles, tles[1:]):
            r = self.score_pair(prev, cur)
            if r is not None:
                r["epoch"] = cur.epoch.isoformat()
                r["prev_epoch"] = prev.epoch.isoformat()
                results.append(r)
        return results
