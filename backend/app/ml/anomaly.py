"""Maneuver / anomaly detector — inference only.

Consecutive TLEs of a quiet object drift smoothly; a maneuver shows up as
a jump in the per-day element rates. The artifact holds robust per-regime
statistics (median + MAD scale learned offline from the TLE archive) and
a decision threshold.

Two artifact generations are supported, and which one is loaded changes the
score's definition — so the threshold always ships inside the same artifact
as the statistics it was calibrated against:

  v1  score = largest robust z across features. Threshold set from an
      *assumed* contamination rate, which is why the shipped v1 model
      thresholded at 419 and flagged essentially nothing.
  v2  score = robust Mahalanobis distance over the same z vector, using a
      per-regime correlation matrix. Threshold set from a *measured* false
      positive rate on objects that cannot maneuver (debris and rocket
      bodies). See training/eval_anomaly.py.

The per-feature z vector is reported either way: it is what names which
element moved, and the briefing layer uses it."""
from __future__ import annotations

import numpy as np

from ..astro.tle import ParsedTLE
from .artifacts import load_anomaly_artifact
from .features import (
    ANOMALY_FEATURES,
    anomaly_pair_features,
    corr_inverse,
    mahalanobis_score,
    regime_of,
)

# In-plane features: a genuine burn moves these first.
_IN_PLANE = {"dn_rev_day2", "de_per_day"}


class ManeuverDetector:
    def __init__(self, artifact: dict | None = None):
        self.art = artifact or load_anomaly_artifact()
        if self.art.get("features") != ANOMALY_FEATURES:
            raise ValueError("Anomaly artifact feature list doesn't match code — retrain.")
        self.regimes = self.art["regimes"]
        self.threshold = float(self.art["threshold"])
        self.version = int(self.art.get("version", 1))
        # A v2 artifact carries a per-regime correlation matrix; a v1 one (and
        # the shipped prior) does not, and falls back to the max-z score it was
        # calibrated with. Mixing the two would apply a threshold to a score it
        # never saw.
        self._corr_inv = {
            reg["name"]: corr_inverse(reg["corr"])
            for reg in self.regimes
            if reg.get("corr") is not None
        }

    @property
    def scoring(self) -> str:
        return "mahalanobis" if self._corr_inv else "max_z"

    @property
    def provenance(self) -> dict:
        return {
            "artifact": self.art.get("_artifact_file"),
            "data_source": self.art.get("data_source"),
            "trained_at": self.art.get("trained_at"),
            "n_samples": self.art.get("n_samples", 0),
            "threshold": self.threshold,
            "version": self.version,
            "scoring": self.scoring,
            # How the threshold was chosen — an assumed contamination rate and
            # a measured false-positive rate are not the same claim.
            "calibration": self.art.get("calibration", "contamination_quantile"),
            "target_fpr": self.art.get("target_fpr"),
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

        corr_inv = self._corr_inv.get(reg["name"])
        if corr_inv is not None:
            score = float(mahalanobis_score(z, corr_inv)[0])
        else:
            score = float(abs_z.max())

        # Attribution stays per-feature regardless of how the decision was
        # made: the joint score decides *whether*, the z vector says *what*.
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
