"""TLE position-uncertainty growth model — inference only.

Public TLEs ship no covariance. The trained artifact encodes how SGP4
position error actually grows with TLE age (learned by comparing each
historical TLE's propagation against the next TLE issued for the same
object). The forward pass is a log-linear model per RSW component:

    log sigma_c = coef_c . features(age, perigee_alt, ecc, bstar)

evaluated in pure numpy so the runtime never needs a training stack."""
from __future__ import annotations

import numpy as np

from ..astro.tle import ParsedTLE, tle_age_days
from .artifacts import load_uncertainty_artifact
from .features import UNCERTAINTY_FEATURES, uncertainty_features


class UncertaintyModel:
    def __init__(self, artifact: dict | None = None):
        self.art = artifact or load_uncertainty_artifact()
        if self.art.get("features") != UNCERTAINTY_FEATURES:
            raise ValueError(
                "Artifact feature list doesn't match code — retrain with the "
                "current training script rather than editing the artifact."
            )
        self.coef = {c: np.asarray(self.art["coef"][c], float) for c in ("R", "S", "W")}
        self.floor = np.asarray(self.art["sigma_floor_km"], float)
        self.cap = np.asarray(self.art["sigma_cap_km"], float)

    @property
    def provenance(self) -> dict:
        return {
            "artifact": self.art.get("_artifact_file"),
            "data_source": self.art.get("data_source"),
            "trained_at": self.art.get("trained_at"),
            "n_samples": self.art.get("n_samples", 0),
            "notes": self.art.get("notes", ""),
        }

    def sigma_rsw_km(self, age_days: float, perigee_alt_km: float, ecc: float, bstar: float) -> np.ndarray:
        """1-sigma position error (km) in [R, S, W] at the given TLE age."""
        x = uncertainty_features(age_days, perigee_alt_km, ecc, bstar)
        sig = np.array([float(np.exp(self.coef[c] @ x)) for c in ("R", "S", "W")])
        return np.clip(sig, self.floor, self.cap)

    def sigma_for_tle(self, tle: ParsedTLE, at) -> np.ndarray:
        return self.sigma_rsw_km(
            tle_age_days(tle.epoch, at), tle.perigee_alt_km, tle.ecc, tle.bstar
        )

    def growth_curve(self, tle: ParsedTLE, max_age_days: float = 10.0, n: int = 60) -> list[dict]:
        """Sigma vs age for one object — feeds the uncertainty-explorer view."""
        ages = np.linspace(0.0, max_age_days, n)
        out = []
        for a in ages:
            s = self.sigma_rsw_km(float(a), tle.perigee_alt_km, tle.ecc, tle.bstar)
            out.append(
                {"age_days": float(a), "sigma_r_km": s[0], "sigma_s_km": s[1], "sigma_w_km": s[2]}
            )
        return out
