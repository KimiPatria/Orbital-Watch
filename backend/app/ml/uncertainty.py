"""TLE position-uncertainty model — inference only.

Public TLEs ship no covariance. The trained artifact encodes how SGP4 position
error actually grows with TLE age, learned by comparing each historical TLE's
propagation against the next TLE issued for the same object.

Two artifact generations load here, and they make different claims:

  v1  log sigma = coef . features, fitted by OLS on log|err| with a half-normal
      correction. Assumes Gaussian errors; measured holdout 2-sigma coverage
      0.81 / 0.77 / 0.84 against a 0.954 target. The shipped physics prior is
      also a v1.
  v2  Quantile regression per probability level, finished with Mondrian
      split-conformal calibration by orbit regime. No distributional
      assumption; measured holdout coverage 0.955 / 0.947 / 0.947.

Both forward passes are a numpy dot product over frozen JSON, so the runtime
never needs a training stack. `provenance.calibration` says which one is
loaded, because "modeled uncertainty" and "modeled uncertainty with a measured
coverage guarantee" are not the same claim to make in an API response."""
from __future__ import annotations

import math

import numpy as np

from ..astro.tle import ParsedTLE, tle_age_days
from ..core.config import settings
from .artifacts import load_uncertainty_artifact
from .features import (
    SIGMA_ANCHOR_LEVEL,
    SIGMA_ANCHOR_Z,
    SIGMA_BAND_ENDS,
    UNCERTAINTY_FEATURES,
    uncertainty_features,
    uncertainty_regime,
)

COMPONENTS = ("R", "S", "W")


class UncertaintyModel:
    """The v2 (or v1) quantile model -- and the dispatch point for PI-GAT.

    `UncertaintyModel()` with no artifact argument returns a
    `pigat.PigatUncertaintyModel` when `settings.uncertainty_model == "pigat"`
    and its artifact loads and validates, so screening, replay and the
    campaign pick it up without source changes (docs/pigat-design.md 7). When
    PI-GAT is requested but cannot be served, this v2 model is returned and
    `provenance["model_dispatch"]` says why. An explicit artifact argument
    always means this class (`quantile_model()` is the spelled-out form).
    """

    def __new__(cls, artifact: dict | None = None):
        if cls is UncertaintyModel and artifact is None:
            requested = str(settings.uncertainty_model or "quantile").strip().lower()
            if requested != "quantile":
                reason = None
                if requested == "pigat":
                    from . import artifacts as _artifacts
                    try:
                        art = _artifacts.load_pigat_artifact()
                        if art is None:
                            reason = "pigat_model.json not found in ml_artifacts"
                        else:
                            from .pigat import PigatUncertaintyModel
                            return PigatUncertaintyModel(art)
                    except Exception as exc:  # noqa: BLE001 -- serve v2, say why
                        reason = f"pigat artifact unusable: {type(exc).__name__}: {exc}"
                else:
                    reason = (f"unknown uncertainty_model {requested!r} "
                              "(expected 'quantile' or 'pigat')")
                obj = super().__new__(cls)
                obj._dispatch_note = {"requested": requested, "served": "quantile",
                                      "fallback_reason": reason}
                return obj
        return super().__new__(cls)

    def __init__(self, artifact: dict | None = None):
        self.art = artifact or load_uncertainty_artifact()
        if self.art.get("features") != UNCERTAINTY_FEATURES:
            raise ValueError(
                "Artifact feature list doesn't match code — retrain with the "
                "current training script rather than editing the artifact."
            )
        self.version = int(self.art.get("version", 1))
        self.floor = np.asarray(self.art["sigma_floor_km"], float)
        self.cap = np.asarray(self.art["sigma_cap_km"], float)

        if self.version >= 2:
            self.levels = [float(v) for v in self.art["levels"]]
            self.anchor_level = float(self.art.get("sigma_anchor_level", SIGMA_ANCHOR_LEVEL))
            self.anchor_z = float(self.art.get("sigma_anchor_z", SIGMA_ANCHOR_Z))
            self._qcoef = {
                c: {lv: np.asarray(self.art["quantile_coef"][c][lv], float)
                    for lv in self.art["quantile_coef"][c]}
                for c in COMPONENTS
            }
            self._conformal = self.art["conformal"]
        else:
            self.levels = [0.683]
            self.anchor_level = 0.683
            self.anchor_z = 1.0
            self._coef = {c: np.asarray(self.art["coef"][c], float) for c in COMPONENTS}

    # ------------------------------------------------------------ metadata --
    @property
    def calibration(self) -> str:
        return "conformal" if self.version >= 2 else "none"

    @property
    def provenance(self) -> dict:
        p = {
            "artifact": self.art.get("_artifact_file"),
            "data_source": self.art.get("data_source"),
            "trained_at": self.art.get("trained_at"),
            "n_samples": self.art.get("n_samples", 0),
            "notes": self.art.get("notes", ""),
            "version": self.version,
            "calibration": self.calibration,
        }
        note = getattr(self, "_dispatch_note", None)
        if note is not None:
            p["model_dispatch"] = dict(note)
        if self.version >= 2:
            p["levels"] = self.levels
            p["sigma_anchor_level"] = self.anchor_level
            p["maneuver_screening"] = self.art.get("maneuver_screening", {})
        return p

    def _level_key(self, level: float) -> str:
        """Artifact keys are the exact trained levels; anything else would be an
        interpolation the calibration never certified."""
        for lv in self.levels:
            if abs(lv - level) < 1e-9:
                return str(lv)
        raise ValueError(
            f"level {level} was not trained — artifact has {self.levels}. "
            "Interpolating between calibrated levels would report a coverage "
            "guarantee that was never measured."
        )

    # ----------------------------------------------------------- inference --
    def quantile_rsw_km(self, level: float, age_days: float, perigee_alt_km: float,
                        ecc: float, bstar: float) -> np.ndarray:
        """Calibrated `level` quantile of |position error| (km) in [R, S, W].

        For a v2 artifact this is a conformal upper bound: the true error is at
        or below it with probability `level`, per the measured holdout coverage.
        """
        x = uncertainty_features(age_days, perigee_alt_km, ecc, bstar)
        if self.version < 2:
            # v1 has one scale and a Gaussian assumption; express the requested
            # level through the half-normal it assumed rather than pretending
            # it predicted quantiles.
            z = math.sqrt(2.0) * _erfinv(level)
            sig = np.array([float(np.exp(self._coef[c] @ x)) for c in COMPONENTS])
            return np.clip(sig * z, self.floor * z, self.cap * z)

        key = self._level_key(level)
        regime = uncertainty_regime(perigee_alt_km)
        out = np.empty(3)
        for i, c in enumerate(COMPONENTS):
            offsets = self._conformal[c][key]
            off = offsets.get(regime, offsets["_global"])
            out[i] = math.exp(float(self._qcoef[c][key] @ x) + off)
        return np.clip(out, self.floor, self.cap)

    def sigma_rsw_km(self, age_days: float, perigee_alt_km: float, ecc: float,
                     bstar: float) -> np.ndarray:
        """1-sigma-equivalent position error (km) in [R, S, W].

        The Pc integral needs a covariance, but the calibrated model predicts
        quantiles and the error is not Gaussian. This returns the Gaussian sigma
        whose `sigma_anchor_level` quantile matches the calibrated one — i.e. a
        Gaussian matched to the real distribution *where the integral has mass*,
        rather than matched at the body and then under-stating the tail.

        The anchor level is in the artifact, so the choice is inspectable
        instead of buried here.
        """
        if self.version < 2:
            x = uncertainty_features(age_days, perigee_alt_km, ecc, bstar)
            sig = np.array([float(np.exp(self._coef[c] @ x)) for c in COMPONENTS])
            return np.clip(sig, self.floor, self.cap)
        q = self.quantile_rsw_km(self.anchor_level, age_days, perigee_alt_km, ecc, bstar)
        return np.clip(q / self.anchor_z, self.floor, self.cap)

    def sigma_band_rsw_km(self, age_days: float, perigee_alt_km: float, ecc: float,
                          bstar: float) -> dict:
        """Low / nominal / high sigma-equivalents for the Pc band.

        Spans the calibrated median and 99.7% quantiles, each divided by its own
        Gaussian z, so the three are equivalent-Gaussians matched at three
        points of the real error distribution rather than three arbitrary
        scalings of one.

        Note "lo" is the *smaller sigma*, which produces the *larger* Pc.
        """
        nominal = self.sigma_rsw_km(age_days, perigee_alt_km, ecc, bstar)
        if self.version < 2:
            return {"lo": nominal, "nominal": nominal, "hi": nominal, "spread": False}
        out = {"nominal": nominal, "spread": True}
        for name, level, z in SIGMA_BAND_ENDS:
            try:
                q = self.quantile_rsw_km(level, age_days, perigee_alt_km, ecc, bstar)
                out[name] = np.clip(q / z, self.floor, self.cap)
            except ValueError:
                out[name] = nominal
                out["spread"] = False
        return out

    # --------------------------------------------------- convenience wraps --
    def sigma_for_tle(self, tle: ParsedTLE, at) -> np.ndarray:
        return self.sigma_rsw_km(
            tle_age_days(tle.epoch, at), tle.perigee_alt_km, tle.ecc, tle.bstar
        )

    def sigma_band_for_tle(self, tle: ParsedTLE, at) -> dict:
        return self.sigma_band_rsw_km(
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


def quantile_model() -> UncertaintyModel:
    """The v2 quantile model regardless of `settings.uncertainty_model` -- for
    callers whose inputs are scalar orbit parameters rather than a TLE (no
    graph can be built for them), e.g. the model-explorer curves."""
    return UncertaintyModel(load_uncertainty_artifact())


def _erfinv(p: float) -> float:
    """Inverse error function by bisection on math.erf.

    Only used to express a v1 artifact's Gaussian assumption at a requested
    level; v2 predicts quantiles directly and never calls this.
    """
    lo, hi = 0.0, 6.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.erf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
