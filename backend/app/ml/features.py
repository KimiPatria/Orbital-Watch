"""Feature engineering shared by live inference and offline training.
Keeping this in one module is what guarantees train/serve parity."""
from __future__ import annotations

import math
from datetime import timedelta

import numpy as np

from ..astro.tle import ParsedTLE, R_EARTH

J2 = 1.08262668e-3

UNCERTAINTY_FEATURES = [
    "log1p_age_days",
    "perigee_alt_norm",
    "ecc",
    "bstar_norm",
    "intercept",
]

ANOMALY_FEATURES = [
    "dn_rev_day2",          # mean-motion rate (rev/day per day)
    "de_per_day",           # eccentricity rate
    "dinc_deg_day",         # inclination rate (deg/day)
    "draan_resid_deg_day",  # RAAN rate minus J2 secular prediction
    "dargp_resid_deg_day",  # arg-of-perigee rate minus J2 prediction
]


def uncertainty_features(age_days: float, perigee_alt_km: float, ecc: float, bstar: float) -> np.ndarray:
    """Feature vector for the sigma-growth model. Order must match
    UNCERTAINTY_FEATURES and the artifact's 'features' list."""
    age = max(age_days, 0.0)
    return np.array(
        [
            math.log1p(age),
            float(np.clip((perigee_alt_km - 800.0) / 400.0, -2.5, 5.0)),
            float(np.clip(ecc, 0.0, 1.0)),
            float(np.clip((math.log10(abs(bstar) + 1e-9) + 5.0) / 2.0, -3.0, 3.0)),
            1.0,
        ]
    )


def _j2_rates_deg_day(tle: ParsedTLE) -> tuple[float, float]:
    """Secular J2 drift of RAAN and argp in deg/day for this orbit."""
    n_rad_day = tle.mean_motion_rev_day * 2 * math.pi
    a = tle.sma_km
    e = tle.ecc
    inc = math.radians(tle.incl_deg)
    p = a * (1 - e * e)
    factor = 1.5 * J2 * (R_EARTH / p) ** 2 * n_rad_day
    draan = -factor * math.cos(inc)
    dargp = 0.5 * factor * (5 * math.cos(inc) ** 2 - 1)
    return math.degrees(draan), math.degrees(dargp)


def _wrap_deg(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def anomaly_pair_features(prev: ParsedTLE, cur: ParsedTLE) -> dict | None:
    """Per-day element rates between two consecutive TLEs of one object.
    Returns None when the pair is unusable (dt too small or too large)."""
    dt_days = (cur.epoch - prev.epoch) / timedelta(days=1)
    if dt_days < 0.02 or dt_days > 15.0:
        return None
    draan_j2, dargp_j2 = _j2_rates_deg_day(prev)
    draan = _wrap_deg(cur.raan_deg - prev.raan_deg) / dt_days
    dargp = _wrap_deg(cur.argp_deg - prev.argp_deg) / dt_days
    return {
        "dt_days": dt_days,
        "dn_rev_day2": (cur.mean_motion_rev_day - prev.mean_motion_rev_day) / dt_days,
        "de_per_day": (cur.ecc - prev.ecc) / dt_days,
        "dinc_deg_day": (cur.incl_deg - prev.incl_deg) / dt_days,
        "draan_resid_deg_day": draan - draan_j2,
        "dargp_resid_deg_day": dargp - dargp_j2,
        "perigee_alt_km": prev.perigee_alt_km,
        "bstar": prev.bstar,
    }


def regime_of(perigee_alt_km: float, regimes: list[dict]) -> dict:
    """Pick the first regime bin whose perigee ceiling covers this orbit."""
    for reg in regimes:
        if perigee_alt_km <= reg["perigee_max_km"]:
            return reg
    return regimes[-1]
