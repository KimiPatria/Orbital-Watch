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

# Probability levels the uncertainty model predicts directly. 0.683 / 0.954 /
# 0.997 are the Gaussian 1/2/3-sigma equivalents, kept so the numbers remain
# comparable to the covariance language the rest of the system speaks.
UNCERTAINTY_LEVELS = [0.5, 0.683, 0.954, 0.997]

# The level the Pc integral's equivalent-Gaussian sigma is anchored to.
#
# No single Gaussian matches a heavy-tailed distribution at every level, so
# this is a choice, and it is not a free one. For a short encounter with
# hard-body radius R much smaller than sigma, Pc goes as R^2 / (2 sigma_x
# sigma_y) times a factor near 1 when the miss is small compared with sigma —
# which is the usual case here, miss distances of a few km against an
# along-track sigma of tens of km. So Pc scales as 1/sigma^2 and the anchor
# level directly scales the reported probability.
#
# Anchoring high (say the 95.4% quantile) would inflate sigma by several times,
# spread the probability over a much larger ellipse, and *lower* Pc — the unsafe
# direction for a collision-warning system. The integral has its mass in the
# body of the error distribution, not its tail, so the equivalent Gaussian is
# matched in the body: sigma is the value with 68.3% coverage, which is exactly
# what 1-sigma means for a Gaussian.
#
# The tail is not thereby ignored. It is reported as the Pc band, which
# re-runs the integral at the 50% and 99.7% equivalent-Gaussians.
SIGMA_ANCHOR_LEVEL = 0.683
SIGMA_ANCHOR_Z = 1.0

# Ends of the reported Pc band, as (level, Gaussian z at that level). The low
# end is a *smaller* sigma and therefore a *higher* Pc; pc_band takes the min
# and max of what it actually computes rather than assuming the ordering.
SIGMA_BAND_ENDS = (("lo", 0.5, 0.674489750196), ("hi", 0.997, 3.0))

# Conformal calibration bins. Coverage conditional on orbit regime is *not*
# implied by marginal coverage, and measurably so: a single global multiplier
# tuned to fix GEO over-inflates high LEO by an order of magnitude.
UNCERTAINTY_REGIMES = [
    {"name": "leo_low", "perigee_max_km": 500.0},
    {"name": "leo_mid", "perigee_max_km": 800.0},
    {"name": "leo_high", "perigee_max_km": 2000.0},
    {"name": "meo", "perigee_max_km": 20000.0},
    {"name": "geo", "perigee_max_km": 1e12},
]


def uncertainty_regime(perigee_alt_km: float) -> str:
    for reg in UNCERTAINTY_REGIMES:
        if perigee_alt_km <= reg["perigee_max_km"]:
            return reg["name"]
    return UNCERTAINTY_REGIMES[-1]["name"]


def min_calibration_samples(level: float) -> int:
    """Smallest calibration set that can express a (1-alpha) conformal quantile.

    Split conformal takes the ceil((n+1)*level)/n empirical quantile; if
    (n+1)*level > n there is no such order statistic and the bin cannot certify
    that level at all. Falling back silently would produce an interval with no
    guarantee behind it, so the bins that fall back are recorded.
    """
    return int(np.ceil(level / (1.0 - level))) if level < 1.0 else 1 << 30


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


# --- anomaly scoring -------------------------------------------------------
# Training and inference both go through these, so the score a threshold was
# calibrated against is the score that threshold is later applied to.

CORR_RIDGE = 1e-3


def corr_inverse(corr: list | np.ndarray) -> np.ndarray:
    """Invert a feature correlation matrix with a fixed ridge.

    The ridge is part of the definition, not a numerical afterthought: it is
    applied identically here and in training, so the inverse a threshold was
    calibrated against is the inverse that threshold is applied to.
    """
    r = np.asarray(corr, float).copy()
    n = r.shape[0]
    r[~np.isfinite(r)] = 0.0
    np.fill_diagonal(r, 1.0)
    return np.linalg.inv(r + CORR_RIDGE * np.eye(n))


def mahalanobis_score(z: np.ndarray, corr_inv: np.ndarray) -> np.ndarray:
    """Robust Mahalanobis distance over per-feature robust z-scores.

    Element rates do not move independently: a genuine in-plane burn changes
    mean motion and eccentricity together, so scoring them jointly separates
    burns from single-element noise better than a max over features does.
    Measured against the debris weak-negative population, this detects more
    at equal false-positive rate — see training/eval_anomaly.py.
    """
    z = np.atleast_2d(np.asarray(z, float))
    q = np.einsum("ij,jk,ik->i", z, corr_inv, z)
    return np.sqrt(np.maximum(q, 0.0))
