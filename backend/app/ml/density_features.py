"""Inputs of the learned density correction (docs/density.md).

Shared by training (`training/train_density.py`) and serving, so the two cannot
drift. Only daily space weather of the kind the app stores is used: F10.7 for the
day and the day before, its centred 81-day mean, and Ap for the day and the two
before it. The model predicts `ln(rho_true / rho_app)`, a correction to
`atmosphere.density_kg_m3`, never a density from scratch.
"""
from __future__ import annotations

import math

import numpy as np

from ..astro import atmosphere

FEATURES = [
    "log_rho_app", "alt_km", "f107", "f107_prev", "f107_c81", "ap", "ap_prev", "ap_prev2",
    "doy_s1", "doy_c1", "doy_s2", "doy_c2", "lst_s", "lst_c",
]


def rho_app(alt_km: float, f107: float, f107_c81: float, ap: float) -> float:
    """The app's density, called the way the planner calls it."""
    return atmosphere.density_kg_m3(float(alt_km), float(f107), float(f107_c81), float(ap))


def feature_rows(alt_km, doy, lst_h, f107, f107_prev, f107_c81, ap, ap_prev, ap_prev2) -> np.ndarray:
    """One row per sample, columns in FEATURES order. Arguments are arrays (or scalars)
    of the same length; `doy` is the fractional day of year, `lst_h` the local solar
    time of the orbit's ascending node, in hours."""
    alt_km, doy, lst_h, f107, f107_prev, f107_c81, ap, ap_prev, ap_prev2 = (
        np.atleast_1d(np.asarray(v, float))
        for v in (alt_km, doy, lst_h, f107, f107_prev, f107_c81, ap, ap_prev, ap_prev2))
    log_app = np.array([math.log(rho_app(h, f, c, a)) for h, f, c, a in zip(alt_km, f107, f107_c81, ap)])
    w = 2.0 * math.pi * doy / 365.25
    l = 2.0 * math.pi * lst_h / 24.0
    return np.column_stack([
        log_app, alt_km, f107, f107_prev, f107_c81, ap, ap_prev, ap_prev2,
        np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w), np.sin(l), np.cos(l),
    ])
