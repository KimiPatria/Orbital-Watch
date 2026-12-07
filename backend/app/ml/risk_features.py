"""Inputs of the risk forecaster, shared by training and serving.

One row per warning (a CDM in ESA's data, a re-screening here), oldest first, as a
dict with ESA's field names: see training/build_ocw_histories.py for this system's
side. Only scale-free quantities are used, because this system's position errors
are a thousand times ESA's: a model that read absolute sigmas or risks on an absolute
scale would learn ESA's tracking, not how risk evolves.
"""
from __future__ import annotations

import math

import numpy as np

HIGH_RISK = -6.0          # log10 Pc; ESA's competition threshold
FLOOR = -30.0             # ESA stores Pc < 1e-30 as -30
TYPES = {"DEBRIS": "DEB", "DEB": "DEB", "ROCKET BODY": "DEB", "R/B": "DEB", "PAYLOAD": "PAY", "PAY": "PAY"}

PORTABLE = [
    "time_to_tca", "risk", "risk_spread", "log_mahalanobis", "log_miss", "log_speed",
    "dir_r", "dir_t", "dir_n", "chaser_elongation", "is_debris", "is_payload",
    "d_risk", "d_log_mahalanobis", "gap", "log_count",
]


def _f(row: dict, key: str, default: float = float("nan")) -> float:
    v = row.get(key)
    try:
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def portable_rows(cdms: list[dict]) -> np.ndarray:
    """[n, len(PORTABLE)] for one event's warnings, oldest first. Each row uses only
    that warning and the ones before it."""
    out = np.zeros((len(cdms), len(PORTABLE)))
    prev = None
    for i, c in enumerate(cdms):
        risk = max(_f(c, "risk", FLOOR), FLOOR)
        spread = max(_f(c, "max_risk_estimate", risk), FLOOR) - risk
        mah = math.log10(max(_f(c, "mahalanobis_distance", 1.0), 1e-3))
        miss = max(_f(c, "miss_distance", 1.0), 1.0)
        rel = [_f(c, f"relative_position_{k}", 0.0) for k in "rtn"]
        norm = math.sqrt(sum(x * x for x in rel)) or 1.0
        elong = math.log10(max(_f(c, "c_sigma_t", 1.0), 1e-3) / max(_f(c, "c_sigma_r", 1.0), 1e-3))
        kind = TYPES.get(str(c.get("c_object_type", "")).upper(), "UNK")
        t = _f(c, "time_to_tca", 0.0)
        out[i] = [
            t / 7.0, risk / 10.0, spread / 10.0, mah / 2.0, math.log10(miss) / 5.0,
            math.log10(max(_f(c, "relative_speed", 1.0), 1.0)) / 4.0,
            rel[0] / norm, rel[1] / norm, rel[2] / norm, elong / 3.0,
            kind == "DEB", kind == "PAY",
            0.0 if prev is None else (risk - prev[0]) / 10.0,
            0.0 if prev is None else (mah - prev[1]) / 2.0,
            0.0 if prev is None else (prev[2] - t) / 7.0,
            math.log1p(i) / 3.0,
        ]
        prev = (risk, mah, t)
    return np.nan_to_num(out)
