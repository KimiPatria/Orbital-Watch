"""Inputs of the sequence maneuver detector, shared by training and serving.

One *step* is the interval between two consecutive TLEs of an object. Each step
compares the newer TLE with what SGP4 predicted from the older one, so ordinary
J2, drag and lunisolar motion is already removed and what is left is fit noise
or a burn. Everything is in km and free of orbital singularities, so a LEO and a
GEO step are in the same units.

A network sees a step twice: on a fixed scale, and relative to the object's own
recent noise. The second is what lets it transfer to a satellite it never saw.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np

from ..astro.tle import MU_EARTH, ParsedTLE

# da      semi-major axis jump                      (in-plane burns)
# de      |eccentricity-vector jump| * a            (in-plane burns)
# dh      |orbit-normal jump| * a                   (out-of-plane burns)
# dr/ds/dw  position residual in the newer TLE's RSW frame
RESIDUALS = ["da", "de", "dh", "dr", "ds", "dw"]
# Typical quiet magnitudes; fixed on purpose so they are part of the definition.
SCALE_KM = np.array([0.001, 0.1, 0.1, 0.1, 0.1, 0.1])
SCALE_FLOOR_KM = 0.05 * SCALE_KM   # a quiet window must not divide by ~0

MIN_SPACING_DAYS = 0.75            # the benchmark is one TLE per day; so is this
MAX_GAP_DAYS = 15.0
WINDOW = 32                        # steps the network sees
N_INPUTS = 2 * len(RESIDUALS) + 4


def thin(tles: list[ParsedTLE]) -> list[ParsedTLE]:
    """About one TLE per day, walking back from the newest so it is always kept.

    The labelled benchmark has one TLE per day while the live catalogue has up to
    four; residuals over 6 h and 24 h are not the same quantity."""
    out: list[ParsedTLE] = []
    for t in reversed(tles):
        if not out or (out[-1].epoch - t.epoch) / timedelta(days=1) >= MIN_SPACING_DAYS:
            out.append(t)
    return out[::-1]


def _mean_vectors(sat) -> tuple[float, np.ndarray, np.ndarray]:
    """(a km, eccentricity vector, orbit normal) from SGP4's mean elements at
    the time it was last propagated to."""
    a = (MU_EARTH / (sat.nm / 60.0) ** 2) ** (1.0 / 3.0)
    so, co, si, ci = np.sin(sat.Om), np.cos(sat.Om), np.sin(sat.im), np.cos(sat.im)
    sw, cw = np.sin(sat.om), np.cos(sat.om)
    p = np.array([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si])
    return a, sat.em * p, np.array([so * si, -co * si, ci])


def step_residuals(prev: ParsedTLE, cur: ParsedTLE) -> np.ndarray | None:
    """The six residuals (km) of one step, or None if it cannot be compared."""
    dt = (cur.epoch - prev.epoch) / timedelta(days=1)
    if not 0.02 <= dt <= MAX_GAP_DAYS:
        return None
    jd, fr = cur.satrec.jdsatepoch, cur.satrec.jdsatepochF
    e1, r1, _ = prev.satrec.sgp4(jd, fr)
    a1, ev1, h1 = _mean_vectors(prev.satrec) if e1 == 0 else (0.0, None, None)
    e2, r2, v2 = cur.satrec.sgp4(jd, fr)
    if e1 or e2:
        return None
    a2, ev2, h2 = _mean_vectors(cur.satrec)
    r2, v2 = np.array(r2), np.array(v2)
    rhat = r2 / np.linalg.norm(r2)
    what = np.cross(r2, v2)
    what /= np.linalg.norm(what)
    d = r2 - np.array(r1)
    return np.array([
        a2 - a1, a2 * np.linalg.norm(ev2 - ev1), a2 * np.linalg.norm(h2 - h1),
        d @ rhat, d @ np.cross(what, rhat), d @ what,
    ])


def series_steps(tles: list[ParsedTLE]) -> dict:
    """Steps of one epoch-sorted series: residuals [n,6], dt [n] days, the epoch
    [n] (days, Unix) of each step's newer TLE, its older one, and orbit scalars [n,2].
    A step that cannot be compared is skipped; its neighbours stay."""
    res, dt, t0, t1, orb = [], [], [], [], []
    for prev, cur in zip(tles, tles[1:]):
        r = step_residuals(prev, cur)
        if r is None or not np.isfinite(r).all():
            continue
        res.append(r)
        dt.append((cur.epoch - prev.epoch) / timedelta(days=1))
        t0.append(prev.epoch.timestamp() / 86400.0)
        t1.append(cur.epoch.timestamp() / 86400.0)
        orb.append([np.log(cur.sma_km / 7000.0), cur.ecc])
    n = len(res)
    return {"res": np.array(res).reshape(n, 6), "dt": np.array(dt), "t0": np.array(t0),
            "t1": np.array(t1), "orb": np.array(orb).reshape(n, 2)}


def window_inputs(res: np.ndarray, dt: np.ndarray, orb: np.ndarray) -> np.ndarray:
    """Network inputs [n, N_INPUTS] for one window of n steps.

    The object's own noise is the median |residual| over this window only, so
    serving a window gives exactly the numbers training saw."""
    own = np.maximum(1.4826 * np.median(np.abs(res), axis=0), SCALE_FLOOR_KM)
    n = len(res)
    return np.concatenate([
        np.arcsinh(res / SCALE_KM), np.arcsinh(res / own),
        np.log(dt)[:, None], orb, np.full((n, 1), np.log(n / WINDOW)),
    ], axis=1)
