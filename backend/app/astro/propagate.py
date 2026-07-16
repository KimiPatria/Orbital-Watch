"""SGP4 propagation helpers, single and batched."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from sgp4.api import Satrec, SatrecArray

from .frames import ecef_to_geodetic, teme_to_ecef
from .tle import datetime_to_jd


def time_grid(start: datetime, horizon_s: float, step_s: float) -> tuple[np.ndarray, np.ndarray, list[datetime]]:
    """Build (jd, fr) arrays plus the matching datetimes."""
    n = int(horizon_s // step_s) + 1
    dts = [start + timedelta(seconds=i * step_s) for i in range(n)]
    jd = np.empty(n)
    fr = np.empty(n)
    for i, dt in enumerate(dts):
        jd[i], fr[i] = datetime_to_jd(dt)
    return jd, fr, dts


def propagate_one(sat: Satrec, jd: np.ndarray, fr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Propagate one object over a time grid. Returns (err, r, v) with
    r, v shaped (n, 3) in km / km/s (TEME). err != 0 marks bad points."""
    e, r, v = sat.sgp4_array(jd, fr)
    return e, r, v


def propagate_many(sats: list[Satrec], jd: np.ndarray, fr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batch-propagate. Returns (err (m,n), r (m,n,3), v (m,n,3))."""
    arr = SatrecArray(sats)
    e, r, v = arr.sgp4(jd, fr)
    return e, r, v


def state_at(sat: Satrec, dt: datetime) -> tuple[np.ndarray, np.ndarray]:
    jd, fr = datetime_to_jd(dt)
    e, r, v = sat.sgp4(jd, fr)
    if e != 0:
        raise ValueError(f"SGP4 error code {e}")
    return np.array(r), np.array(v)


def ground_track(sat: Satrec, start: datetime, minutes: float, step_s: float = 30.0) -> list[dict]:
    """Lat/lon/alt track for map display."""
    jd, fr, dts = time_grid(start, minutes * 60.0, step_s)
    e, r, _ = propagate_one(sat, jd, fr)
    out = []
    for i, dt in enumerate(dts):
        if e[i] != 0:
            continue
        lat, lon, alt = ecef_to_geodetic(teme_to_ecef(r[i], dt))
        out.append({"t": dt.isoformat(), "lat": lat, "lon": lon, "alt_km": alt})
    return out
