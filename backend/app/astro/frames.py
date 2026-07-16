"""Coordinate frames. SGP4 outputs TEME; we rotate by GMST for Earth-fixed
quantities (polar motion and the TEME/PEF equinox offset are ignored — a
few hundred metres, well under TLE accuracy, and stated in the README)."""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from .tle import datetime_to_jd

_WGS84_A = 6378.137          # km
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2 - _WGS84_F)


def gmst_rad(dt: datetime) -> float:
    """GMST (IAU 1982) in radians."""
    jd, fr = datetime_to_jd(dt)
    d = (jd - 2451545.0) + fr
    t = d / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * d
        + 0.000387933 * t * t
        - t * t * t / 38710000.0
    )
    return math.radians(gmst_deg % 360.0)


def teme_to_ecef(r_teme: np.ndarray, dt: datetime) -> np.ndarray:
    """Rotate TEME position(s) into ECEF. r_teme shape (..., 3)."""
    g = gmst_rad(dt)
    c, s = math.cos(g), math.sin(g)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return r_teme @ rot.T


def ecef_to_geodetic(r: np.ndarray) -> tuple[float, float, float]:
    """ECEF (km) -> (lat_deg, lon_deg, alt_km), Bowring's method."""
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-9:
        lat = math.copysign(math.pi / 2, z)
        alt = abs(z) - _WGS84_A * math.sqrt(1 - _WGS84_E2)
        return math.degrees(lat), math.degrees(lon), alt
    lat = math.atan2(z, p * (1 - _WGS84_E2))
    for _ in range(5):
        sin_lat = math.sin(lat)
        n = _WGS84_A / math.sqrt(1 - _WGS84_E2 * sin_lat * sin_lat)
        alt = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - _WGS84_E2 * n / (n + alt)))
    return math.degrees(lat), math.degrees(lon), alt


def rsw_matrix(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """3x3 matrix whose COLUMNS are the RSW unit vectors expressed in TEME.
    R: radial (outward), S: along-track-ish (in-plane, velocity direction),
    W: cross-track (orbit normal). Transforms RSW vectors into TEME."""
    r_hat = r / np.linalg.norm(r)
    w = np.cross(r, v)
    w_hat = w / np.linalg.norm(w)
    s_hat = np.cross(w_hat, r_hat)
    return np.column_stack([r_hat, s_hat, w_hat])
