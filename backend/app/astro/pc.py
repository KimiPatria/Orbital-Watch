"""Collision probability on the encounter plane.

Standard short-encounter 2D formulation: relative motion near TCA is
rectilinear, so position uncertainty is projected onto the plane
perpendicular to the relative velocity and integrated over the combined
hard-body circle. The covariances come from the learned TLE uncertainty
model (diagonal in each object's RSW frame) — public TLEs carry no
covariance, so this modeled uncertainty is explicitly an estimate and is
surfaced as such throughout the API.
"""
from __future__ import annotations

import numpy as np

from .frames import rsw_matrix


def covariance_teme(sigma_rsw_km: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Build a 3x3 TEME covariance from 1-sigma RSW components (km)."""
    m = rsw_matrix(r, v)
    return m @ np.diag(np.asarray(sigma_rsw_km, dtype=float) ** 2) @ m.T


def _chan_pc(u: float, v: float, tol: float = 1e-12, max_terms: int = 20000) -> float:
    """Chan's series for a 2D Gaussian integrated over a disk.

    u = R^2 / (sx * sy), v = (mx/sx)^2 + (my/sy)^2. Exact for isotropic
    covariance (it is the Marcum-Q identity), a standard few-percent
    approximation for anisotropic cases — appropriate to TLE-grade inputs.

    Pc = sum_m Poisson(m; v/2) * P[Poisson(u/2) > m], built iteratively so
    nothing overflows. Callers must keep u, v below ~2e4 (series length);
    pc_2d handles the near-deterministic extremes analytically.
    """
    import math

    half_u, half_v = u / 2.0, v / 2.0
    exp_nu = math.exp(-half_u)

    weight = math.exp(-half_v)     # Poisson(v/2) pmf at m
    inner_term = exp_nu            # exp(-u/2) * (u/2)^m / m!
    inner_cdf = exp_nu             # P[Poisson(u/2) <= m]
    pc = 0.0
    weight_mass = 0.0
    for m in range(max_terms):
        pc += weight * max(1.0 - inner_cdf, 0.0)
        weight_mass += weight
        if weight_mass > 1.0 - tol:
            break
        weight *= half_v / (m + 1)
        inner_term *= half_u / (m + 1)
        inner_cdf += inner_term
    return min(max(pc, 0.0), 1.0)


def pc_2d(
    r1: np.ndarray, v1: np.ndarray,
    r2: np.ndarray, v2: np.ndarray,
    c1: np.ndarray, c2: np.ndarray,
    hbr_km: float,
) -> dict:
    """Probability of collision plus the projected geometry used to get it.

    Returns dict with pc, miss_km, the 2x2 encounter-plane covariance, and
    the projected miss vector — the frontend draws the ellipse from these.
    """
    rel_r = np.asarray(r2, float) - np.asarray(r1, float)
    rel_v = np.asarray(v2, float) - np.asarray(v1, float)
    c = np.asarray(c1, float) + np.asarray(c2, float)

    rel_speed = float(np.linalg.norm(rel_v))
    if rel_speed < 1e-9:
        raise ValueError("pc_2d needs a nonzero relative velocity (short-encounter model)")
    y_hat = rel_v / rel_speed
    m_vec = rel_r - np.dot(rel_r, y_hat) * y_hat  # miss vector in encounter plane
    d = float(np.linalg.norm(m_vec))
    if d > 1e-9:
        x_hat = m_vec / d
    else:  # dead-center pass: any in-plane axis works
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(tmp, y_hat)) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        x_hat = tmp - np.dot(tmp, y_hat) * y_hat
        x_hat /= np.linalg.norm(x_hat)
    z_hat = np.cross(x_hat, y_hat)

    b = np.vstack([x_hat, z_hat])          # 2x3 projector
    cp = b @ c @ b.T                        # 2x2 plane covariance (km^2)

    # Guard against degenerate projection
    w, q = np.linalg.eigh(cp)
    w = np.clip(w, 1e-10, None)
    cp = q @ np.diag(w) @ q.T

    # Rotate the miss vector into the principal frame and apply Chan's series
    import math

    mu = np.array([d, 0.0])
    mu_p = q.T @ mu
    sx, sy = float(np.sqrt(w[0])), float(np.sqrt(w[1]))
    u = hbr_km * hbr_km / (sx * sy)
    v = float((mu_p[0] / sx) ** 2 + (mu_p[1] / sy) ** 2)
    if u > 1000.0 or v > 1000.0:
        # Near-deterministic regime (uncertainty tiny vs the disk, or miss
        # tens of sigma out) — the series would need too many terms. Treat
        # the disk edge as a locally straight boundary along the miss axis.
        if d > 1e-12:
            mu_hat = mu / d
            sigma_r = math.sqrt(float(mu_hat @ cp @ mu_hat))
        else:
            sigma_r = max(sx, sy)
        z = (hbr_km - d) / max(sigma_r, 1e-12)
        pc = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    else:
        pc = _chan_pc(u, v)

    return {
        "pc": pc,
        "miss_km": float(np.linalg.norm(rel_r)),
        "miss_plane_km": d,
        "rel_speed_kms": float(np.linalg.norm(rel_v)),
        "plane_cov_km2": cp.tolist(),       # 2x2, axes = [miss dir, out-of-plane]
        "plane_mu_km": mu.tolist(),
        "hbr_km": hbr_km,
    }
