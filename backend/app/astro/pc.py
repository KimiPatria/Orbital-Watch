"""Collision probability on the encounter plane.

Standard short-encounter 2D formulation: relative motion near TCA is
rectilinear, so position uncertainty is projected onto the plane
perpendicular to the relative velocity and integrated over the combined
hard-body circle. The covariances come from the learned TLE uncertainty
model (diagonal in each object's RSW frame for the v2 model; a full RSW
covariance, and optionally a mean-error shift, for PI-GAT) — public TLEs carry no
covariance, so this modeled uncertainty is explicitly an estimate and is
surfaced as such throughout the API.
"""
from __future__ import annotations

import numpy as np

from .frames import rsw_matrix


def covariance_teme(sigma_rsw_km: np.ndarray, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Build a 3x3 TEME covariance from RSW uncertainty at state (r, v).

    Accepts either 1-sigma RSW components, shape (3,) km -- a diagonal RSW
    covariance, the v2 model's output -- or a full (3, 3) RSW covariance in
    km^2 (PI-GAT's correlated `cov_*`). The (3,) path is the original
    expression, unchanged to the bit; the (3, 3) result is symmetrised.
    """
    m = rsw_matrix(r, v)
    a = np.asarray(sigma_rsw_km, dtype=float)
    if a.shape == (3, 3):
        c = m @ a @ m.T
        return 0.5 * (c + c.T)
    return m @ np.diag(a ** 2) @ m.T


def _band_covariance(band: dict, end: str, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """A band's TEME covariance at one end: its full `cov_<end>` RSW matrix
    when the model supplied one, else the diagonal from the sigma vector."""
    cov = band.get(f"cov_{end}")
    return covariance_teme(cov if cov is not None else band[end], r, v)


def _band_position(band: dict, r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The object's position with the model's mean error removed, if any.

    PI-GAT's labels are y = r_pred - r_ref in RSW (prediction minus the later
    TLE that stands in for truth), so its mean `mu` estimates pred - truth and
    the corrected position is p = r - M mu, where M is the RSW -> TEME rotation
    at the *reference* (truth) state, the frame the labels were built in
    (build_error_dataset.py). That frame is p's own, so p solves the fixed
    point p = r - M(p) mu. Taking M at the predicted state r instead tilts R
    by ~mu_S/|r|: a radial error ~mu_S^2/|r|, measured in review at up to
    2.1 km (p99 1.2 km) for PI-GAT's along-track means of up to ~120 km.
    Each iteration shrinks the error by another factor ~mu_S/|r| (< 0.02),
    so two leave it at metres. A band without `mean_rsw_km` (v2, or PI-GAT
    with the correction off) returns `r` itself, untouched."""
    mu = band.get("mean_rsw_km")
    if mu is None:
        return r
    r = np.asarray(r, float)
    mu = np.asarray(mu, float)
    p = r - rsw_matrix(r, v) @ mu
    for _ in range(2):
        p = r - rsw_matrix(p, v) @ mu
    return p


def _chan_pc(u: float, v: float, tol: float = 1e-12, max_terms: int = 20000) -> float:
    """Chan's series for a 2D Gaussian integrated over a disk.

    u = R^2 / (sx * sy), v = (mx/sx)^2 + (my/sy)^2. Exact for isotropic
    covariance (it is the Marcum-Q identity), a standard few-percent
    approximation for anisotropic cases — appropriate to TLE-grade inputs.

    Pc = sum_m Poisson(m; v/2) * P[Poisson(u/2) > m], built iteratively so
    nothing overflows. Callers must keep u, v below ~2e4 (series length);
    pc_2d handles the near-deterministic extremes analytically.

    The Poisson tail is accumulated directly rather than as `1 - cdf`. For the
    inputs this system actually sees — a 10 m hard-body radius against
    tens-of-km TLE uncertainty gives u ~ 1e-6 — that complement is
    `1 - 0.9999995`, which throws away most of the significant digits even in
    double precision, and all of them in single. `expm1` gives the m = 0 tail,
    the dominant term in that regime, without ever forming the difference.

    This was found by porting the routine to f32 for the flight software, where
    the same expression returned a hard zero rather than a small number; the
    double-precision version was quietly losing about six digits on the
    smallest probabilities. See fsw/docs/phase-4.md.

    The later tails are not formed by subtraction either (2026-12-02). The
    recurrence P[X > k] = P[X > k-1] - pmf(k) cancels as soon as the tail is
    small against the pmf -- for u/2 << k the true tail is ~pmf(k+1), a factor
    u/(2k) below the pmf -- so it left rounding residue of order eps * tail
    where the true value is far smaller. With v large the Poisson(v/2)
    weights near m ~ v/2 are O(0.02), and they amplified that residue into a
    fake Pc: up to 5e-20 where the true value was below 1e-60, and up to 1e9x
    too high between 1e-30 and 1e-12 (measured on 11k real evaluations; never
    above 1e-12, so no alert was ever affected). While u/2 < (k+2)/2 the tail
    is now summed directly, pmf(k+1) * (1 + x/(k+2) + x^2/((k+2)(k+3)) + ...),
    an all-positive series whose terms shrink by at least half; above that the
    tail is a large fraction of the pmf and the subtraction is harmless.
    """
    import math

    half_u, half_v = u / 2.0, v / 2.0

    weight = math.exp(-half_v)      # Poisson(v/2) pmf at m
    pmf = math.exp(-half_u)         # exp(-u/2) * (u/2)^m / m!, at m = 0
    tail = -math.expm1(-half_u)     # P[Poisson(u/2) > 0], no cancellation
    pc = 0.0
    weight_mass = 0.0
    for m in range(max_terms):
        pc += weight * tail
        weight_mass += weight
        if weight_mass > 1.0 - tol:
            break
        weight *= half_v / (m + 1)
        pmf *= half_u / (m + 1)     # now pmf(k), k = m + 1
        tail = _poisson_tail_next(tail, pmf, half_u, m + 1)
    return min(max(pc, 0.0), 1.0)


def _poisson_tail_next(prev_tail: float, pmf_k: float, x: float, k: int) -> float:
    """P[Poisson(x) > k] given P[X > k-1] and pmf(k), without cancellation.

    Small tail (x < (k+2)/2): sum it directly, pmf(k+1) * S with
    S = 1 + x/(k+2) + x^2/((k+2)(k+3)) + ..., terms falling by >= 1/2, stopped
    at 1e-17 relative (at most ~60 terms, usually 2-3). Otherwise the
    subtraction P[X > k-1] - pmf(k), which is well conditioned there.
    Mirrored in fsw-core conjunction.rs::poisson_tail_next."""
    if x < 0.5 * (k + 2):
        s, term, i = 1.0, 1.0, 1
        while i < 64:
            term *= x / (k + 1 + i)
            s += term
            if term < 1e-17 * s:
                break
            i += 1
        return pmf_k * x / (k + 1) * s
    return max(prev_tail - pmf_k, 0.0)


# Chan's series is used while both u and v stay below this; beyond it the
# disk is integrated directly (_disk_pc_quadrature). Mirrored in
# fsw-core/src/conjunction.rs as SERIES_LIMIT.
SERIES_LIMIT = 1000.0

# Gauss-Kronrod 7/15 (QUADPACK qk15): Kronrod abscissae on [0, 1] (the last is
# the centre), Kronrod weights, and the 7-point Gauss weights at the odd
# Kronrod abscissae (xgk[1], xgk[3], xgk[5], centre).
_GK_X = (0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
         0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
         0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
         0.207784955007898467600689403773245, 0.0)
_GK_WK = (0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
          0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
          0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
          0.204432940075298892414161999234649, 0.209482141084727828012999174891714)
_GK_WG = (0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
          0.381830050505118944950369775488975, 0.417959183673469387755102040816327)
# Panels the adaptive quadrature may use (a fixed array onboard).
QUAD_MAX_PANELS = 64
# Integrand factors below exp(-QUAD_K^2 / 2) ~ 1e-314 are dropped from the
# domain: their contribution is below double precision's range anyway.
QUAD_K = 38.0


def _gauss_interval_mass(lo: float, hi: float) -> float:
    """Phi(hi) - Phi(lo), lo <= hi, without cancellation anywhere: a
    difference of upper tails above zero, of lower tails below, and a sum of
    two erfs when the interval straddles zero (a short chord across the axis
    is ~2h phi(0), which `1 - erfc - erfc` would cancel)."""
    import math
    r2 = math.sqrt(2.0)
    if lo >= 0.0:
        return 0.5 * (math.erfc(lo / r2) - math.erfc(hi / r2))
    if hi <= 0.0:
        return 0.5 * (math.erfc(-hi / r2) - math.erfc(-lo / r2))
    return 0.5 * (math.erf(hi / r2) + math.erf(-lo / r2))


def _disk_pc_quadrature(s1: float, s2: float, m1: float, m2: float, hbr_km: float,
                        rtol: float = 1e-10) -> float:
    """Mass of N(0, diag(s1^2, s2^2)) over the disk of radius R at (m1, m2).

    Exact up to quadrature error (relative `rtol`), for any aspect ratio and
    any miss -- the regime Chan's series cannot reach. With the major axis a
    (sigma S, centre ma) outside and the minor axis b (sigma s, centre mb)
    inside, the inner integral is a normal-CDF difference over the chord:

        Pc = int phi(a; S) [Phi((mb + h)/s) - Phi((mb - h)/s)] da,
        h = sqrt(R^2 - (a - ma)^2).

    Substituting a = ma + R sin(t), t in [-pi/2, pi/2], gives h = R cos(t) and
    removes the square-root endpoint singularity. The t-domain is cut to where
    either factor can exceed exp(-QUAD_K^2/2) (beyond it the answer is below
    double range), split at the angles where the integrand peaks or switches
    on, and integrated by globally adaptive Gauss-Kronrod 7/15 over at most
    QUAD_MAX_PANELS panels. Every bound is fixed, so the same algorithm runs
    onboard (fsw-core conjunction.rs::disk_pc_quadrature).
    """
    import math
    R = float(hbr_km)
    if R <= 0.0:
        return 0.0
    if s1 >= s2:
        S, ma, s, mb = s1, m1, s2, abs(m2)
    else:
        S, ma, s, mb = s2, m2, s1, abs(m1)
    K = QUAD_K

    # Domain: the major-axis factor needs |ma + R sin t| <= K S ...
    lo_sin = max(-1.0, (-K * S - ma) / R)
    hi_sin = min(1.0, (K * S - ma) / R)
    if lo_sin > hi_sin:
        return 0.0
    t_lo, t_hi = math.asin(lo_sin), math.asin(hi_sin)
    # ... and the chord must come within K s of the major axis: R cos t >= mb - K s.
    reach = mb - K * s
    if reach > R:
        return 0.0
    if reach > 0.0:
        t_max = math.acos(reach / R)
        t_lo, t_hi = max(t_lo, -t_max), min(t_hi, t_max)
        if t_lo >= t_hi:
            return 0.0

    inv = 1.0 / (S * math.sqrt(2.0 * math.pi))

    def f(t: float) -> float:
        a = (ma + R * math.sin(t)) / S
        h = R * math.cos(t)
        return R * math.cos(t) * inv * math.exp(-0.5 * a * a) * _gauss_interval_mass(
            (mb - h) / s, (mb + h) / s)

    def gk(a: float, b: float) -> tuple[float, float]:
        c, hw = 0.5 * (a + b), 0.5 * (b - a)
        fc = f(c)
        k, g = _GK_WK[7] * fc, _GK_WG[3] * fc
        for j in range(7):
            f1, f2 = f(c - hw * _GK_X[j]), f(c + hw * _GK_X[j])
            k += _GK_WK[j] * (f1 + f2)
            if j % 2 == 1:
                g += _GK_WG[j // 2] * (f1 + f2)
        return k * hw, abs(k - g) * hw

    # Initial panels split where the integrand peaks or switches on: the
    # major-axis peak (sin t = -ma/R), the chord reaching the major axis
    # (R cos t = mb), and t = 0.
    cuts = {t_lo, t_hi}
    for t in (math.asin(min(1.0, max(-1.0, -ma / R))), 0.0):
        cuts.add(t)
    if mb < R:
        c = math.acos(mb / R)
        cuts.update((-c, c))
    edges = sorted(t for t in cuts if t_lo <= t <= t_hi)
    panels = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            panels.append((a, b, *gk(a, b)))
    tol = max(rtol, 64.0 * 2.220446049250313e-16)
    while panels:
        total = sum(p[2] for p in panels)
        err = sum(p[3] for p in panels)
        if err <= tol * abs(total) or len(panels) >= QUAD_MAX_PANELS:
            break
        i = max(range(len(panels)), key=lambda j: panels[j][3])
        a, b, _, _ = panels.pop(i)
        m = 0.5 * (a + b)
        panels.append((a, m, *gk(a, m)))
        panels.append((m, b, *gk(m, b)))
    return min(max(sum(p[2] for p in panels), 0.0), 1.0)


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
    mu = np.array([d, 0.0])
    mu_p = q.T @ mu
    sx, sy = float(np.sqrt(w[0])), float(np.sqrt(w[1]))
    u = hbr_km * hbr_km / (sx * sy)
    v = float((mu_p[0] / sx) ** 2 + (mu_p[1] / sy) ** 2)
    if u > SERIES_LIMIT or v > SERIES_LIMIT:
        # Outside the series' range (uncertainty tiny vs the disk, or the miss
        # tens of sigma out): integrate the disk directly. This replaced a
        # straight-boundary shortcut, Phi((R - d)/sigma_r), which is the mass
        # of the whole half-plane beyond the disk's nearest edge. That is
        # only close to the disk's mass when the disk is large against the
        # covariance; for a thin, tilted encounter ellipse it returned
        # Pc ~ 0.15 at a 20 km miss where the integral is ~1e-220.
        pc = _disk_pc_quadrature(sx, sy, float(mu_p[0]), float(mu_p[1]), hbr_km)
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


def pc_band(
    r1: np.ndarray, v1: np.ndarray,
    r2: np.ndarray, v2: np.ndarray,
    band1: dict, band2: dict,
    hbr_km: float,
) -> dict:
    """Pc at the nominal covariance, plus the range implied by the uncertainty
    model's own calibrated spread.

    A single Pc reports more confidence than the inputs support. The learned
    model predicts a *distribution* of position error, so the covariance handed
    to the integral is itself uncertain, and re-running the integral at the
    68.3% and 99.7% equivalent-Gaussians brackets what that costs.

    Deterministic — three evaluations of the same short-encounter formulation,
    not a Monte Carlo — so it is cheap enough to run inside the screening loop.

    Note the endpoints are not ordered a priori: growing the covariance spreads
    probability out of the hard-body disk when the miss is small and sweeps more
    into it when the miss is large, so `pc_lo`/`pc_hi` are taken as the min and
    max of what the three actually produce rather than assumed from the input
    ordering.
    """
    # Each object independently: a full RSW covariance where its band has one
    # (`cov_<end>`), else the diagonal from its sigma vector; and a mean-error
    # position shift where its band has `mean_rsw_km`. The covariance frame is
    # taken at the predicted state (a rotation of ~mu_S/|r| < 1 deg).
    p1, p2 = _band_position(band1, r1, v1), _band_position(band2, r2, v2)
    nominal = pc_2d(p1, v1, p2, v2,
                    _band_covariance(band1, "nominal", r1, v1),
                    _band_covariance(band2, "nominal", r2, v2), hbr_km)
    if p1 is not r1 or p2 is not r2:
        # Mean correction applied. Pc and the encounter-plane geometry
        # (miss_plane_km, plane_cov_*) are the corrected ones -- that is the
        # point of the correction. But `miss_km` stays the SGP4 miss, |r2 - r1|:
        # screening stores it next to the event's SGP4 geometry, alerts on it
        # and found the candidate with it, so it has to agree with them. The
        # corrected miss is reported separately.
        nominal["miss_corrected_km"] = nominal["miss_km"]
        nominal["miss_km"] = float(np.linalg.norm(np.asarray(r2, float) - np.asarray(r1, float)))
    if not (band1.get("spread") and band2.get("spread")):
        nominal["pc_lo"] = nominal["pc_hi"] = nominal["pc"]
        nominal["pc_band"] = False
        return nominal

    values = [nominal["pc"]]
    for end in ("lo", "hi"):
        got = pc_2d(p1, v1, p2, v2,
                    _band_covariance(band1, end, r1, v1),
                    _band_covariance(band2, end, r2, v2), hbr_km)
        values.append(got["pc"])
        # Keep each end's projected covariance too: the encounter view draws
        # the ellipse the number actually came from, and a band of Pc values
        # with only the nominal ellipse drawn would be a picture of one of them.
        nominal[f"plane_cov_{end}_km2"] = got["plane_cov_km2"]
    nominal["pc_lo"] = float(min(values))
    nominal["pc_hi"] = float(max(values))
    nominal["pc_band"] = True
    return nominal
