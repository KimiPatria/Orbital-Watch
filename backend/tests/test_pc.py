import numpy as np
import pytest

import math

from app.astro.pc import _chan_pc, _disk_pc_quadrature, covariance_teme, pc_2d, pc_band


def _head_on(miss_km: float):
    """Two objects crossing at right angles, closest approach = miss_km."""
    r1 = np.array([7000.0, 0.0, 0.0])
    v1 = np.array([0.0, 7.5, 0.0])
    r2 = r1 + np.array([0.0, 0.0, miss_km])
    v2 = np.array([7.5, 0.0, 0.0])
    return r1, v1, r2, v2


def test_pc_isotropic_matches_closed_form():
    # For an isotropic in-plane covariance sigma^2*I and a dead-center pass,
    # Pc = 1 - exp(-R^2 / (2 sigma^2)) exactly.
    r1, v1, r2, v2 = _head_on(0.0)
    sigma = 0.5  # km
    c1 = np.eye(3) * sigma**2 / 2
    c2 = np.eye(3) * sigma**2 / 2
    hbr = 0.2
    result = pc_2d(r1, v1, r2, v2, c1, c2, hbr)
    expected = 1 - np.exp(-(hbr**2) / (2 * sigma**2))
    assert result["pc"] == pytest.approx(expected, rel=1e-3)


def test_pc_decreases_with_miss_distance():
    sigma = 1.0
    c = np.eye(3) * sigma**2
    pcs = []
    for miss in (0.1, 1.0, 5.0, 20.0):
        r1, v1, r2, v2 = _head_on(miss)
        pcs.append(pc_2d(r1, v1, r2, v2, c, c, 0.01)["pc"])
    assert pcs == sorted(pcs, reverse=True)
    assert pcs[-1] < 1e-10


def test_pc_bounded():
    r1, v1, r2, v2 = _head_on(0.0)
    tiny = np.eye(3) * 1e-8
    result = pc_2d(r1, v1, r2, v2, tiny, tiny, 5.0)
    assert 0.0 <= result["pc"] <= 1.0
    assert result["pc"] > 0.99  # certain hit


def test_covariance_from_rsw_sigmas():
    r = np.array([7000.0, 0.0, 0.0])
    v = np.array([0.0, 7.5, 0.0])
    c = covariance_teme(np.array([0.1, 1.0, 0.2]), r, v)
    assert c.shape == (3, 3)
    assert np.allclose(c, c.T)
    eigvals = np.sort(np.linalg.eigvalsh(c))
    assert eigvals[0] == pytest.approx(0.01, rel=1e-9)   # 0.1^2
    assert eigvals[-1] == pytest.approx(1.0, rel=1e-9)   # 1.0^2


# --- Pc band: the integral re-run at each end of the calibrated sigma band ---

def _band(sigma_km: float, lo: float, hi: float) -> dict:
    """A sigma band as UncertaintyModel.sigma_band_rsw_km reports one."""
    return {
        "lo": np.full(3, lo),
        "nominal": np.full(3, sigma_km),
        "hi": np.full(3, hi),
        "spread": True,
    }


def test_pc_band_brackets_the_nominal_value():
    r1, v1, r2, v2 = _head_on(1.0)
    out = pc_band(r1, v1, r2, v2, _band(0.5, 0.25, 1.5), _band(0.5, 0.25, 1.5), 0.02)
    assert out["pc_band"] is True
    assert out["pc_lo"] <= out["pc"] <= out["pc_hi"]
    assert out["pc_lo"] < out["pc_hi"]          # a real band, not a degenerate one


def test_pc_band_collapses_when_the_model_cannot_express_a_spread():
    """A v1 artifact has no calibrated quantiles, so the band must collapse to
    the point estimate rather than inventing a width."""
    r1, v1, r2, v2 = _head_on(1.0)
    flat = {"lo": np.full(3, 0.5), "nominal": np.full(3, 0.5),
            "hi": np.full(3, 0.5), "spread": False}
    out = pc_band(r1, v1, r2, v2, flat, flat, 0.02)
    assert out["pc_band"] is False
    assert out["pc_lo"] == out["pc"] == out["pc_hi"]


def test_pc_band_endpoints_are_not_assumed_from_sigma_ordering():
    """A smaller sigma raises Pc at a close pass and lowers it once the miss is
    many sigma out, so the band cannot just map (lo sigma -> pc_lo). Here the
    tight covariance must produce the *higher* Pc, i.e. pc_hi."""
    r1, v1, r2, v2 = _head_on(0.5)
    out = pc_band(r1, v1, r2, v2, _band(1.0, 0.2, 3.0), _band(1.0, 0.2, 3.0), 0.05)
    tight = pc_2d(r1, v1, r2, v2, np.eye(3) * 0.04, np.eye(3) * 0.04, 0.05)["pc"]
    wide = pc_2d(r1, v1, r2, v2, np.eye(3) * 9.0, np.eye(3) * 9.0, 0.05)["pc"]
    assert tight > wide                          # tighter covariance, higher Pc
    assert out["pc_hi"] == pytest.approx(tight, rel=1e-9)
    assert out["pc_lo"] == pytest.approx(wide, rel=1e-9)


def _plane_case(sig_major, sig_minor, tilt, miss_km):
    """_head_on geometry with a chosen encounter-plane covariance: the plane
    is spanned by z (the miss) and w = (1, 1, 0)/sqrt2; the ellipse is tilted
    by `tilt` from the miss axis and split evenly between the two objects."""
    r1, v1, r2, v2 = _head_on(miss_km)
    ct, st = math.cos(tilt), math.sin(tilt)
    a, b = sig_major ** 2, sig_minor ** 2
    czz, cww, czw = a * ct * ct + b * st * st, a * st * st + b * ct * ct, (a - b) * ct * st
    w = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    z = np.array([0.0, 0.0, 1.0])
    c = cww * np.outer(w, w) + czz * np.outer(z, z) + czw * (np.outer(w, z) + np.outer(z, w))
    return r1, v1, r2, v2, c / 2, c / 2


def test_thin_tilted_far_miss_is_not_a_false_alert():
    """The near-deterministic shortcut returned Phi((R - d)/sigma_r), the
    half-plane mass: ~0.03 here (a false alert against the 1e-4 gate), at a
    20 km miss with a 20 m disk. The disk integral is ~exp(-69000)."""
    r1, v1, r2, v2, c1, c2 = _plane_case(30.0, 0.05, 1.2, 20.0)
    got = pc_2d(r1, v1, r2, v2, c1, c2, 0.02)
    assert got["pc"] < 1e-300
    sigma_r = math.sqrt(got["plane_cov_km2"][0][0])          # the old branch's input
    assert 0.5 * math.erfc((20.0 - 0.02) / sigma_r / math.sqrt(2)) > 1e-3


@pytest.mark.parametrize("s1,s2,m1,m2,R,want", [
    # Values cross-checked against an independent brute-force polar integral
    # (and the third against a refined strip integral, to 13 digits).
    (100.0, 1e-4, 5.0, 0.0035, 0.01, 7.464360e-5),   # needle straddling the axis, v > 1000
    (1e-3, 5e-4, 0.05, 0.0, 0.05, 0.4990026),        # tiny sigma (u > 1000), on the edge
    (0.2, 1e-4, 0.0, 0.0505, 0.05, 1.3893528e-9),    # thin, just outside the disk
    (1e-3, 5e-4, 0.01, 0.005, 0.05, 1.0),            # tiny sigma, well inside
])
def test_disk_quadrature_reference_values(s1, s2, m1, m2, R, want):
    assert _disk_pc_quadrature(s1, s2, m1, m2, R) == pytest.approx(want, rel=1e-6)
    # the axes can be given in either order
    assert _disk_pc_quadrature(s2, s1, m2, m1, R) == pytest.approx(want, rel=1e-6)


def test_disk_quadrature_matches_the_isotropic_closed_form():
    # dead centre, isotropic: 1 - exp(-R^2 / (2 s^2))
    for s, R in ((1.0, 0.2), (0.01, 0.05), (3.0, 1e-3)):
        want = -math.expm1(-R * R / (2 * s * s))
        assert _disk_pc_quadrature(s, s, 0.0, 0.0, R) == pytest.approx(want, rel=1e-8)


def test_quadrature_agrees_with_chan_where_both_apply():
    """Chan is an equal-area approximation for anisotropic covariance (a few
    percent; 8% on the worst of these synthetic draws, within 0.4% on every
    real event with Pc > 1e-8), so this checks the two methods agree to that
    level, not to quadrature precision."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        sx = 10 ** rng.uniform(-1, 1)
        sy = sx * 10 ** rng.uniform(-1, 0)
        R = 10 ** rng.uniform(-3, -1.5)
        mx, my = rng.normal(0, 3 * sx), rng.normal(0, 3 * sy)
        u, v = R * R / (sx * sy), (mx / sx) ** 2 + (my / sy) ** 2
        exact = _disk_pc_quadrature(sx, sy, mx, my, R)
        if exact > 1e-200:
            assert _chan_pc(u, v) == pytest.approx(exact, rel=0.15), (sx, sy, mx, my, R)


def test_chan_tail_has_no_cancellation_floor():
    """The P[X > k] = P[X > k-1] - pmf(k) recurrence left eps-sized residue
    that the large Poisson(v/2) weights amplified: Chan returned ~1e-20 where
    the true value is ~exp(-v/2) * u/2 ~ 1e-208."""
    u, v = 1.8e-5, 934.0
    got = _chan_pc(u, v)
    assert 0 < got < 1e-200
    # isotropic, so Chan is exact (Marcum Q): compare with the disk integral
    s = 1.0
    R = math.sqrt(u) * s
    exact = _disk_pc_quadrature(s, s, math.sqrt(v) * s, 0.0, R)
    assert got == pytest.approx(exact, rel=1e-6)
