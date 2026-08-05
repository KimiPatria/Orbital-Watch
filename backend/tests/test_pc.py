import numpy as np
import pytest

from app.astro.pc import covariance_teme, pc_2d, pc_band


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
