import numpy as np
import pytest

from app.astro.pc import covariance_teme, pc_2d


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
