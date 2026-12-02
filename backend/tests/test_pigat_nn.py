"""PI-GAT numpy forward and calibration helpers (numpy only -- no torch here).

The fixture `fixtures/pigat_tiny.json` is a d=8, 2-head network with random
weights exported by `training/make_pigat_fixture.py` through the trainer's own
`export_artifact_json`; its golden vectors are torch float64 outputs from the
rounded weights. Regenerate it only when the forward pass changes.
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import sys

import numpy as np
import pytest

from app.ml import pigat_nn as pn

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "pigat_tiny.json"
NODE = [f"tiny_node_{i}" for i in range(5)]
EDGE = [f"tiny_edge_{i}" for i in range(4)]

# chi^2_3 quantiles, 50-digit Decimal bisection on the regularised incomplete
# gamma series P(3/2, x/2) -- an independent route from the closed-form CDF.
CHI2_3 = {
    0.5: 2.3659738843753382661,
    0.683: 3.5291585447628123310,
    0.95: 7.8147279032511799553,
    0.954: 8.0005664657713211351,
    0.99: 11.344866730144371931,
    0.997: 13.931422665512083374,
}


@pytest.fixture(scope="module")
def art() -> dict:
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def net(art) -> pn.PigatNet:
    return pn.PigatNet(art, NODE, EDGE)


def _inputs(art) -> dict:
    return {k: np.asarray(v) for k, v in art["golden"]["inputs"].items()}


def test_backend_never_imports_torch():
    assert "torch" not in sys.modules


def test_numpy_forward_matches_torch_golden(art, net):
    out = net.forward(**_inputs(art))
    for k, ref in art["golden"]["outputs"].items():
        np.testing.assert_allclose(out[k], np.asarray(ref), rtol=1e-6, atol=1e-12, err_msg=k)
    worst = max(r["max_rel"] for r in net.check_golden().values())
    assert worst < 1e-10, worst


def test_sigma_symmetric_positive_definite_and_cholesky_consistent(art, net):
    out = net.forward(**_inputs(art))
    sig, chol = out["Sigma"], out["chol"]
    np.testing.assert_array_equal(sig, np.swapaxes(sig, -1, -2))
    assert np.all(np.linalg.eigvalsh(sig) > 0)
    np.testing.assert_allclose(chol @ np.swapaxes(chol, -1, -2), sig, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.diagonal(out["C"], axis1=-2, axis2=-1), 1.0, rtol=1e-14)
    assert np.max(np.abs(out["C"] - np.eye(3))) > 0.05   # the fixture is genuinely correlated


def test_isolated_query_is_well_defined(art, net):
    g = _inputs(art)
    assert not np.any(g["q_ei"][1] == 0)                # query 0 has zero incoming edges
    full = net.forward(**g)
    alone = net.forward(np.zeros((0, 5)), np.zeros((2, 0), int), np.zeros((0, 4)),
                        g["q_x"][:1], np.zeros((2, 0), int), np.zeros((0, 4)), g["q_tau"][:1])
    assert np.all(np.isfinite(alone["Sigma"]))
    np.testing.assert_allclose(alone["mu"], full["mu"][:1], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(alone["Sigma"], full["Sigma"][:1], rtol=1e-13, atol=1e-15)


def test_growth_curve_from_cached_embedding(art, net):
    g = _inputs(art)
    h_q = net.encode(*(g[k] for k in ("ctx_x", "ctx_ei", "ctx_ea", "q_x", "q_ei", "q_ea")))
    curve = net.distribution(h_q, np.stack([g["q_tau"], g["q_tau"] * 2.0], 1))
    np.testing.assert_allclose(curve["mu"][:, 0], net.forward(**g)["mu"], rtol=1e-14)
    assert curve["Sigma"].shape == (4, 2, 3, 3)


def test_diag_flag_forces_identity_correlation(art):
    a = copy.deepcopy(art)
    a["config"]["diag"] = True
    out = pn.PigatNet(a, NODE, EDGE).forward(**_inputs(a))
    np.testing.assert_array_equal(out["C"], np.broadcast_to(np.eye(3), out["C"].shape))
    assert np.all(out["Sigma"] * (1 - np.eye(3)) == 0)


def test_feature_list_mismatch_is_refused(art):
    with pytest.raises(ValueError):
        pn.PigatNet(art, NODE[::-1], EDGE)
    with pytest.raises(ValueError):
        pn.PigatNet(art, NODE, EDGE + ["extra"])
    with pytest.raises(ValueError):
        pn.PigatNet(art, NODE, EDGE, query_physics=["n_rad_day"])
    bad = dict(art, format="something-else")
    with pytest.raises(ValueError):
        pn.PigatNet(bad, NODE, EDGE)


# ------------------------------------------------------------- chi^2_3 ----
def _chi2_3_cdf_series(x: float) -> float:
    """Independent check: P(3/2, x/2) by its power series."""
    a, z = 1.5, x / 2.0
    term = s = 1.0 / a
    k = 1
    while term > 1e-18 * s:
        term *= z / (a + k)
        s += term
        k += 1
    return s * math.exp(a * math.log(z) - z) / math.gamma(a)


@pytest.mark.parametrize("level", sorted(CHI2_3))
def test_chi2_3_quantiles(level):
    q = pn.chi2_3_quantile(level)
    assert abs(q - CHI2_3[level]) < 1e-9 * CHI2_3[level]
    assert abs(pn.chi2_3_cdf(q) - level) < 1e-12
    assert abs(_chi2_3_cdf_series(q) - level) < 1e-12


def test_chi2_3_cdf_edges():
    assert pn.chi2_3_cdf(0.0) == 0.0 and pn.chi2_3_cdf(-1.0) == 0.0
    assert pn.chi2_3_cdf(200.0) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError):
        pn.chi2_3_quantile(1.0)


# -------------------------------------------------- covariance helpers ----
def _corr(s):
    d = np.sqrt(np.diagonal(s, axis1=-2, axis2=-1))
    return s / d[..., :, None] / d[..., None, :]


def test_mahalanobis_scale_and_clip(art, net):
    sig = net.forward(**_inputs(art))["Sigma"]
    rng = np.random.default_rng(0)
    e = rng.normal(size=(4, 3))
    d = pn.mahalanobis(e, sig)
    ref = np.sqrt([x @ np.linalg.inv(s) @ x for x, s in zip(e, sig)])
    np.testing.assert_allclose(d, ref, rtol=1e-10)
    # q equal to the Gaussian radius leaves Sigma unchanged; doubling q doubles sigma.
    lv = 0.954
    np.testing.assert_allclose(pn.scale_sigma(sig, math.sqrt(CHI2_3[lv]), lv), sig, rtol=1e-12)
    np.testing.assert_allclose(pn.scale_sigma(sig, 2 * math.sqrt(CHI2_3[lv]), lv), 4 * sig,
                               rtol=1e-12)
    # floor/cap rescale D only: correlation preserved, sigmas clipped
    floor, cap = np.array([0.5, 0.5, 0.5]), np.array([1.0, 8.0, 1.0])
    clipped = pn.clip_sigma(sig, floor, cap)
    s0 = np.sqrt(np.diagonal(sig, axis1=-2, axis2=-1))
    s1 = np.sqrt(np.diagonal(clipped, axis1=-2, axis2=-1))
    np.testing.assert_allclose(s1, np.clip(s0, floor, cap), rtol=1e-12)
    np.testing.assert_allclose(_corr(clipped), _corr(sig), rtol=1e-12, atol=1e-14)
    assert np.any(s0 != np.clip(s0, floor, cap))        # the clip actually bit


def test_marginal_scores_and_uncorrected_covariance():
    sig = np.diag([4.0, 9.0, 1.0])
    np.testing.assert_allclose(pn.marginal_scores(np.array([2.0, -3.0, 0.5]), sig),
                               [1.0, 1.0, 0.5])
    mu = np.array([1.0, 2.0, 0.0])
    np.testing.assert_allclose(pn.uncorrected_covariance(sig, mu), sig + np.outer(mu, mu))


def test_conformal_quantiles_follow_v2_rules():
    rng = np.random.default_rng(1)
    scores = rng.exponential(size=1000)
    q = pn.conformal_quantile(scores, 0.954)
    n = len(scores)
    k = int(np.ceil((n + 1) * 0.954))
    # Same expression as train_uncertainty.conformal_offset. With numpy's
    # "higher" interpolation it lands on the (k+1)-th order statistic, one
    # above the textbook k-th: conservative by one rank, kept for parity
    # with v2 so the two models' coverages are computed identically.
    assert q == np.quantile(scores, k / n, method="higher")
    assert q >= np.sort(scores)[k - 1]
    with pytest.raises(ValueError):
        pn.conformal_quantile(scores[:100], 0.997)        # needs >= 333 points
    regimes = np.array(["leo_low"] * 900 + ["geo"] * 100)
    out, fell = pn.mondrian_quantiles(scores, regimes, 0.954)
    assert "leo_low" in out and "geo" in out and "_global" in out
    assert set(fell) == {"leo_mid", "leo_high", "meo"}
    out, fell = pn.mondrian_quantiles(scores, regimes, 0.997)
    assert "geo" in fell and "leo_low" in out


def test_conformal_table_regime_is_the_one_serving_rule():
    # audit (training, conformal F1): serving and the trainer's val metrics
    # share this rule. A regime in `fallbacks` or without an entry -> _global;
    # any other regime is read as stored (its entry already holds _global at
    # the levels it lacked calibration rows for).
    g = {"0.5": 1.0, "0.997": 9.0}
    tab = {"joint": {"_global": g, "meo": {"0.5": 1.5, "0.997": 9.0}, "geo": dict(g)},
           "marginal": {"_global": {}, "meo": {}, "geo": {}}, "fallbacks": ["geo"]}
    assert pn.conformal_table_regime(tab, "meo") == "meo"
    assert pn.conformal_table_regime(tab, "geo") == "_global"
    assert pn.conformal_table_regime(tab, "leo_low") == "_global"      # no entry
    del tab["marginal"]["meo"]
    assert pn.conformal_table_regime(tab, "meo") == "_global"          # incomplete entry


def test_production_artifact_serves_meo_its_own_lower_levels():
    # the real cal split has 86 meo rows: own quantiles at 0.5 / 0.683 / 0.954,
    # _global at 0.997 (< 333 rows); `fallbacks` lists only regimes on _global
    # at every level, so the val metrics and serving read the same numbers
    path = pathlib.Path(__file__).resolve().parents[1] / "ml_artifacts" / "pigat_model.json"
    if not path.exists():
        pytest.skip("no production PI-GAT artifact")
    art = json.loads(path.read_text(encoding="utf-8"))
    for block in ("conformal", "conformal_isolated"):
        for cs in ("uncorrected", "corrected"):
            tab = art[block][cs]
            for regime, n in tab["n"].items():
                if regime == "_global":
                    continue
                use = pn.conformal_table_regime(tab, regime)
                assert (use == "_global") == (n < 50), (block, cs, regime, n)
                for lv, q in tab["joint"][regime].items():
                    need = max(pn.min_calibration_samples(float(lv)), 50)
                    if n < need:
                        assert q == tab["joint"]["_global"][lv]
