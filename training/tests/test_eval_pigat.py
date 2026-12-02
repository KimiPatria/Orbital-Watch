"""eval_pigat: the statistics (weighted median, cluster bootstrap, pair
correlations), the metric functions on synthetic Gaussians with known
answers, and the hash guard. Fast and synthetic: no dataset, no GPU."""
from __future__ import annotations

import math

import numpy as np
import pytest

import eval_pigat as ev
import train_pigat as tp
from app.ml import pigat_nn as pn

REGIMES = ["leo_low", "leo_mid", "geo"]


# --------------------------------------------------------- statistics ---
def test_weighted_median_matches_numpy_on_the_expanded_sample():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 10, 101):
        v = np.sort(rng.normal(size=n))
        assert ev.weighted_median_sorted(v, np.ones(n, int)) == pytest.approx(np.median(v))
        w = rng.integers(0, 4, n)
        if w.sum() == 0:
            w[0] = 1
        assert ev.weighted_median_sorted(v, w) == pytest.approx(np.median(np.repeat(v, w)))


def test_cluster_counts_resample_whole_clusters():
    clusters = np.array([5, 5, 9, 9, 9, 2])
    inv, counts = ev.cluster_counts(clusters, reps=50, seed=1)
    assert counts.shape == (50, 3)
    assert np.all(counts.sum(1) == 3)
    np.testing.assert_array_equal(np.unique(clusters)[inv], clusters)
    # all-ones counts reproduce the plain statistics
    v = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    ones = np.ones((1, 3))
    assert ev.boot_means(v, inv, ones)[0] == pytest.approx(v.mean())
    assert ev.boot_medians(v * 3 + np.arange(6), inv, ones)[0] == pytest.approx(np.median(v * 3 + np.arange(6)))


def test_cluster_bootstrap_widens_for_correlated_clusters_and_covers_the_truth():
    """Rows within a cluster share a random effect: the cluster bootstrap
    interval must be wider than the naive row interval and contain the mean."""
    rng = np.random.default_rng(3)
    k, m = 200, 20
    effect = rng.normal(size=k)
    clusters = np.repeat(np.arange(k), m)
    v = effect[clusters] + 0.1 * rng.normal(size=k * m)
    inv, counts = ev.cluster_counts(clusters, reps=1000, seed=4)
    c = ev.ci(ev.boot_means(v, inv, counts), float(v.mean()))
    assert c["lo"] < 0.0 < c["hi"]
    naive_sd = v.std(ddof=1) / math.sqrt(len(v))
    assert c["boot_sd"] > 3 * naive_sd
    assert 0.0 <= c["frac_gt_0"] <= 1.0


def test_pair_correlation_from_sums_matches_corrcoef():
    rng = np.random.default_rng(5)
    a = rng.normal(size=500)
    b = 0.6 * a + 0.8 * rng.normal(size=500)
    si = rng.integers(0, 7, 500)
    sums = ev.pair_sums(a, b, si, 7)
    r, sign = ev.corr_from_sums(sums.sum(0))
    x, y = np.concatenate([a, b]), np.concatenate([b, a])
    assert r == pytest.approx(np.corrcoef(x, y)[0, 1], rel=1e-12)
    assert sign == pytest.approx(np.mean(np.sign(a) == np.sign(b)))
    assert ev.corr_from_sums(np.zeros(5))[0] != ev.corr_from_sums(np.zeros(5))[0]   # nan below 4 points


def test_cross_correlation_recovers_a_planted_correlation():
    rng = np.random.default_rng(6)
    n_rows, n_snap = 4000, 20
    z = rng.normal(size=n_rows)
    shared = rng.normal(size=n_rows // 2)
    z[0::2] = shared + 0.5 * rng.normal(size=n_rows // 2)      # pairs (2i, 2i+1) correlated
    z[1::2] = shared + 0.5 * rng.normal(size=n_rows // 2)
    si = rng.integers(0, n_snap, n_rows // 2)
    shell = np.stack([np.arange(0, n_rows, 2), np.arange(1, n_rows, 2), si], 1)
    rand = np.stack([rng.permutation(n_rows)[: n_rows // 2], rng.permutation(n_rows)[: n_rows // 2], si], 1)
    pairs = {"co_shell": shell, "conjunction": shell[:0], "random_same_snapshot": rand,
             "random_same_snapshot_regime": rand}
    zz = {"norm": {c: z for c in "RSW"}}
    out = ev.cross_correlation(pairs, zz, n_snap, reps=300, seed=1)
    s = out["stats"]["norm"]["S"]
    assert s["co_shell"]["pearson"]["point"] == pytest.approx(0.8, abs=0.05)
    assert abs(s["random_same_snapshot"]["pearson"]["point"]) < 0.08
    d = s["co_shell_minus_random_same_snapshot_rank"]
    assert d["lo"] > 0.5
    assert s["conjunction"] == {"n": 0}


# ------------------------------------------------------------ metrics ---
def _gauss_outputs(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 3, 3)) * 0.4
    sigma = a @ np.swapaxes(a, 1, 2) + np.diag([0.5, 4.0, 0.2])[None]
    mu = rng.normal(size=(n, 3)) * 0.3
    y = mu + np.einsum("nij,nj->ni", np.linalg.cholesky(sigma), rng.normal(size=(n, 3)))
    reg = rng.choice(REGIMES, n, p=[0.6, 0.35, 0.05])
    return {"y": y, "mu": mu, "Sigma": sigma, "C": ev.corr_from_cov(sigma), "regime": reg.astype(object),
            "type": rng.choice(["PAY", "DEB"], n).astype(object),
            "bucket": rng.choice(["lt1k", "ge10k"], n).astype(object),
            "norad": rng.integers(0, n // 5, n), "dT": rng.normal(size=n), "g_free": rng.normal(size=n)}


def test_metrics_on_a_calibrated_gaussian_hit_their_levels(monkeypatch):
    monkeypatch.setattr(tp, "REGIMES", REGIMES)
    monkeypatch.setattr(ev, "REGIMES", REGIMES)
    cal, test = _gauss_outputs(6000, 1), _gauss_outputs(6000, 2)
    tables = tp.conformal_tables(cal)
    m, rows = ev.arm_metrics(test, tables)
    for name in ev.SETS:
        for lk in ev.LEVEL_KEYS:
            assert m[name]["joint_coverage"][lk] == pytest.approx(float(lk), abs=0.02)
            for v in m[name]["marginal_coverage"][lk]:
                assert v == pytest.approx(float(lk), abs=0.02)
    # corrected residuals are exactly Gaussian: conformal q ~ the chi2_3 radius
    q = tables["corrected"]["joint"]["_global"]["0.954"]
    assert q ** 2 == pytest.approx(pn.chi2_3_quantile(0.954), rel=0.08)
    # logdet bookkeeping: ld = logdet(S) + 3 log(q^2 / chi2)
    sc = rows["corrected"]
    ld = np.linalg.slogdet(test["Sigma"])[1] + 3 * np.log(sc["lv"]["0.954"]["qj"] ** 2 / ev.CHI["0.954"])
    np.testing.assert_allclose(sc["lv"]["0.954"]["ld"], ld)
    assert set(m["uncorrected"]["by_regime"]) == set(REGIMES)
    assert m["mean_correction"]["rmse_corrected_km"][1] < m["mean_correction"]["rmse_sgp4_km"][1]
    # NLL summaries: trimmed mean <= mean, top-10 share in (0, 1)
    nl = m["corrected"]["nll_anchor"]
    assert nl["trimmed_mean_1pct"] <= nl["mean"] and 0 < nl["top10_share_of_sum"] < 1


def test_reliability_curves_follow_the_diagonal_for_a_gaussian(monkeypatch):
    monkeypatch.setattr(ev, "REGIMES", REGIMES)
    cal, test = _gauss_outputs(5000, 3), _gauss_outputs(5000, 4)
    rel = ev.reliability_curves(cal, test, "corrected")
    g = np.asarray(ev.GRID)
    assert np.max(np.abs(np.asarray(rel["joint"]) - g)) < 0.03
    assert np.max(np.abs(np.asarray(rel["joint_raw"]) - g)) < 0.03      # raw Gaussian is calibrated too
    for c in "RSW":
        assert np.max(np.abs(np.asarray(rel["marginal"][c]) - g)) < 0.03
        assert np.max(np.abs(np.asarray(rel["marginal_raw"][c]) - g)) < 0.03


def test_gaussian_level_z():
    assert ev.gaussian_level_z(0.683) == pytest.approx(1.0, abs=2e-3)
    assert ev.gaussian_level_z(0.954) == pytest.approx(1.995, abs=2e-3)


def test_jsonable_handles_numpy_and_nonfinite():
    out = ev.jsonable({"a": np.float32(1.5), "b": np.array([1, 2]), "c": float("nan"), 3: np.bool_(True)})
    assert out == {"a": 1.5, "b": [1, 2], "c": None, "3": True}


# ---------------------------------------------------------- hash guard --
def test_hash_guard_detects_any_change(tmp_path):
    files = []
    for i in range(3):
        p = tmp_path / f"A4_s{i}.json"
        p.write_text("{}" + " " * i, encoding="utf-8")
        files.append(p)
    g = ev.HashGuard(files, root=tmp_path)
    g.verify("unchanged")
    assert g.to_dict()["checks"][-1]["unchanged"] is True
    assert set(g.to_dict()["sha256"]) == {"A4_s0.json", "A4_s1.json", "A4_s2.json"}
    files[1].write_text('{"x": 1}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="A4_s1.json"):
        g.verify("after edit")
    with pytest.raises(FileNotFoundError):
        ev.HashGuard([tmp_path / "missing.json"], root=tmp_path)


def test_guarded_paths_cover_runs_sweeps_summary_and_artifacts(tmp_path):
    for name in ("A2_s0.json", "A4_s1.json", "sweep_c3.json", "summary.json", "eval.json", "train.log"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    names = [p.name for p in ev.guarded_paths(tmp_path)]
    assert {"A2_s0.json", "A4_s1.json", "sweep_c3.json", "summary.json"} <= set(names)
    assert "eval.json" not in names and "train.log" not in names
    assert ev.PROD_PATH.name in names and ev.V2_PATH.name in names
