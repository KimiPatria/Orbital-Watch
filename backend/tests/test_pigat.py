"""PI-GAT serving integration (numpy only -- never imports torch).

Covers docs/pigat-design.md sections 5.1 and 7: the split context/query
forward against the torch golden vectors, the calibrated band (PD covariances,
ordering, the uncorrected/corrected sets, isolated tables), dispatch through
`UncertaintyModel()` and its fallbacks, the serving context's causality and
caching on a synthetic SQLite archive, and the `pc.py` extension (full RSW
covariance, mean shift) including bit-identity for existing v2 bands.

The trained artifact does not exist yet, so the serving tests run on a
numpy-random network with the *real* feature lists (d=8, 2 heads) plus
synthetic conformal tables built with the real `mondrian_quantiles` helper.
Parity of the numpy forward with torch is established by the committed tiny
fixture's golden vectors (`test_split_forward_matches_torch_golden`).
"""
from __future__ import annotations

import copy
import json
import math
import pathlib
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sgp4 import exporter
from sgp4.api import WGS72, Satrec

from app.astro.frames import rsw_matrix
from app.astro.pc import covariance_teme, pc_2d, pc_band
from app.astro.tle import MU_EARTH, R_EARTH, datetime_to_jd, parse_tle
from app.core.config import settings
from app.core.db import get_conn, tx
from app.ml import artifacts
from app.ml import pigat as pg
from app.ml import pigat_features as pf
from app.ml import pigat_nn as pn
from app.ml.features import UNCERTAINTY_REGIMES
from app.ml.uncertainty import UncertaintyModel, quantile_model

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "pigat_tiny.json"
BASE = datetime(2026, 3, 1, tzinfo=timezone.utc)
LEVELS = [0.5, 0.683, 0.954, 0.997]
REGIMES = [r["name"] for r in UNCERTAINTY_REGIMES]


# ================================================================ helpers ==

def _tiny() -> dict:
    with open(FIXTURE, encoding="utf-8") as f:
        return json.load(f)


def _random_weights(rng, f_node, f_edge, d=8, heads=2, d_edge=4, d_drag=4) -> dict:
    """Weights with the trainer's key names and shapes (cf. the tiny fixture)."""
    def lin(name, out_dim, in_dim, bias=True):
        w[name + ".weight"] = (rng.normal(size=(out_dim, in_dim)) / math.sqrt(in_dim)).tolist()
        if bias:
            w[name + ".bias"] = (0.1 * rng.normal(size=out_dim)).tolist()

    w: dict = {}
    lin("node_enc1", d, f_node)
    lin("node_enc2", d, d)
    lin("edge_enc", d_edge, f_edge)
    for i in range(3):
        p = f"gat.{i}."
        w[p + "att"] = rng.normal(size=(heads, d // heads)).tolist()
        lin(p + "w_s", d, d)
        lin(p + "w_t", d, d, bias=False)
        lin(p + "w_e", d, d_edge, bias=False)
        lin(p + "w_v", d, d)
        lin(p + "w_ev", d, d_edge, bias=False)
        lin(p + "w_o", d, d)
        w[p + "ln1.weight"] = (1.0 + 0.1 * rng.normal(size=d)).tolist()
        w[p + "ln1.bias"] = (0.1 * rng.normal(size=d)).tolist()
        lin(p + "ffn1", 2 * d, d)
        lin(p + "ffn2", d, 2 * d)
        w[p + "ln2.weight"] = (1.0 + 0.1 * rng.normal(size=d)).tolist()
        w[p + "ln2.bias"] = (0.1 * rng.normal(size=d)).tolist()
    lin("head1", d, d + 3)
    lin("head2", d, d)
    lin("head3", 9, d)
    lin("drag1", d_drag, d)
    lin("drag2", 2, d_drag)
    return w


def _conformal_set(rng, scale: float, sparse_regime: str = "meo") -> dict:
    """Mondrian tables from heavy-tailed synthetic scores, via the real helper.
    `sparse_regime` gets too few points and must fall back to _global."""
    n_per = {r: 1500 for r in REGIMES}
    n_per[sparse_regime] = 20
    regs = np.concatenate([[r] * n for r, n in n_per.items()])
    # Gaussian scale mixture: heavy tails like real TLE errors
    e = rng.normal(size=(len(regs), 3)) * np.exp(rng.normal(0.0, 0.8, (len(regs), 1))) * scale
    joint_s = np.linalg.norm(e, axis=1)
    out = {"joint": {}, "marginal": {}, "n": dict(n_per), "fallbacks": []}
    per_level_j, per_level_m = {}, {}
    for L in LEVELS:
        qj, fb = pn.mondrian_quantiles(joint_s, regs, L)
        per_level_j[L] = qj
        out["fallbacks"] = sorted(set(out["fallbacks"]) | set(fb))
        per_level_m[L] = [pn.mondrian_quantiles(np.abs(e[:, k]), regs, L)[0] for k in range(3)]
    for r in REGIMES + ["_global"]:
        if r not in per_level_j[LEVELS[0]]:
            continue
        out["joint"][r] = {str(L): per_level_j[L][r] for L in LEVELS}
        out["marginal"][r] = {str(L): [per_level_m[L][k][r] for k in range(3)] for L in LEVELS}
    return out


def serving_artifact(seed: int = 0, diag: bool = False, use_graph: bool = True) -> dict:
    """A 5.1-shaped artifact: random network, real feature lists, synthetic
    conformal tables. Isolated tables are deliberately wider (x1.6) and the
    corrected set narrower (x0.8) so a test can tell which one was used."""
    rng = np.random.default_rng(seed)
    v2 = artifacts.load_uncertainty_artifact()
    cfg = dict(_tiny()["config"])
    cfg.update(f_node=len(pf.NODE_FEATURES), f_edge=len(pf.EDGE_FEATURES), diag=diag,
               use_graph=use_graph, mu_scale_km=[0.3, 4.0, 0.2],
               log_sigma_bias=[-0.5, 1.5, -1.0])
    return {
        "format": pn.ARTIFACT_FORMAT,
        "node_features": list(pf.NODE_FEATURES),
        "edge_features": list(pf.EDGE_FEATURES),
        "query_physics": list(pf.QUERY_PHYSICS),
        "config": cfg,
        "weights": _random_weights(rng, len(pf.NODE_FEATURES), len(pf.EDGE_FEATURES)),
        "kind": "pigat_conformal", "version": 1, "trained_at": "2026-11-30T00:00:00+00:00",
        "arm": "TEST", "seed": seed, "selected_by": "test fixture",
        "levels": LEVELS, "sigma_anchor_level": 0.683,
        "sigma_floor_km": v2["sigma_floor_km"], "sigma_cap_km": v2["sigma_cap_km"],
        "maneuver_screening": v2.get("maneuver_screening", {}),
        "conformal": {"uncorrected": _conformal_set(rng, 1.0),
                      "corrected": _conformal_set(rng, 0.8)},
        "conformal_isolated": {"uncorrected": _conformal_set(rng, 1.6),
                               "corrected": _conformal_set(rng, 1.3)},
        "_artifact_file": "test_pigat_artifact",
    }


@pytest.fixture(autouse=True)
def _fresh_caches():
    pg.clear_caches()
    yield
    pg.clear_caches()


@pytest.fixture(scope="module")
def art() -> dict:
    return serving_artifact()


# ------------------------------------------------------ synthetic archive --

def _n_rev_day(alt_km: float) -> float:
    a = R_EARTH + alt_km
    return math.sqrt(MU_EARTH / a**3) * 86400.0 / (2 * math.pi)


def _tle_lines(norad, epoch, alt_km, inc, raan, ecc=0.0008, argp=30.0, ma=0.0, bstar=3e-4):
    jd, fr = datetime_to_jd(epoch)
    s = Satrec()
    s.sgp4init(WGS72, "i", norad, (jd + fr) - 2433281.5, bstar, 0.0, 0.0, ecc,
               math.radians(argp), math.radians(inc), math.radians(ma % 360.0),
               _n_rev_day(alt_km) * 2 * math.pi / 1440.0, math.radians(raan % 360.0))
    return exporter.export_tle(s)


def _archive_rows(rng, n_days=15):
    shells = [(550.0, 53.0), (560.0, 97.6), (800.0, 98.5)]
    types = ["PAY", "DEB", "R/B", "UNK"]
    tle_rows, obj_rows = [], []
    norad = 91000
    for alt, inc in shells:
        for k in range(8):
            norad += 1
            obj_rows.append((norad, types[k % 4]))
            alt_k, inc_k, raan0 = alt + rng.uniform(-15, 15), inc + rng.uniform(-1, 1), rng.uniform(0, 360)
            for d in range(n_days):
                for _ in range(rng.integers(1, 3)):
                    ep = BASE + timedelta(days=d, hours=float(rng.uniform(0, 23.9)))
                    l1, l2 = _tle_lines(norad, ep, alt_k - 0.01 * d, inc_k, raan0 - 5.0 * d,
                                        ma=rng.uniform(0, 360))
                    tle_rows.append((norad, parse_tle(l1, l2).epoch.isoformat(), l1, l2))
    return tle_rows, obj_rows


def _insert(tle_rows, obj_rows=(), weather=True, db=None):
    now = datetime.now(timezone.utc).isoformat()
    with tx(db) as c:
        c.executemany("INSERT OR IGNORE INTO objects (norad_id, object_type) VALUES (?, ?)", obj_rows)
        c.executemany("INSERT OR IGNORE INTO tle_history (norad_id, epoch, line1, line2, source,"
                      " fetched_at) VALUES (?,?,?,?,'test',?)",
                      [(*r, now) for r in tle_rows])
        if weather:
            sw = []
            for d in range(-120, 21):
                day = (BASE + timedelta(days=d)).date().isoformat()
                f107 = 120.0 + 20.0 * math.sin(d / 9.0)
                sw.append((day, f107, f107, 999.0, 5.0 + (d % 7), 20.0, "OBS", now))
            c.executemany("INSERT OR IGNORE INTO space_weather (day, f107_obs, f107_adj, f107_c81,"
                          " ap_avg, kp_sum, data_type, fetched_at) VALUES (?,?,?,?,?,?,?,?)", sw)


@pytest.fixture
def archive():
    """Synthetic archive in the per-test DB; returns the parsed TLEs."""
    tle_rows, obj_rows = _archive_rows(np.random.default_rng(5))
    _insert(tle_rows, obj_rows)
    return [parse_tle(r[2], r[3]) for r in tle_rows]


def _queries_on(tles, day_offset):
    lo = BASE + timedelta(days=day_offset)
    return [t for t in tles if lo <= t.epoch < lo + timedelta(days=1)]


def _all_bands(model, tles, ages=(0.0, 0.5, 2.0, 7.0)):
    for t in tles:
        for a in ages:
            yield t, a, model.sigma_band_for_tle(t, t.epoch + timedelta(days=a))


# ===================================================== numpy-only, parity ==

def test_backend_never_imports_torch():
    assert "torch" not in sys.modules


def test_split_forward_matches_torch_golden():
    """encode_context + encode_queries (what serving caches) == the full forward
    == the torch golden vectors; and feeding L3 only the source rows a query
    uses (serving's shortcut) changes nothing."""
    a = _tiny()
    net = pn.PigatNet(a, a["node_features"], a["edge_features"])
    g = {k: np.asarray(v) for k, v in a["golden"]["inputs"].items()}
    h_c = net.encode_context(g["ctx_x"], g["ctx_ei"], g["ctx_ea"])
    h_q = net.encode_queries(h_c, g["q_x"], g["q_ei"], g["q_ea"])
    np.testing.assert_array_equal(h_q, net.encode(g["ctx_x"], g["ctx_ei"], g["ctx_ea"],
                                                  g["q_x"], g["q_ei"], g["q_ea"]))
    out = net.distribution(h_q, g["q_tau"])
    for k in ("mu", "Sigma", "chol", "C", "sigma"):
        np.testing.assert_allclose(out[k], np.asarray(a["golden"]["outputs"][k]),
                                   rtol=1e-6, atol=1e-12, err_msg=k)
    ei = np.asarray(g["q_ei"], np.int64).reshape(2, -1)
    src, inv = np.unique(ei[0], return_inverse=True)
    sub = net.encode_queries(h_c[src], g["q_x"], np.vstack([inv.reshape(-1), ei[1]]), g["q_ea"])
    np.testing.assert_allclose(sub, h_q, rtol=1e-13, atol=1e-13)


def test_serving_refuses_an_uncalibrated_or_mismatched_artifact():
    tiny = _tiny()
    with pytest.raises(ValueError, match="conformal"):
        pg.validate_artifact(tiny)
    # calibrated but with placeholder feature names: PigatNet refuses it
    tiny.update({k: copy.deepcopy(serving_artifact()[k])
                 for k in ("conformal", "conformal_isolated", "levels")})
    with pytest.raises(ValueError, match="do not match code"):
        pg.PigatUncertaintyModel(tiny)
    bad = serving_artifact()
    del bad["conformal"]["uncorrected"]["joint"]["_global"]["0.997"]
    with pytest.raises(ValueError, match="lacks levels"):
        pg.validate_artifact(bad)


# =============================================================== dispatch ==

def test_dispatch_default_is_the_unchanged_v2_model(monkeypatch):
    monkeypatch.setattr(settings, "uncertainty_model", "quantile")
    m = UncertaintyModel()
    assert type(m) is UncertaintyModel
    assert m.provenance == quantile_model().provenance
    assert "model_dispatch" not in m.provenance


def test_dispatch_serves_pigat_when_requested_and_available(monkeypatch, art):
    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    m = UncertaintyModel()
    assert isinstance(m, pg.PigatUncertaintyModel)
    assert m.provenance["calibration"] == "pigat_conformal"
    assert m.provenance["model"] == "pigat"
    # an explicit artifact always means the v2 class
    assert type(UncertaintyModel(artifacts.load_uncertainty_artifact())) is UncertaintyModel


@pytest.mark.parametrize("loaded, reason", [
    (None, "not found"),
    ("tiny", "conformal"),
    ("broken", "unusable"),
])
def test_dispatch_falls_back_to_v2_with_the_reason(monkeypatch, loaded, reason):
    monkeypatch.setattr(settings, "uncertainty_model", "pigat")

    def load():
        if loaded == "broken":
            raise json.JSONDecodeError("bad", "x", 0)
        return _tiny() if loaded == "tiny" else None

    monkeypatch.setattr(artifacts, "load_pigat_artifact", load)
    m = UncertaintyModel()
    assert type(m) is UncertaintyModel
    d = m.provenance["model_dispatch"]
    assert d["requested"] == "pigat" and d["served"] == "quantile"
    assert reason in d["fallback_reason"]
    assert m.provenance["calibration"] == "conformal"


def test_dispatch_unknown_setting_is_v2_with_a_reason(monkeypatch):
    monkeypatch.setattr(settings, "uncertainty_model", "gaussian_process")
    m = UncertaintyModel()
    assert type(m) is UncertaintyModel
    assert "unknown uncertainty_model" in m.provenance["model_dispatch"]["fallback_reason"]


def test_real_pigat_artifact_absent_means_none():
    """No trained artifact ships yet; the loader says so with None (if track T
    has dropped one in, it must at least validate)."""
    artifacts.load_pigat_artifact.cache_clear()
    got = artifacts.load_pigat_artifact()
    if got is not None:
        pg.validate_artifact(got)
    artifacts.load_pigat_artifact.cache_clear()


# =========================================================== the band ==

def _check_band(band, model):
    assert band["spread"] is True
    assert band["model"] == "pigat"
    for end in ("lo", "nominal", "hi"):
        s = np.asarray(band[end])
        cov = np.asarray(band[f"cov_{end}"])
        assert s.shape == (3,) and cov.shape == (3, 3)
        assert np.all(np.isfinite(s)) and np.all(np.isfinite(cov))
        assert np.all(s >= model.floor - 1e-12) and np.all(s <= model.cap + 1e-12)
        np.testing.assert_array_equal(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0.0
        d = np.sqrt(np.diag(cov))
        assert np.all(d >= model.floor * (1 - 1e-12)) and np.all(d <= model.cap * (1 + 1e-12))
    lo, nom, hi = (np.asarray(band[e]) for e in ("lo", "nominal", "hi"))
    assert np.all(lo <= nom + 1e-12) and np.all(nom <= hi + 1e-12)
    # covariances: Loewner order (nominal - lo and hi - nominal PSD)
    for a, b in (("cov_lo", "cov_nominal"), ("cov_nominal", "cov_hi")):
        assert np.linalg.eigvalsh(np.asarray(band[b]) - np.asarray(band[a])).min() > -1e-9


@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("context", [True, False])
def test_every_band_is_pd_symmetric_ordered_and_clipped(archive, art, correction, context):
    model = pg.PigatUncertaintyModel(art, mean_correction=correction, context=context)
    qs = _queries_on(archive, 10)[:12]
    n = 0
    for _, _, band in _all_bands(model, qs):
        _check_band(band, model)
        assert ("mean_rsw_km" in band) is correction
        assert band["context_mode"] == ("catalog_graph" if context else "isolated")
        n += 1
    assert n == 4 * len(qs) and n > 20
    p = model.provenance
    assert p["calibration"] == "pigat_conformal"
    assert p["conformal_set"] == ("corrected" if correction else "uncorrected")
    assert p["context_mode"] == ("catalog_graph" if context else "isolated")


@pytest.mark.parametrize("correction", [False, True])
def test_band_is_the_design_5_1_formula(archive, art, correction):
    """Recompute one band by hand from the network outputs and the tables."""
    model = pg.PigatUncertaintyModel(art, mean_correction=correction)
    tle = _queries_on(archive, 9)[0]
    at = tle.epoch + timedelta(days=1.7)
    band = model.sigma_band_for_tle(tle, at)
    snap, q = model._query(tle)
    dist = model.net.distribution(q.h_q, np.array([1.7]))
    mu, sig = dist["mu"][0], dist["Sigma"][0]
    S = sig if correction else sig + np.outer(mu, mu)
    tab = art["conformal"]["corrected" if correction else "uncorrected"]
    reg = q.regime
    assert reg not in tab["fallbacks"]
    for end, L, z in (("lo", 0.5, 0.674489750196), ("nominal", 0.683, 1.0), ("hi", 0.997, 3.0)):
        qj, qm = tab["joint"][reg][str(L)], np.asarray(tab["marginal"][reg][str(L)])
        cov = pn.clip_sigma(S * qj**2 / pn.chi2_3_quantile(L), model.floor, model.cap)
        np.testing.assert_allclose(band[f"cov_{end}"], cov, rtol=1e-12, atol=1e-15)
        sv = np.clip(np.sqrt(np.diag(S)) * qm / z, model.floor, model.cap)
        np.testing.assert_allclose(band[end], sv, rtol=1e-12)
    if correction:
        np.testing.assert_allclose(band["mean_rsw_km"], mu, rtol=1e-12)
    np.testing.assert_allclose(model.sigma_for_tle(tle, at), band["nominal"], rtol=0, atol=0)
    qv = model.quantile_for_tle(tle, at, 0.954)
    np.testing.assert_allclose(
        qv, np.clip(np.sqrt(np.diag(S)) * np.asarray(tab["marginal"][reg]["0.954"]),
                    model.floor, model.cap), rtol=1e-12)


def test_sparse_regime_uses_the_global_table(art):
    model = pg.PigatUncertaintyModel(art)
    tab = art["conformal"]["uncorrected"]
    assert "meo" in tab["fallbacks"] and "meo" not in tab["joint"]
    snap = pg._Snapshot(0, pg.MODE_GRAPH, None, None, None, np.zeros((0, 8)), 0, 0, 0)
    qj, qm, used = model._tables(snap, "meo")
    assert used == "_global" and qj is tab["joint"]["_global"]


def test_failed_history_lookup_is_not_cached(archive, art, monkeypatch):
    """Review BE-2: a transient DB error in the query-history lookup must not
    pin degraded features (no rates, type UNK) in a snapshot that never
    expires; the next call retries and gets the real history."""
    import sqlite3
    real = pf.query_nodes

    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    q = _queries_on(archive, 10)[0]
    at = q.epoch + timedelta(days=2)
    model = pg.PigatUncertaintyModel(art)
    monkeypatch.setattr(pf, "query_nodes", locked)
    model.sigma_band_for_tle(q, at)
    assert model.provenance["context"]["recent_queries"][-1]["query_history"].startswith("unavailable")
    monkeypatch.setattr(pf, "query_nodes", real)
    good = model.sigma_band_for_tle(q, at)
    assert model.provenance["context"]["recent_queries"][-1]["query_history"] == "db"
    pg.clear_caches()
    np.testing.assert_allclose(good["nominal"],
                               pg.PigatUncertaintyModel(art).sigma_band_for_tle(q, at)["nominal"])


def test_history_lookup_code_errors_are_not_swallowed(archive, art, monkeypatch):
    """Only DB/IO errors degrade to a node without rates; a code bug raises."""
    monkeypatch.setattr(pf, "query_nodes",
                        lambda *a, **k: (_ for _ in ()).throw(KeyError("bug")))
    q = _queries_on(archive, 10)[0]
    with pytest.raises(KeyError):
        pg.PigatUncertaintyModel(art).sigma_band_for_tle(q, q.epoch)


def test_provenance_n_samples_is_the_fit_row_count(art):
    """Review BE-5: the artifact has no top-level n_samples; report the fit
    rows (the dashboard printed '0 samples'), or None when unknown."""
    with_rows = {**art, "training": {**art.get("training", {}),
                                     "dataset": {"rows": {"fit": 123, "cal": 45}}}}
    with_rows.pop("n_samples", None)
    assert pg.PigatUncertaintyModel(with_rows).provenance["n_samples"] == 123
    bare = {k: v for k, v in art.items() if k not in ("training", "n_samples")}
    assert pg.PigatUncertaintyModel(bare).provenance["n_samples"] is None


def test_scalar_methods_delegate_to_v2(art):
    model = pg.PigatUncertaintyModel(art)
    v2 = quantile_model()
    args = (2.0, 550.0, 0.001, 3e-4)
    np.testing.assert_array_equal(model.sigma_rsw_km(*args), v2.sigma_rsw_km(*args))
    np.testing.assert_array_equal(model.quantile_rsw_km(0.954, *args), v2.quantile_rsw_km(0.954, *args))
    assert "v2 quantile model" in model.provenance["scalar_methods"]


def test_growth_curve_and_diagnostics(archive, art):
    model = pg.PigatUncertaintyModel(art)
    tle = _queries_on(archive, 8)[0]
    curve = model.growth_curve(tle, max_age_days=5.0, n=11)
    assert len(curve) == 11 and curve[0]["age_days"] == 0.0 and curve[-1]["age_days"] == 5.0
    at = tle.epoch + timedelta(days=2.0)
    s = model.sigma_for_tle(tle, at)
    hit = [c for c in curve if abs(c["age_days"] - 2.0) < 1e-12][0]
    np.testing.assert_allclose([hit["sigma_r_km"], hit["sigma_s_km"], hit["sigma_w_km"]], s,
                               rtol=1e-12)
    d = model.diagnostics_for_tle(tle, at)
    for k in ("mu_km", "Sigma_km2", "corr", "sigma_km", "dT_K", "n_neighbours", "mode",
              "neighbours", "band", "weather", "snapshot_day", "tau_days"):
        assert k in d
    assert d["mode"] == "catalog_graph" and d["n_neighbours"] == len(d["neighbours"]) > 0
    assert tle.norad_id not in d["neighbours"]
    c = np.asarray(d["corr"])
    np.testing.assert_allclose(np.diag(c), 1.0, rtol=1e-12)
    assert d["tau_days"] == pytest.approx(2.0)
    json.dumps(d)  # explorer route payload must be JSON-serialisable


def test_diag_arm_covariances_are_diagonal(archive):
    """A5 (C = I): with the mean correction (S = Sigma) every cov is diagonal."""
    model = pg.PigatUncertaintyModel(serving_artifact(seed=3, diag=True), mean_correction=True)
    for _, _, band in _all_bands(model, _queries_on(archive, 10)[:4]):
        for end in ("lo", "nominal", "hi"):
            c = np.asarray(band[f"cov_{end}"])
            assert np.max(np.abs(c - np.diag(np.diag(c)))) <= 1e-12 * np.max(np.abs(c))


# ========================================================== isolated mode ==

def test_isolated_when_context_disabled_uses_isolated_tables(archive, art):
    graph = pg.PigatUncertaintyModel(art, context=True)
    iso = pg.PigatUncertaintyModel(art, context=False)
    tle = _queries_on(archive, 10)[0]
    at = tle.epoch + timedelta(days=1.0)
    bi = iso.sigma_band_for_tle(tle, at)
    bg = graph.sigma_band_for_tle(tle, at)
    snap, q = iso._query(tle)
    assert snap.mode == "isolated" and q.n_neighbours == 0 and snap.n_context == 0
    assert "disabled" in snap.reason
    assert iso.provenance["context"]["recent_queries"][-1]["calibration_table"] == "conformal_isolated"
    assert graph.provenance["context"]["recent_queries"][-1]["calibration_table"] == "conformal"
    # the isolated tables are the wider ones in this fixture
    assert not np.allclose(bi["nominal"], bg["nominal"])
    # an isolated query equals the network run with zero edges
    w = pf.snapshot_weather(get_conn(), float(snap.T))
    qx = pf.node_features(pf.query_nodes(get_conn(), [tle], pg._detector()), float(snap.T), w, True)
    h = iso.net.forward(np.zeros((0, 29)), np.zeros((2, 0)), np.zeros((0, 17)), qx,
                        np.zeros((2, 0)), np.zeros((0, 17)), np.array([1.0]))["h_q"]
    np.testing.assert_allclose(q.h_q, h, rtol=1e-13, atol=1e-13)


def test_empty_db_is_isolated_with_defaulted_weather(art):
    model = pg.PigatUncertaintyModel(art)
    l1, l2 = _tle_lines(42000, BASE, 550.0, 53.0, 10.0)
    tle = parse_tle(l1, l2)
    band = model.sigma_band_for_tle(tle, tle.epoch + timedelta(days=1))
    _check_band(band, model)
    rec = model.provenance["context"]["recent_queries"][-1]
    assert rec["context_mode"] == "isolated" and rec["weather_defaulted"] is True
    assert "no catalog TLEs" in rec["isolated_reason"]


def test_epoch_outside_the_archive_is_isolated(archive, art):
    """A replay-era TLE (2009) has no catalog or weather in the DB."""
    model = pg.PigatUncertaintyModel(art)
    t = parse_tle(*_tle_lines(24946, datetime(2009, 2, 9, 6, tzinfo=timezone.utc), 780.0, 86.4, 5.0))
    model.sigma_band_for_tle(t, t.epoch + timedelta(days=1))
    rec = model.provenance["context"]["recent_queries"][-1]
    assert rec["context_mode"] == "isolated" and rec["weather_defaulted"] is True


def test_carried_weather_is_flagged(archive, art):
    tle = _queries_on(archive, 10)[0]
    T = pf.snapshot_day(pf.epoch_day(tle.epoch))
    with tx() as c:
        c.execute("DELETE FROM space_weather WHERE day=?", (pf.day_to_date(T - 1).isoformat(),))
    model = pg.PigatUncertaintyModel(art)
    model.sigma_band_for_tle(tle, tle.epoch + timedelta(days=1))
    rec = model.provenance["context"]["recent_queries"][-1]
    assert rec["weather_carried_days"] == 1 and rec["weather_defaulted"] is False
    assert rec["context_mode"] == "catalog_graph"


def test_mlp_arm_needs_no_context(archive):
    model = pg.PigatUncertaintyModel(serving_artifact(seed=4, use_graph=False))
    band = model.sigma_band_for_tle(_queries_on(archive, 10)[0], BASE + timedelta(days=11))
    _check_band(band, model)
    assert band["context_mode"] == "mlp_no_graph"


# ============================================== causality and caching ==

def test_serving_context_is_causal_and_matches_the_training_construction(archive, art):
    model = pg.PigatUncertaintyModel(art)
    conn = get_conn()
    det = pg._detector()
    # whole-archive node table, as the training builder makes it
    recs = []
    types = {r["norad_id"]: r["object_type"] for r in conn.execute("SELECT * FROM objects")}
    by = {}
    for t in archive:
        by.setdefault(t.norad_id, []).append(t)
    for n, ts in by.items():
        ts.sort(key=lambda t: t.epoch)
        for k, t in enumerate(ts):
            recs.append(pf.tle_record(t, ts[k - 1] if k else None, types.get(n), det))
    table = pf.NodeTable.from_records(recs)
    for off in (4, 9, 13):
        tle = _queries_on(archive, off)[0]
        model.sigma_band_for_tle(tle, tle.epoch + timedelta(days=1))
        snap, q = model._query(tle)
        T = snap.T
        assert snap.mode == "catalog_graph"
        assert np.all(snap.context.nodes.epoch_day < T)
        assert snap.weather.day < T and not snap.weather.defaulted
        assert tle.norad_id not in q.neighbours
        ref = pf.build_context(table, float(T), pf.SpaceWeatherHistory.from_db(conn).terms(
            pf.weather_day(T), max_carry_days=pf.WEATHER_MAX_CARRY_DAYS))
        np.testing.assert_array_equal(snap.context.x, ref.x)
        np.testing.assert_array_equal(snap.context.edge_index, ref.edge_index)
        np.testing.assert_array_equal(snap.context.edge_attr, ref.edge_attr)


def test_future_tles_and_replay_rows_do_not_change_the_answer(archive, art):
    """Adding TLEs with epoch >= T (and replay_tles rows before T) must leave
    the context, the query encoding and the band exactly as they were."""
    tle = _queries_on(archive, 7)[0]
    at = tle.epoch + timedelta(days=2)
    T = pf.snapshot_day(pf.epoch_day(tle.epoch))
    before = pg.PigatUncertaintyModel(art).sigma_band_for_tle(tle, at)
    snap0 = list(pg._SNAPSHOTS.values())[0]
    x0, e0 = snap0.context.x.copy(), snap0.context.edge_index.copy()

    rng = np.random.default_rng(11)
    future = []
    for norad in range(93001, 93011):
        ep = datetime.fromtimestamp(T * 86400.0, timezone.utc) + timedelta(hours=float(rng.uniform(0, 40)))
        l1, l2 = _tle_lines(norad, ep, 552.0, 53.2, rng.uniform(0, 360))
        future.append((norad, parse_tle(l1, l2).epoch.isoformat(), l1, l2))
    # also a new TLE of an existing neighbour object, after T
    nb = next(n for n in snap0.context.nodes.norad.tolist() if n != tle.norad_id)
    old = next(t for t in archive if t.norad_id == nb)
    ep = datetime.fromtimestamp(T * 86400.0, timezone.utc) + timedelta(hours=3)
    l1, l2 = _tle_lines(nb, ep, old.perigee_alt_km + 5.0, old.incl_deg, old.raan_deg)
    future.append((nb, parse_tle(l1, l2).epoch.isoformat(), l1, l2))
    _insert(future, [(n, "DEB") for n, *_ in future], weather=False)
    with tx() as c:
        l1, l2 = _tle_lines(93050, datetime.fromtimestamp((T - 1) * 86400.0, timezone.utc),
                            552.0, 53.2, 0.0)
        c.execute("INSERT INTO replay_tles (scenario_id, norad_id, epoch, line1, line2, source,"
                  " fetched_at) VALUES ('test', 93050, ?, ?, ?, 'test', 'now')",
                  (parse_tle(l1, l2).epoch.isoformat(), l1, l2))
    pg.clear_caches()
    after = pg.PigatUncertaintyModel(art).sigma_band_for_tle(tle, at)
    snap1 = list(pg._SNAPSHOTS.values())[0]
    np.testing.assert_array_equal(snap1.context.x, x0)
    np.testing.assert_array_equal(snap1.context.edge_index, e0)
    assert 93050 not in snap1.context.nodes.norad
    for k in ("lo", "nominal", "hi", "cov_lo", "cov_nominal", "cov_hi"):
        np.testing.assert_array_equal(after[k], before[k])


def test_context_is_built_once_per_day_and_queries_are_cached(archive, art, monkeypatch):
    calls = {"catalog": 0, "query": 0, "ctx_fwd": 0}
    real_cat, real_q = pf.catalog_nodes, pf.query_nodes
    real_fwd = pn.PigatNet.encode_context

    def cat(*a, **k):
        calls["catalog"] += 1
        return real_cat(*a, **k)

    def qn(*a, **k):
        calls["query"] += 1
        return real_q(*a, **k)

    def fwd(self, *a, **k):
        calls["ctx_fwd"] += 1
        return real_fwd(self, *a, **k)

    monkeypatch.setattr(pf, "catalog_nodes", cat)
    monkeypatch.setattr(pf, "query_nodes", qn)
    monkeypatch.setattr(pn.PigatNet, "encode_context", fwd)
    day10 = _queries_on(archive, 10)
    m1 = pg.PigatUncertaintyModel(art)
    b1 = m1.sigma_band_for_tle(day10[0], day10[0].epoch + timedelta(days=1))
    m1.sigma_band_for_tle(day10[0], day10[0].epoch + timedelta(days=3))
    m1.sigma_band_for_tle(day10[1], day10[1].epoch + timedelta(days=1))
    assert calls == {"catalog": 1, "query": 2, "ctx_fwd": 1}
    # a new model instance (screening builds one per run) reuses the process cache
    m2 = pg.PigatUncertaintyModel(art)
    b2 = m2.sigma_band_for_tle(day10[0], day10[0].epoch + timedelta(days=1))
    assert calls == {"catalog": 1, "query": 2, "ctx_fwd": 1}
    np.testing.assert_array_equal(b1["cov_nominal"], b2["cov_nominal"])
    # another snapshot day is another context
    m2.sigma_band_for_tle(_queries_on(archive, 11)[0], BASE + timedelta(days=12))
    assert calls["catalog"] == 2 and calls["ctx_fwd"] == 2
    # context on/off are separate cache entries; clear_caches drops everything
    pg.PigatUncertaintyModel(art, context=False).sigma_band_for_tle(day10[0], BASE + timedelta(days=12))
    assert calls["catalog"] == 2
    pg.clear_caches()
    m1.sigma_band_for_tle(day10[0], day10[0].epoch + timedelta(days=1))
    assert calls["catalog"] == 3
    assert len(pg.cache_info()["snapshots"]) == 1


def test_regime_tables_are_validated_not_only_global():
    # audit: a regime entry missing a level passed validation, then raised
    # KeyError inside screening for a TLE in that regime
    bad = serving_artifact()
    tab = bad["conformal"]["uncorrected"]
    regime = next(r for r in tab["joint"] if r != "_global" and r not in tab["fallbacks"])
    del tab["joint"][regime]["0.5"]
    with pytest.raises(ValueError, match=regime):
        pg.validate_artifact(bad)
    bad = serving_artifact()
    bad["conformal_isolated"]["corrected"]["marginal"][regime]["0.997"] = [1.0, float("nan"), 1.0]
    with pytest.raises(ValueError, match="3-vector"):
        pg.validate_artifact(bad)
    bad = serving_artifact()
    bad["conformal"]["corrected"]["marginal"][regime]["0.683"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="3-vector"):
        pg.validate_artifact(bad)
    # a regime listed in `fallbacks` is never read, so its entry may be partial
    ok = serving_artifact()
    tab = ok["conformal"]["uncorrected"]
    tab["fallbacks"] = sorted(set(tab["fallbacks"]) | {regime})
    del tab["joint"][regime]["0.5"]
    pg.validate_artifact(ok)


def test_snapshot_expiry_depends_on_when_it_was_built():
    # audit: expiry tested wall-clock now against T, so a context built while T
    # was recent (an ingest could still add epochs before T) was kept for good
    # once T became old, never rebuilt.
    day = pf.DAY_S
    T = 20_000
    w = pg._reference_weather(T)

    def snap(built_at, failed=False):
        return pg._Snapshot(T, pg.MODE_GRAPH, None, w, None, np.zeros((0, 8)), 0.0, 0.0,
                            built_at, failed=failed)

    early = snap(T * day + 0.1 * day)            # built at T + 0.1 d
    assert not pg.PigatUncertaintyModel._expired(early, now=early.built_at + 3600)
    assert pg.PigatUncertaintyModel._expired(early, now=T * day + 2.5 * day)
    late = snap(T * day + 3.0 * day)             # built when T was settled
    assert not pg.PigatUncertaintyModel._expired(late, now=late.built_at + 365 * day)
    failed = snap(T * day + 30 * day, failed=True)
    assert not pg.PigatUncertaintyModel._expired(failed, now=failed.built_at + 60)
    assert pg.PigatUncertaintyModel._expired(
        failed, now=failed.built_at + pg.FAILED_SNAPSHOT_RETRY_S + 1)


def test_failed_context_build_is_retried(archive, art, monkeypatch):
    real = pf.build_context
    monkeypatch.setattr(pf, "build_context", lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("database is locked")))
    q = _queries_on(archive, 10)[0]
    model = pg.PigatUncertaintyModel(art)
    assert model.sigma_band_for_tle(q, q.epoch)["context_mode"] == pg.MODE_ISOLATED
    monkeypatch.setattr(pf, "build_context", real)
    # still within the retry delay: the failed (isolated) snapshot is reused
    assert model.sigma_band_for_tle(q, q.epoch)["context_mode"] == pg.MODE_ISOLATED
    real_time = pg.time.time
    monkeypatch.setattr(pg.time, "time", lambda: real_time() + pg.FAILED_SNAPSHOT_RETRY_S + 1)
    assert model.sigma_band_for_tle(q, q.epoch)["context_mode"] == pg.MODE_GRAPH


def test_context_cache_holds_a_screening_window_and_a_node_budget(archive, art, monkeypatch):
    # audit: an 8-day LRU thrashed on a real screening run (15 distinct
    # snapshot days, 22 builds). All 14 days of the synthetic archive with a
    # context must now stay cached ...
    builds = {"n": 0}
    real = pg.PigatUncertaintyModel._build_snapshot

    def counted(self, T):
        builds["n"] += 1
        return real(self, T)

    monkeypatch.setattr(pg.PigatUncertaintyModel, "_build_snapshot", counted)
    model = pg.PigatUncertaintyModel(art)
    qs = [_queries_on(archive, d)[0] for d in range(1, 15)]
    for _ in range(2):
        for q in qs[::-1] + qs:
            model.sigma_band_for_tle(q, q.epoch)
    assert builds["n"] == len(qs)
    # ... while the total context size stays under the node budget
    info = pg.cache_info()["snapshots"]
    per_day = max(s["n_context"] for s in info)
    monkeypatch.setattr(pg, "CONTEXT_CACHE_NODES", 2 * per_day)
    pg.clear_caches()
    for q in qs:
        model.sigma_band_for_tle(q, q.epoch)
    info = pg.cache_info()["snapshots"]
    assert sum(s["n_context"] for s in info) <= 2 * per_day
    assert info[-1]["snapshot_day"] == pf.day_to_date(pf.snapshot_day(pf.epoch_day(qs[-1].epoch))).isoformat()


def test_context_build_failure_degrades_to_isolated(archive, art, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(pf, "build_context", boom)
    model = pg.PigatUncertaintyModel(art)
    band = model.sigma_band_for_tle(_queries_on(archive, 10)[0], BASE + timedelta(days=11))
    _check_band(band, model)
    rec = model.provenance["context"]["recent_queries"][-1]
    assert rec["context_mode"] == "isolated" and "disk on fire" in rec["isolated_reason"]


# ===================================================================== pc ==

def _pc_band_v2_reference(r1, v1, r2, v2, band1, band2, hbr_km):
    """pc_band exactly as it was before PI-GAT (diagonal RSW sigmas only)."""
    def cov(s, r, v):
        m = rsw_matrix(r, v)
        return m @ np.diag(np.asarray(s, dtype=float) ** 2) @ m.T

    nominal = pc_2d(r1, v1, r2, v2, cov(band1["nominal"], r1, v1),
                    cov(band2["nominal"], r2, v2), hbr_km)
    if not (band1.get("spread") and band2.get("spread")):
        nominal["pc_lo"] = nominal["pc_hi"] = nominal["pc"]
        nominal["pc_band"] = False
        return nominal
    values = [nominal["pc"]]
    for end in ("lo", "hi"):
        got = pc_2d(r1, v1, r2, v2, cov(band1[end], r1, v1), cov(band2[end], r2, v2), hbr_km)
        values.append(got["pc"])
        nominal[f"plane_cov_{end}_km2"] = got["plane_cov_km2"]
    nominal["pc_lo"] = float(min(values))
    nominal["pc_hi"] = float(max(values))
    nominal["pc_band"] = True
    return nominal


def _random_geometry(rng):
    r1 = rng.normal(size=3)
    r1 = r1 / np.linalg.norm(r1) * rng.uniform(6700, 7500)
    v1 = np.cross(r1, rng.normal(size=3))
    v1 = v1 / np.linalg.norm(v1) * 7.5
    r2 = r1 + rng.normal(size=3) * rng.choice([0.05, 0.5, 3.0, 20.0])
    v2 = np.cross(r2, rng.normal(size=3))
    v2 = v2 / np.linalg.norm(v2) * 7.5
    return r1, v1, r2, v2


def _v2_band(rng, spread=True):
    nom = np.exp(rng.normal(size=3)) * np.array([0.3, 3.0, 0.3])
    return {"lo": nom * rng.uniform(0.3, 1.0, 3), "nominal": nom,
            "hi": nom * rng.uniform(1.0, 4.0, 3), "spread": spread}


def test_v2_bands_are_bit_identical_through_the_new_pc_band():
    rng = np.random.default_rng(2026)
    for k in range(400):
        r1, v1, r2, v2 = _random_geometry(rng)
        b1, b2 = _v2_band(rng, spread=k % 7 != 0), _v2_band(rng)
        hbr = float(rng.choice([0.002, 0.01, 0.02, 0.1]))
        got = pc_band(r1, v1, r2, v2, b1, b2, hbr)
        ref = _pc_band_v2_reference(r1, v1, r2, v2, b1, b2, hbr)
        assert got == ref, k
        s = b1["nominal"]
        np.testing.assert_array_equal(covariance_teme(s, r1, v1),
                                      rsw_matrix(r1, v1) @ np.diag(s ** 2) @ rsw_matrix(r1, v1).T)


def test_full_covariance_with_identity_correlation_equals_the_diagonal_path():
    rng = np.random.default_rng(7)
    for _ in range(100):
        r1, v1, r2, v2 = _random_geometry(rng)
        b1, b2 = _v2_band(rng), _v2_band(rng)
        full1 = {**b1, **{f"cov_{e}": np.diag(np.asarray(b1[e]) ** 2) for e in ("lo", "nominal", "hi")}}
        full2 = {**b2, **{f"cov_{e}": np.diag(np.asarray(b2[e]) ** 2) for e in ("lo", "nominal", "hi")}}
        a = pc_band(r1, v1, r2, v2, full1, full2, 0.02)
        b = pc_band(r1, v1, r2, v2, b1, b2, 0.02)
        # abs 1e-15: below ~1e-15 Chan's series in pc_2d (frozen) is at its
        # own rounding floor -- a 1-ulp change of the plane covariance moves a
        # 1e-21 result by percent (measured), so only larger Pc are compared
        # relatively.
        for key in ("pc", "pc_lo", "pc_hi"):
            assert a[key] == pytest.approx(b[key], rel=1e-9, abs=1e-15)
        np.testing.assert_allclose(a["plane_cov_km2"], b["plane_cov_km2"], rtol=1e-12)
        # per object independently: only object 1 carries cov_*
        c = pc_band(r1, v1, r2, v2, full1, b2, 0.02)
        assert c["pc"] == pytest.approx(b["pc"], rel=1e-9, abs=1e-15)


def test_full_covariance_is_rotated_into_teme():
    rng = np.random.default_rng(1)
    r, v = _random_geometry(rng)[:2]
    a = rng.normal(size=(3, 3))
    cov = a @ a.T + np.eye(3)
    m = rsw_matrix(r, v)
    got = covariance_teme(cov, r, v)
    np.testing.assert_allclose(got, m @ cov @ m.T, rtol=1e-12)
    np.testing.assert_array_equal(got, got.T)
    # and the correlated covariance actually reaches the Pc (differs from diag)
    r1, v1, r2, v2 = _random_geometry(np.random.default_rng(3))
    corr = {"lo": np.sqrt(np.diag(cov)), "nominal": np.sqrt(np.diag(cov)),
            "hi": np.sqrt(np.diag(cov)), "spread": True,
            "cov_lo": cov, "cov_nominal": cov, "cov_hi": cov}
    diag = {k: corr[k] for k in ("lo", "nominal", "hi", "spread")}
    assert pc_band(r1, v1, r2, v2, corr, diag, 0.5)["pc"] != pc_band(r1, v1, r2, v2, diag, diag, 0.5)["pc"]


def test_mean_shift_sign_moves_the_object_to_pred_minus_mu():
    """Labels are y = pred - ref, so truth ~ pred - mu: an object predicted
    3 km ahead along-track with mu = +3 km S is really at the asset."""
    r1 = np.array([6878.0, 0.0, 0.0])
    v1 = np.array([0.0, 7.6, 0.0])
    v2 = np.array([0.0, 0.0, 7.6])                 # crossing at 90 deg
    truth2 = r1 + np.array([0.0, 0.0, 0.0])
    mu = np.array([0.2, 3.0, -0.1])                 # RSW km, pred - truth
    r2_pred = truth2 + rsw_matrix(truth2, v2) @ mu
    sig = np.full(3, 0.2)
    iso = {"lo": sig, "nominal": sig, "hi": sig, "spread": True}
    with_mean = {**iso, "mean_rsw_km": mu}
    corrected = pc_band(r1, v1, r2_pred, v2, iso, with_mean, 0.02)
    raw = pc_band(r1, v1, r2_pred, v2, iso, iso, 0.02)
    exact = pc_band(r1, v1, truth2, v2, iso, iso, 0.02)
    assert corrected["pc"] == pytest.approx(exact["pc"], rel=1e-6)
    # the corrected miss recovers truth (frame taken at the truth state) ...
    assert corrected["miss_corrected_km"] < 1e-6 < 2.9 < raw["miss_km"]
    # ... while miss_km stays the SGP4 miss screening stores with its geometry
    assert corrected["miss_km"] == pytest.approx(raw["miss_km"], rel=1e-12)
    assert "miss_corrected_km" not in raw
    assert corrected["pc"] > 100 * raw["pc"]
    # the wrong sign would push it 6 km away instead
    wrong = pc_band(r1, v1, r2_pred, v2, iso, {**iso, "mean_rsw_km": -mu}, 0.02)
    assert wrong["miss_corrected_km"] > raw["miss_km"]


def test_mean_shift_frame_is_the_truth_state_for_large_along_track_bias():
    """Review BE-4: with mu_S ~ 100 km, taking the RSW frame at the predicted
    state instead of the truth state leaves a ~mu_S^2/|r| ~ 1.5 km radial
    error. The fixed-point frame removes it."""
    truth = np.array([6878.0, 0.0, 0.0])
    v = np.array([0.0, 7.6, 0.0])
    mu = np.array([0.5, 100.0, -0.3])
    pred = truth + rsw_matrix(truth, v) @ mu
    from app.astro.pc import _band_position
    got = _band_position({"mean_rsw_km": mu}, pred, v)
    one_frame = pred - rsw_matrix(pred, v) @ mu
    assert np.linalg.norm(one_frame - truth) > 1.0        # the old approximation
    assert np.linalg.norm(got - truth) < 1e-3              # metres -> sub-metre


# ============================================ screening / campaign / routes ==

def test_screening_build_event_picks_up_pigat_without_changes(archive, art, monkeypatch):
    from app.services import screening

    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    model = UncertaintyModel()
    assert isinstance(model, pg.PigatUncertaintyModel)
    day = _queries_on(archive, 10)
    asset = day[0]
    cand = next(t for t in day if abs(t.incl_deg - asset.incl_deg) > 20)
    tca = asset.epoch + timedelta(days=1.2)
    ev = screening._build_event(get_conn(), model, {"norad_id": asset.norad_id, "hbr_m": None},
                                asset, cand, tca)
    assert ev is not None
    geo = json.loads(ev["geometry"])
    prov = geo["uncertainty_provenance"]
    assert prov["calibration"] == "pigat_conformal"
    rq = prov["context"]["recent_queries"]
    assert [q["norad_id"] for q in rq] == [asset.norad_id, cand.norad_id]
    assert geo["pc_band"] is True
    # Pc is the full-covariance one
    ba, bc = model.sigma_band_for_tle(asset, tca), model.sigma_band_for_tle(cand, tca)
    jd, fr = datetime_to_jd(tca)
    _, r1, v1 = asset.satrec.sgp4(jd, fr)
    _, r2, v2 = cand.satrec.sgp4(jd, fr)
    want = pc_band(*map(np.asarray, (r1, v1, r2, v2)), ba, bc, ev["hbr_m"] / 1000.0)
    assert ev["pc"] == pytest.approx(want["pc"], rel=1e-12)


ASSET_NORAD, SECONDARY_NORAD = 62678, 57077
ASSET_TLE = (
    "1 62678U 25009BX  26207.48166227  .00011780  00000+0  40613-3 0  9991",
    "2 62678  97.4010 289.1928 0005630 160.4847 199.6610 15.30140473142552",
)
SECONDARY_TLE = (
    "1 57077U 23088AF  26207.55410424 -.00000852  00000+0 -21433-4 0  9992",
    "2 57077  43.0044  32.2569 0001172 256.8794 103.1927 15.27577643171898",
)
EVENT_TCA = datetime(2026, 7, 29, 16, 16, 39, tzinfo=timezone.utc)
PLAN_NOW = datetime(2026, 7, 27, 12, 0, 0, tzinfo=timezone.utc)


def test_campaign_planner_runs_on_pigat_with_full_covariance(art, monkeypatch):
    """The campaign gets PI-GAT through UncertaintyModel(), and its decorator
    passes the full band through: cov_* (asset S-S inflated by the campaign
    sigma, exactly as the marginal sigma is) and the mean, so the planner's
    Pc is the screening chain's Pc for the same uncertainty."""
    from app.campaign import planner

    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    with tx() as conn:
        conn.execute("INSERT OR REPLACE INTO watchlist (norad_id, label, added_at) VALUES (?,?,?)",
                     (ASSET_NORAD, "TEST ASSET", PLAN_NOW.isoformat()))
        for norad, (l1, l2) in ((ASSET_NORAD, ASSET_TLE), (SECONDARY_NORAD, SECONDARY_TLE)):
            t = parse_tle(l1, l2)
            conn.execute("INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2)"
                         " VALUES (?,?,?,?,?)", (norad, f"OBJ {norad}", t.epoch.isoformat(), l1, l2))
            conn.execute("INSERT OR REPLACE INTO objects (norad_id, name, object_type) VALUES (?,?,?)",
                         (norad, f"OBJ {norad}", "PAYLOAD"))
        cid = conn.execute(
            """INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km, rel_speed_kms, pc,
                   sigma_asset, sigma_object, geometry, hbr_m, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (ASSET_NORAD, SECONDARY_NORAD, EVENT_TCA.isoformat(), 1.4187, 10.78, 4.0615e-06,
             "[0.4,16.5,0.3]", "[0.4,14.8,0.3]", "{}", 10.0, PLAN_NOW.isoformat())).lastrowid
    plan = planner.plan_campaign(cid, now=PLAN_NOW)
    assert plan["status"] in ("certified", "infeasible")
    assert plan["baseline"]["source"] == "recomputed_from_current_tles"
    base = UncertaintyModel()
    asset_tle, sec_tle = parse_tle(*ASSET_TLE), parse_tle(*SECONDARY_TLE)
    raw = base.sigma_band_for_tle(asset_tle, EVENT_TCA)
    deco = planner._CampaignUncertainty(base, ASSET_NORAD, 5.0)
    band = deco.sigma_band_for_tle(asset_tle, EVENT_TCA)
    for end in ("lo", "nominal", "hi"):
        cov, cov0 = np.asarray(band[f"cov_{end}"]), np.asarray(raw[f"cov_{end}"])
        np.testing.assert_allclose(cov[1, 1], cov0[1, 1] + 25.0, rtol=1e-12)
        mask = np.ones((3, 3), bool)
        mask[1, 1] = False
        np.testing.assert_array_equal(cov[mask], cov0[mask])       # correlations untouched
        np.testing.assert_allclose(band[end][1], math.hypot(raw[end][1], 5.0), rtol=1e-12)
    # the secondary is not inflated at all
    sec = deco.sigma_band_for_tle(sec_tle, EVENT_TCA)
    sec0 = base.sigma_band_for_tle(sec_tle, EVENT_TCA)
    np.testing.assert_array_equal(np.asarray(sec["cov_nominal"]), np.asarray(sec0["cov_nominal"]))
    assert deco.provenance["calibration"] == "pigat_conformal"
    # with zero campaign sigma the planner's event is the screening event
    from app.services import screening
    asset_row = {"norad_id": ASSET_NORAD, "label": "TEST ASSET", "hbr_m": None}
    tca = planner._locate_tca(asset_tle, sec_tle, EVENT_TCA)
    with tx() as conn:
        ev_s = screening._build_event(conn, base, asset_row, asset_tle, sec_tle, tca)
        ev_p = screening._build_event(conn, planner._CampaignUncertainty(base, ASSET_NORAD, 0.0),
                                      asset_row, asset_tle, sec_tle, tca)
    for k in ("pc", "pc_lo", "pc_hi", "miss_km"):
        assert ev_p[k] == ev_s[k], k


def test_campaign_planner_passes_the_mean_through(art, monkeypatch):
    """With the mean correction on, the planner must apply the shift the
    'corrected' conformal set assumes (it used to drop it)."""
    from app.campaign import planner
    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(settings, "pigat_mean_correction", True)
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    base = UncertaintyModel()
    band = planner._CampaignUncertainty(base, ASSET_NORAD, 5.0).sigma_band_for_tle(
        parse_tle(*ASSET_TLE), EVENT_TCA)
    raw = base.sigma_band_for_tle(parse_tle(*ASSET_TLE), EVENT_TCA)
    np.testing.assert_array_equal(np.asarray(band["mean_rsw_km"]), np.asarray(raw["mean_rsw_km"]))


def test_campaign_decorator_is_unchanged_for_v2():
    """A v2 band has no cov_* or mean: the decorator output is exactly the old
    sigma-only band (plus the model's own keys passed through)."""
    from app.campaign import planner
    base = quantile_model()
    tle = parse_tle(*ASSET_TLE)
    raw = base.sigma_band_for_tle(tle, EVENT_TCA)
    band = planner._CampaignUncertainty(base, ASSET_NORAD, 5.0).sigma_band_for_tle(tle, EVENT_TCA)
    assert not any(k.startswith("cov_") for k in band) and "mean_rsw_km" not in band
    for end in ("lo", "nominal", "hi"):
        want = np.array(raw[end], float)
        want[1] = math.hypot(want[1], 5.0)
        np.testing.assert_array_equal(band[end], want)


def test_explorer_route_curves_stay_v2_when_pigat_is_active(art, monkeypatch):
    from app.api import routes

    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    out = routes.uncertainty_model()
    assert out["provenance"]["calibration"] == "conformal"
    assert out["active_model"]["calibration"] == "pigat_conformal"
    assert out["curves_model"] == "quantile"
    assert out["curves"] and out["curves"][0]["points"]


def test_replay_runs_on_pigat_in_isolated_mode(art, monkeypatch):
    """Replay picks PI-GAT up through UncertaintyModel() with no source change;
    2009 has no catalog or weather in the DB, so every point is isolated, and
    replay_tles is never read as context."""
    from app.services import replay

    scen = replay.SCENARIOS["iridium33-cosmos2251"]
    if not all(replay._flat_file(scen, n).exists()
               for n in (scen.primary_norad, scen.secondary_norad)):
        pytest.skip("archival TLE snapshots not present in data/replay/")
    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    result = replay.run_replay(scen.id)
    assert result["points"] > 50
    rows = get_conn().execute("SELECT geometry FROM replay_points WHERE scenario_id=?",
                              (scen.id,)).fetchall()
    provs = [json.loads(r["geometry"])["uncertainty_provenance"] for r in rows]
    assert all(p["calibration"] == "pigat_conformal" for p in provs)
    assert all(p["context_mode"] == "isolated" for p in provs)
    assert all(q["weather_defaulted"] for p in provs for q in p["context"]["recent_queries"])
