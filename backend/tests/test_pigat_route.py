"""GET /api/uncertainty/pigat -- the PI-GAT explorer route (numpy only).

Runs the real router through FastAPI's TestClient (a bare app with just the
router, so no lifespan / scheduler). The serving model is the synthetic
5.1-shaped artifact from `test_pigat.py`; the frozen report is either the
real `pigat_report.json` (schema checks, skipped if absent) or a stub.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import timedelta

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import routes
from app.core.config import settings
from app.core.db import tx
from app.ml import artifacts
from app.ml import pigat as pg

from test_pigat import _archive_rows, _insert, serving_artifact  # noqa: E402

URL = "/api/uncertainty/pigat"


def _strict(text: str):
    """json.loads that refuses NaN / Infinity (what a browser's JSON.parse does)."""
    def bad(tok):
        raise ValueError(f"non-strict JSON constant {tok}")
    return json.loads(text, parse_constant=bad)


@pytest.fixture(autouse=True)
def _fresh_caches():
    pg.clear_caches()
    yield
    pg.clear_caches()


@pytest.fixture(scope="module")
def art() -> dict:
    return serving_artifact()


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    return TestClient(app)


STUB_REPORT = {"kind": "pigat_eval_report", "version": 1,
               "provenance": {"arm": "A4", "seed": 1, "production_sha256": "abc"},
               "arms": []}


def test_backend_never_imports_torch():
    assert "torch" not in sys.modules


def test_absent_artifact_is_an_answer_not_an_error(client, monkeypatch):
    monkeypatch.setattr(settings, "uncertainty_model", "quantile")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: None)
    monkeypatch.setattr(artifacts, "load_pigat_report", lambda: None)
    r = client.get(URL)
    assert r.status_code == 200
    d = _strict(r.text)
    assert d["available"] is False and "not found" in d["reason"]
    assert d["default_model"] == "quantile" and d["served_model"] == "quantile"
    assert d["enable"] == "OCW_UNCERTAINTY_MODEL=pigat"
    assert d["provenance"] is None and d["report"] is None and "not found" in d["report_reason"]
    # live diagnostics need the artifact: 503 with a JSON body saying why
    r = client.get(URL, params={"norad": 25544})
    assert r.status_code == 503
    body = _strict(r.text)
    assert body["available"] is False and "not found" in body["reason"]


def test_unusable_artifact_is_503_for_diagnostics(client, monkeypatch, art):
    bad = json.loads(json.dumps(art))
    del bad["conformal"]
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: bad)
    monkeypatch.setattr(artifacts, "load_pigat_report", lambda: STUB_REPORT)
    d = _strict(client.get(URL).text)
    assert d["available"] is False and "unusable" in d["reason"]
    assert d["report"]["kind"] == "pigat_eval_report"     # the report is still served
    assert client.get(URL, params={"norad": 1}).status_code == 503


def test_payload_when_quantile_is_active(client, monkeypatch, art):
    """Default setting: PI-GAT is described (provenance, report) but v2 is
    what screening serves, and the payload says so."""
    monkeypatch.setattr(settings, "uncertainty_model", "quantile")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    monkeypatch.setattr(artifacts, "load_pigat_report", lambda: STUB_REPORT)
    monkeypatch.setattr(routes, "_pigat_artifact_sha256", lambda: "abc")
    d = _strict(client.get(URL).text)
    assert d["available"] is True and d["reason"] is None
    assert d["active_model"] == "quantile" and d["served_model"] == "quantile"
    assert d["fallback_reason"] is None
    assert d["provenance"]["calibration"] == "pigat_conformal"
    assert d["provenance"]["arm"] == "TEST"
    assert d["report"] == STUB_REPORT
    assert d["report_matches_artifact"] is True
    monkeypatch.setattr(routes, "_pigat_artifact_sha256", lambda: "def")
    assert _strict(client.get(URL).text)["report_matches_artifact"] is False


def test_payload_when_pigat_is_active(client, monkeypatch, art):
    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    monkeypatch.setattr(artifacts, "load_pigat_report", lambda: None)
    d = _strict(client.get(URL).text)
    assert d["active_model"] == "pigat" and d["served_model"] == "pigat"
    assert d["report"] is None


def test_pigat_requested_but_absent_reports_the_fallback(client, monkeypatch):
    monkeypatch.setattr(settings, "uncertainty_model", "pigat")
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: None)
    monkeypatch.setattr(artifacts, "load_pigat_report", lambda: None)
    d = _strict(client.get(URL).text)
    assert d["active_model"] == "pigat" and d["served_model"] == "quantile"
    assert "not found" in d["fallback_reason"]


def _seed_current(tle_rows, norad):
    """Put the latest archived TLE of `norad` into tle_current."""
    rows = sorted((r for r in tle_rows if r[0] == norad), key=lambda r: r[1])
    l1, l2 = rows[-1][2], rows[-1][3]
    with tx() as c:
        c.execute("INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2)"
                  " VALUES (?,?,?,?,?)", (norad, f"TEST {norad}", rows[-1][1], l1, l2))
    return rows[-1]


@pytest.mark.parametrize("active", ["quantile", "pigat"])
def test_live_diagnostics_for_a_norad(client, monkeypatch, art, active):
    """Works whatever the active model is; the graph context is built from
    the DB (synthetic archive), and the payload is strict JSON."""
    from app.astro.tle import parse_tle

    monkeypatch.setattr(settings, "uncertainty_model", active)
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    tle_rows, obj_rows = _archive_rows(np.random.default_rng(5))
    _insert(tle_rows, obj_rows)
    norad = tle_rows[0][0]
    row = _seed_current(tle_rows, norad)
    epoch = parse_tle(row[2], row[3]).epoch
    monkeypatch.setattr(routes, "_now", lambda: epoch + timedelta(days=1.5))

    r = client.get(URL, params={"norad": norad})
    assert r.status_code == 200, r.text
    d = _strict(r.text)
    assert d["available"] is True and d["norad_id"] == norad and d["name"] == f"TEST {norad}"
    assert d["active_model"] == active
    assert d["evaluated_at"] == "now" and d["out_of_trained_range"] is False
    g = d["diagnostics"]
    assert g["norad_id"] == norad
    assert g["mode"] == "catalog_graph" and g["calibration_table"] == "conformal"
    assert g["n_context"] > 0 and g["n_neighbours"] == len(g["neighbours"])
    assert math.isclose(g["tau_days"], 1.5, rel_tol=1e-9)
    S = np.asarray(g["Sigma_km2"])
    C = np.asarray(g["corr"])
    assert S.shape == (3, 3) and np.allclose(S, S.T) and np.all(np.linalg.eigvalsh(S) > 0)
    assert np.allclose(np.diag(C), 1.0) and np.all(np.abs(C) <= 1.0 + 1e-12)
    assert len(g["mu_km"]) == 3 and len(g["sigma_km"]) == 3
    band = g["band"]
    for end in ("lo", "nominal", "hi"):
        assert len(band[end]) == 3
        cov = np.asarray(band[f"cov_{end}"])
        assert cov.shape == (3, 3) and np.all(np.linalg.eigvalsh(cov) > 0)
    assert band["model"] == "pigat"
    v2 = d["v2"]
    assert v2["calibration"] == "conformal"
    assert all(len(v2[k]) == 3 and min(v2[k]) > 0 for k in ("lo", "nominal", "hi"))


def test_age_days_evaluates_at_epoch_plus_age_and_flags_extrapolation(client, monkeypatch, art):
    """A stale archive makes "now" an age the model never saw: `age_days`
    pins the evaluation time, and `out_of_trained_range` says when tau is
    outside the training pairs' ages."""
    from app.astro.tle import parse_tle

    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    tle_rows, obj_rows = _archive_rows(np.random.default_rng(5))
    _insert(tle_rows, obj_rows)
    norad = tle_rows[0][0]
    row = _seed_current(tle_rows, norad)
    epoch = parse_tle(row[2], row[3]).epoch
    monkeypatch.setattr(routes, "_now", lambda: epoch + timedelta(days=120))

    now = _strict(client.get(URL, params={"norad": norad}).text)
    assert math.isclose(now["diagnostics"]["tau_days"], 120.0, rel_tol=1e-9)
    assert now["out_of_trained_range"] is True
    assert now["trained_age_days"] == [0.05, 12.0]

    pinned = _strict(client.get(URL, params={"norad": norad, "age_days": 2.0}).text)
    assert pinned["evaluated_at"] == "tle_epoch_plus_age_days"
    assert math.isclose(pinned["diagnostics"]["tau_days"], 2.0, rel_tol=1e-9)
    assert pinned["out_of_trained_range"] is False
    # same TLE, same snapshot: only the age changed
    assert pinned["diagnostics"]["snapshot_day"] == now["diagnostics"]["snapshot_day"]
    assert client.get(URL, params={"norad": norad, "age_days": 31}).status_code == 422
    assert client.get(URL, params={"norad": norad, "age_days": -1}).status_code == 422


def test_diagnostics_isolated_when_context_is_off(client, monkeypatch, art):
    monkeypatch.setattr(settings, "pigat_context", False)
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    tle_rows, obj_rows = _archive_rows(np.random.default_rng(5))
    _insert(tle_rows, obj_rows)
    norad = tle_rows[0][0]
    _seed_current(tle_rows, norad)
    d = _strict(client.get(URL, params={"norad": norad}).text)
    g = d["diagnostics"]
    assert g["mode"] == "isolated" and g["calibration_table"] == "conformal_isolated"
    assert g["n_neighbours"] == 0 and "disabled" in g["isolated_reason"]


def test_unknown_norad_is_404(client, monkeypatch, art):
    monkeypatch.setattr(artifacts, "load_pigat_artifact", lambda: art)
    r = client.get(URL, params={"norad": 99999})
    assert r.status_code == 404 and "no current TLE" in r.json()["detail"]


def test_non_integer_norad_is_422(client):
    assert client.get(URL, params={"norad": "iss"}).status_code == 422


def test_json_clean_maps_non_finite_to_null():
    out = routes._json_clean({"a": np.array([1.0, np.nan]), "b": np.float32(np.inf),
                              "c": np.int64(3), "d": np.bool_(True), "e": (1, 2)})
    assert out == {"a": [1.0, None], "b": None, "c": 3, "d": True, "e": [1, 2]}


# ----------------------------------------------- the real frozen report --
# What the frontend's PI-GAT section reads (docs/pigat-design.md 6.2).

@pytest.fixture(scope="module")
def real_report():
    artifacts.load_pigat_report.cache_clear()
    rep = artifacts.load_pigat_report()
    if rep is None:
        pytest.skip("pigat_report.json not present (benchmark not run)")
    return rep


def test_real_report_has_the_fields_the_explorer_reads(real_report):
    r = real_report
    assert r["kind"] == "pigat_eval_report" and r["version"] == 1
    assert [a["arm"] for a in r["arms"]] == ["A0", "A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    assert len(r["arms"][0]["rmse_km"]) == 3
    for a in r["arms"][1:]:
        m = a["metrics"]
        assert {"mean", "std"} <= set(m["uncorrected.joint_coverage.0.954"])
        for k in ("R", "S", "W"):
            assert f"uncorrected.marginal_coverage.0.954.{k}" in m
            assert f"uncorrected.median_halfwidth_km.0.954.{k}" in m
        assert "uncorrected.median_logdet.0.954" in m
        assert "uncorrected.nll_anchor.median" in m
        assert {"mean", "std"} <= set(a["volume_ratio_vs_A1"])
    rel = r["reliability"]
    n = len(rel["grid"])
    assert n == 24
    for series in (rel["v2"]["joint_diag"], rel["pigat"]["joint"], rel["pigat"]["joint_raw"],
                   rel["pigat"]["joint_isolated"], *rel["v2"]["marginal"].values(),
                   *rel["pigat"]["marginal"].values()):
        assert len(series) == n
    for key in ("A4-A1", "A4-A3", "A4-A2", "A4-A5", "A4-A6", "A4-A7", "A4_s1-A1"):
        for stat in ("joint_coverage_0954", "median_logdet_0954"):
            ci = r["bootstrap"]["differences"][key][stat]
            # percentile CI of a bootstrap: ordered, point not guaranteed inside
            assert ci["lo"] <= ci["hi"] and math.isfinite(ci["point"])
    for grp in r["coverage_by_group"].values():
        for g in grp.values():
            assert {"point", "lo", "hi"} <= set(g["pigat_joint_0954"])
            assert {"point", "lo", "hi"} <= set(g["v2_diag_joint_0954"])
    for reg, c in r["correlation_by_regime"].items():
        assert {"RS", "RW", "SW", "n"} <= set(c)
    for ex in r["examples"]:
        P, V = np.asarray(ex["pigat_cov"]), np.asarray(ex["v2_cov_diag"])
        assert P.shape == V.shape == (3, 3)
        assert np.all(np.linalg.eigvalsh(P) > 0) and np.allclose(V, np.diag(np.diag(V)))
    for comp in ("R", "S", "W"):
        cc = r["cross_correlation"]["components"][comp]
        assert {"co_shell", "conjunction", "random_same_snapshot_regime"} <= set(cc)
    assert r["provenance"]["limitations"]


def test_real_route_payload_matches_the_shipped_artifact(client, real_report, monkeypatch):
    """With the shipped artifact and report, the route says the report
    describes exactly this artifact (sha256 recorded by the benchmark)."""
    artifacts.load_pigat_artifact.cache_clear()
    if artifacts.load_pigat_artifact() is None:
        pytest.skip("pigat_model.json not present")
    monkeypatch.setattr(settings, "uncertainty_model", "quantile")
    d = _strict(client.get(URL).text)
    assert d["available"] is True
    assert d["served_model"] == "quantile" and d["default_model"] == "quantile"
    assert d["report_matches_artifact"] is True
    assert d["provenance"]["arm"] == real_report["provenance"]["arm"]
    assert d["provenance"]["seed"] == real_report["provenance"]["seed"]
