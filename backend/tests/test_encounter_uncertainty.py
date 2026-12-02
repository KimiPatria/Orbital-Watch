"""The 3D uncertainty view's backend: the synthetic encounter generator, the
uncertainty-at-TCA payload, and their routes.

PI-GAT is not loaded here (the per-test DB has no catalogue, and the model
has its own suite); these tests pin the geometry and v2's side, and that a
missing model is reported rather than failing the payload.
"""
import math
from datetime import timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.astro.pc import covariance_teme, pc_2d
from app.astro.tle import parse_tle
from app.core.db import tx
from app.main import app
from app.ml.uncertainty import quantile_model
from app.services import encounter_view, synthetic_encounter as se

ASSET_NORAD = 62678
ASSET_TLE = (
    "1 62678U 25009BX  26207.48166227  .00011780  00000+0  40613-3 0  9991",
    "2 62678  97.4010 289.1928 0005630 160.4847 199.6610 15.30140473142552",
)


@pytest.fixture
def asset_in_db():
    t = parse_tle(*ASSET_TLE)
    with tx() as conn:
        conn.execute("INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2)"
                     " VALUES (?,?,?,?,?)", (ASSET_NORAD, "FLOCK 4G-15", t.epoch.isoformat(), *ASSET_TLE))
    return t



def _v2_only():
    return [("v2", quantile_model(), None), ("pigat", None, "not loaded in this test")]


@pytest.fixture(autouse=True)
def _no_pigat(monkeypatch):
    monkeypatch.setattr(encounter_view, "default_models", _v2_only)
    se.cached_scenario.cache_clear()
    yield
    se.cached_scenario.cache_clear()


# --------------------------------------------------------------- synthetic --

@pytest.mark.parametrize("crossing,age,axis,miss", [
    (60.0, 1.5, "radial", 400.0),
    (150.0, 3.0, "lateral", 50.0),
    (175.0, 10.0, "radial", 300.0),     # near head-on, long age: needs the continuation
    (10.0, 0.1, "lateral", 2000.0),
])
def test_synthetic_scenario_hits_the_requested_geometry(asset_in_db, crossing, age, axis, miss):
    spec = se.SyntheticSpec(crossing_deg=crossing, object_age_days=age, miss_axis=axis, miss_m=miss)
    p = se.build_scenario(spec)
    a = p["synthetic"]["achieved"]
    assert a["miss_plane_m"] == pytest.approx(miss, abs=25.0)     # TLE field rounding only
    assert a["crossing_deg"] == pytest.approx(crossing, abs=0.05)
    # TCA lands where it was placed: asset_age after the asset's real epoch
    want_tca = asset_in_db.epoch + timedelta(days=spec.asset_age_days)
    assert abs((np.datetime64(p["tca"][:26]) - np.datetime64(want_tca.isoformat()[:26]))
               / np.timedelta64(1, "s")) < 5
    # the secondary is a real, parseable TLE with the requested age at TCA
    obj = parse_tle(*p["synthetic"]["object"]["tle"])
    assert obj.norad_id == se.SYNTHETIC_NORAD
    assert p["uncertainty"]["models"]["v2"]["object"]["tle_age_days"] == pytest.approx(age, abs=1e-3)
    # clearly marked, never mistaken for a stored event
    assert p["id"] == -1 and "Synthetic" in p["synthetic"]["note"]


def test_synthetic_scenario_refuses_what_it_cannot_build(asset_in_db):
    with pytest.raises(ValueError):
        se.build_scenario(se.SyntheticSpec(crossing_deg=1.0))
    with pytest.raises(LookupError):
        se.build_scenario(se.SyntheticSpec(asset_norad=1))


def test_tle_writer_round_trips(asset_in_db):
    p = se.build_scenario(se.SyntheticSpec())
    l1, l2 = p["synthetic"]["object"]["tle"]
    assert len(l1) == len(l2) == 69
    assert int(l1[68]) == se._checksum(l1) and int(l2[68]) == se._checksum(l2)
    assert se._exp_field(1.0e-4) == " 10000-3"
    assert se._exp_field(-4.0613e-4) == "-40613-3"


# ------------------------------------------------------------- uncertainty --

def test_uncertainty_payload_geometry(asset_in_db):
    p = se.build_scenario(se.SyntheticSpec(miss_m=800.0))
    uq = p["uncertainty"]
    plane = uq["plane"]
    x, z, n = (np.asarray(plane[k]) for k in ("x_hat", "z_hat", "normal"))
    # an orthonormal frame, normal along the relative velocity
    np.testing.assert_allclose([x @ x, z @ z, n @ n, x @ z, x @ n, z @ n], [1, 1, 1, 0, 0, 0], atol=1e-12)
    m = uq["models"]["v2"]
    assert m["available"] and not uq["models"]["pigat"]["available"]
    a, o = m["asset"], m["object"]
    rel_v = np.asarray(o["v_teme_kms"]) - np.asarray(a["v_teme_kms"])
    np.testing.assert_allclose(n, rel_v / np.linalg.norm(rel_v), atol=1e-12)
    # the plane covariance and Pc are pc_2d's for the TEME covariances given
    c1, c2 = np.asarray(a["bands"]["nominal"]["cov_teme_km2"]), np.asarray(o["bands"]["nominal"]["cov_teme_km2"])
    ref = pc_2d(np.asarray(a["r_teme_km"]), np.asarray(a["v_teme_kms"]),
                np.asarray(o["r_teme_km"]), np.asarray(o["v_teme_kms"]), c1, c2, uq["hbr_km"])
    assert m["pc"] == pytest.approx(ref["pc"], rel=1e-12)
    np.testing.assert_allclose(m["plane"]["cov_km2"], ref["plane_cov_km2"], rtol=1e-12)
    assert plane["miss_plane_km"] == pytest.approx(0.8, abs=0.025)
    for blk in (a, o):
        b = blk["bands"]["nominal"]
        cov = np.asarray(b["cov_rsw_km2"])
        # v2 is diagonal in RSW, and its axes are the RSW axes, largest first
        assert np.count_nonzero(cov - np.diag(np.diag(cov))) == 0
        s = [ax["sigma_km"] for ax in b["axes_rsw"]]
        assert s == sorted(s, reverse=True)
        # axes reconstruct the covariance, and RSW -> TEME is the frame given
        recon = sum(ax["sigma_km"] ** 2 * np.outer(ax["dir"], ax["dir"]) for ax in b["axes_rsw"])
        np.testing.assert_allclose(recon, cov, rtol=1e-9, atol=1e-12)
        M = np.asarray(blk["rsw_to_teme"])
        np.testing.assert_allclose(M @ cov @ M.T, b["cov_teme_km2"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            covariance_teme(np.asarray(b["sigma_rsw_km"]), np.asarray(blk["r_teme_km"]),
                            np.asarray(blk["v_teme_kms"])), b["cov_teme_km2"], rtol=1e-9, atol=1e-12)


def test_principal_axes_of_a_correlated_covariance():
    c = np.array([[0.04, -0.3, 0.001], [-0.3, 9.0, 0.02], [0.001, 0.02, 0.01]])
    ax = encounter_view._principal_axes(c)
    recon = sum(a["sigma_km"] ** 2 * np.outer(a["dir"], a["dir"]) for a in ax)
    np.testing.assert_allclose(recon, c, atol=1e-12)
    assert ax[0]["dir"][1] > 0.99          # the big axis is along-track, sign-normalised


# ------------------------------------------------------------------ routes --

def test_synthetic_route(asset_in_db):
    c = TestClient(app)
    r = c.get("/api/scenarios/synthetic-encounter?miss_m=500&crossing_deg=45")
    assert r.status_code == 200
    j = r.json()
    assert j["synthetic"]["achieved"]["crossing_deg"] == pytest.approx(45.0, abs=0.05)
    assert {"fine", "coarse", "uncertainty"} <= set(j)
    assert len(j["fine"]["tracks"]) == 2
    assert c.get("/api/scenarios/synthetic-encounter?crossing_deg=1").status_code == 422
    assert c.get("/api/scenarios/synthetic-encounter?asset=1").status_code == 404


def test_encounter_uncertainty_route(asset_in_db):
    """A stored conjunction built from the synthetic pair: the route recomputes
    the uncertainty from current TLEs at the refined TCA."""
    p = se.build_scenario(se.SyntheticSpec())
    l1, l2 = p["synthetic"]["object"]["tle"]
    obj = parse_tle(l1, l2)
    with tx() as conn:
        conn.execute("INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2)"
                     " VALUES (?,?,?,?,?)", (obj.norad_id, "SYN", obj.epoch.isoformat(), l1, l2))
        cid = conn.execute(
            """INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km, rel_speed_kms, pc,
                   sigma_asset, sigma_object, geometry, hbr_m, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (ASSET_NORAD, obj.norad_id, p["tca"][:19], 0.4, 7.6, 1e-6, "[1,1,1]", "[1,1,1]", "{}",
             20.0, p["tca"])).lastrowid
    c = TestClient(app)
    j = c.get(f"/api/conjunctions/{cid}/encounter/uncertainty").json()
    assert j["stored_pc"] == 1e-6
    assert j["hbr_km"] == pytest.approx(0.02)
    assert j["miss_km"] == pytest.approx(p["uncertainty"]["miss_km"], abs=1e-3)   # refined TCA
    assert j["models"]["v2"]["available"] and math.isfinite(j["models"]["v2"]["pc"])
    assert c.get("/api/conjunctions/999999/encounter/uncertainty").status_code == 404


def test_orbits_route_flags_extrapolated_ages(asset_in_db):
    j = TestClient(app).get(f"/api/orbits?ids={ASSET_NORAD}&minutes=10").json()
    u = j["tracks"][0]["uncertainty"]
    # the test TLE is from 2026-07; "now" is far past the 12-day fitted range
    assert u["age_days"] > 12 and u["extrapolated"] is True
    assert len(u["axes_rsw"]) == 3


def test_refine_tca_finds_the_true_closest_approach(asset_in_db):
    """From a whole-second TCA the screening refinement is biased (it fits a
    parabola to the distance); refine_tca lands on rel_r . rel_v = 0."""
    from datetime import datetime, timezone
    from app.campaign.planner import _locate_tca
    p = se.build_scenario(se.SyntheticSpec())
    a, o = (parse_tle(*p["synthetic"][k]["tle"]) for k in ("asset", "object"))
    whole = datetime.fromisoformat(p["tca"][:19]).replace(tzinfo=timezone.utc)
    t = encounter_view.refine_tca(a, o, _locate_tca(a, o, whole))
    r1, v1 = encounter_view._state(a, t)
    r2, v2 = encounter_view._state(o, t)
    # residual timing error (rel_r.rel_v / |rel_v|^2): microseconds, at datetime's resolution
    assert abs(np.dot(r2 - r1, v2 - v1)) / np.dot(v2 - v1, v2 - v1) < 1e-4
    assert np.linalg.norm(r2 - r1) == pytest.approx(0.4, abs=0.025)


@pytest.mark.parametrize("crossing,miss", [(60.0, 400.0), (150.0, 300.0), (20.0, 800.0)])
def test_screening_refine_window_finds_the_true_tca(asset_in_db, crossing, miss):
    """Regression (2026-12-02): screening fitted its sub-second parabola to
    the distance, which is V-shaped near TCA, and landed up to 84 ms late --
    a 400 m pass came out ~0.7 km. Fitted to d^2 it is exact for straight-line
    relative motion."""
    from datetime import datetime, timezone
    from app.services.screening import _refine_window
    p = se.build_scenario(se.SyntheticSpec(crossing_deg=crossing, miss_m=miss))
    a, o = (parse_tle(*p["synthetic"][k]["tle"]) for k in ("asset", "object"))
    exact = datetime.fromisoformat(p["tca"])
    # start from a whole-second, off-centre time as the coarse search would
    tca, miss_km = _refine_window(a, o, exact.replace(microsecond=0, tzinfo=timezone.utc))
    assert abs((tca - exact).total_seconds()) < 1e-3
    assert miss_km * 1000 == pytest.approx(p["uncertainty"]["miss_km"] * 1000, abs=1.0)
