"""Risk forecaster: its inputs, its forecast, and the event outlook route."""
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.db import get_conn
from app.main import app
from app.ml.risk_features import PORTABLE, portable_rows
from app.ml.risk_forecast import RiskForecaster
from test_maneuver import _history

# The trained forecaster is a record, not served: it failed on this system's passes.
RECORD = Path(__file__).resolve().parents[2] / "data" / "training" / "risk_runs" / "risk_model.json"


def _cdm(t: float, risk: float, **kw) -> dict:
    return {"time_to_tca": t, "risk": risk, "max_risk_estimate": risk + 1, "mahalanobis_distance": 2.0,
            "miss_distance": 900.0, "relative_speed": 9000.0, "relative_position_r": 100.0,
            "relative_position_t": 0.0, "relative_position_n": 894.0, "c_sigma_r": 50.0, "c_sigma_t": 5000.0,
            "c_object_type": "DEBRIS", **kw}


def test_a_row_depends_only_on_warnings_before_it():
    early = [_cdm(6, -9), _cdm(4, -8)]
    later = early + [_cdm(2.5, -5)]
    assert np.array_equal(portable_rows(early), portable_rows(later)[:2])
    assert portable_rows(later).shape == (3, len(PORTABLE))


def test_uncertainty_scale_does_not_enter_except_through_risk_and_mahalanobis():
    """This system's sigmas are ~1000x ESA's: the inputs must not see that directly."""
    a = portable_rows([_cdm(5, -9), _cdm(3, -8)])
    b = portable_rows([_cdm(5, -9, c_sigma_r=5e4, c_sigma_t=5e6), _cdm(3, -8, c_sigma_r=5e4, c_sigma_t=5e6)])
    assert np.array_equal(a, b)


def test_forecast_uses_only_warnings_two_days_out():
    if not RECORD.exists():
        pytest.skip("no trained forecaster")
    model = RiskForecaster(json.loads(RECORD.read_text(encoding="utf-8")))
    base = [_cdm(6, -12), _cdm(3, -9)]
    a = model.forecast(base)
    assert model.forecast(base + [_cdm(0.5, -3)]) == a
    assert model.forecast([_cdm(1.0, -5)]) is None
    q = a["final_log_pc"]
    assert 0.0 <= a["p_high"] <= 1.0 and q["q10"] <= q["q50"] <= q["q90"]
    assert a["warnings_used"] == 2


def test_outlook_route_gives_the_history_and_no_unvalidated_forecast():
    tles = _history(12)
    conn = get_conn()
    for norad, shift in ((25544, 0), (99001, 1)):
        for t in tles[shift::2]:
            l1, l2 = (x.replace("25544", str(norad)) for x in (t.line1, t.line2))
            conn.execute("INSERT INTO tle_history (norad_id, epoch, line1, line2, fetched_at) VALUES (?,?,?,?,?)",
                         (norad, t.epoch.isoformat(), l1, l2, "x"))
    tca = tles[-1].epoch + timedelta(hours=1)
    cid = conn.execute(
        "INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km, rel_speed_kms, created_at)"
        " VALUES (25544, 99001, ?, 1, 10, 'x')", (tca.isoformat(),)).lastrowid
    conn.commit()
    client = TestClient(app)
    got = client.get(f"/api/globe/events/{cid}/outlook").json()
    assert isinstance(got["history"], list) and got["forecast"] is None
    assert client.get("/api/globe/events/999999/outlook").status_code == 404
