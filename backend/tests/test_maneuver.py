"""Sequence maneuver detector: features, serving, and what it says about a screening."""
import json
from datetime import timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sgp4.api import WGS72, Satrec
from sgp4.exporter import export_tle

from app.astro.tle import parse_tle
from app.core.db import get_conn
from app.main import app
from app.ml.maneuver_features import RESIDUALS, series_steps, thin
from app.ml.maneuver_seq import alarms, load_detector
from app.services import maneuvers

BURN_DAY = 20


def _history(days: int = 40, raise_km: float = 0.0, per_day: int = 1) -> list:
    """TLEs of a drag-free object that raises its orbit once, after BURN_DAY, with
    the fit noise a real TLE series has (metres in semi-major axis)."""
    rng = np.random.default_rng(1)
    n0 = 0.06                                         # rad/min
    a0 = (398600.4418 / (n0 / 60) ** 2) ** (1 / 3)    # km
    out = []
    phase, t_prev = 1.0, 0.0
    for k in range(days * per_day):
        day = k / per_day
        n = n0 * (1 - 1.5 * raise_km / a0) if day > BURN_DAY else n0
        sat = Satrec()
        phase, t_prev = (phase + n * (day - t_prev) * 1440.0) % (2 * np.pi), day
        e = rng.normal(size=4)
        sat.sgp4init(WGS72, "i", 25544, 25545.0 + day, 0.0, 0.0, 0.0, 0.001 + 5e-6 * e[0], 1.0, 1.0 + 1e-5 * e[1],
                     phase + 1e-5 * e[2], n * (1 + 5e-10 * e[3]), 1.0)
        out.append(parse_tle(*export_tle(sat)))
    return out


def test_thin_is_daily_and_keeps_the_newest():
    tles = _history(10, per_day=4)
    kept = thin(tles)
    assert kept[-1].epoch == tles[-1].epoch
    gaps = [(b.epoch - a.epoch) / timedelta(days=1) for a, b in zip(kept, kept[1:])]
    assert min(gaps) >= 0.74 and len(kept) < 15


def test_residuals_show_a_burn_at_its_step():
    d = series_steps(_history(raise_km=2.0))
    da = d["res"][:, RESIDUALS.index("da")]
    k = int(np.argmax(np.abs(da)))
    assert da[k] == pytest.approx(2.0, abs=0.1)
    assert np.abs(np.delete(da, k)).max() < 0.05


def test_alarms_are_separate_and_strongest_first():
    t = np.array([0.0, 1.0, 2.0, 10.0])
    assert alarms(t, np.array([1.0, 5.0, 2.0, 3.0])).tolist() == [1, 3]


def test_detector_finds_the_burn_and_nothing_else():
    det = load_detector()
    assert det.scan(_history(5)) is None          # too short to say anything
    found = det.scan(_history(raise_km=2.0))["found"]
    epochs = [t.epoch.timestamp() / 86400 for t in _history()]
    assert len(found) == 1
    assert 0 <= found[0]["by"] - epochs[BURN_DAY] <= 2.1
    assert found[0]["da_km"] == pytest.approx(2.0, abs=0.1)


def test_event_warns_when_an_object_burned_after_its_tle(monkeypatch):
    tles = _history(raise_km=2.0)
    conn = get_conn()
    used, tca = tles[BURN_DAY - 2].epoch, tles[BURN_DAY + 3].epoch
    for norad in (25544, 99001):
        conn.execute("INSERT INTO tle_current VALUES (?,?,?,?,?)",
                     (norad, "SAT", tles[-1].epoch.isoformat(), tles[-1].line1, tles[-1].line2))
    for t in tles:
        conn.execute("INSERT INTO tle_history (norad_id, epoch, line1, line2, fetched_at) VALUES (?,?,?,?,?)",
                     (25544, t.epoch.isoformat(), t.line1, t.line2, "x"))
    t = tles[BURN_DAY - 2]
    conn.execute("INSERT INTO tle_history (norad_id, epoch, line1, line2, fetched_at) VALUES (?,?,?,?,?)",
                 (99001, t.epoch.isoformat(), t.line1, t.line2, "x"))
    age = (tca - used) / timedelta(days=1)
    geo = {"tca": tca.isoformat(), "asset_tle_age_days": age, "object_tle_age_days": age}
    cid = conn.execute(
        "INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km, rel_speed_kms, geometry, created_at)"
        " VALUES (25544, 99001, ?, 1, 10, ?, ?)", (tca.isoformat(), json.dumps(geo), "x")).lastrowid
    conn.commit()
    client = TestClient(app)
    def got():
        return {m["role"]: m["status"] for m in client.get(f"/api/globe/events/{cid}/maneuvers").json()}

    # this simulated burn is only a weak alarm, and a weak alarm may not question a screening
    assert got() == {"asset": "quiet", "object": "short_history"}
    monkeypatch.setattr(maneuvers, "WARN_SHARE", 0.5)
    assert got() == {"asset": "burned_after", "object": "short_history"}
    conn.execute("INSERT INTO objects (norad_id, name, object_type) VALUES (25544, 'SAT', 'DEB')")
    conn.commit()
    assert got()["asset"] == "quiet"              # debris cannot burn
    assert len(client.get("/api/globe/maneuvers/25544").json()["burns"]) == 1
    assert client.get("/api/globe/maneuvers/99001").json() == {"status": "short_history"}
    assert client.get("/api/globe/events/999999/maneuvers").status_code == 404
