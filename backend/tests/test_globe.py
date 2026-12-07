"""Bulk payloads behind the globe console, and the screening-TLE lookup."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app.core.db import get_conn
from app.main import app
from app.services import encounter_view
from conftest import ISS_TLE

EPOCH = datetime(2019, 12, 9, 16, 38, 29, 363456, tzinfo=timezone.utc)
TCA = EPOCH + timedelta(hours=6)


@pytest.fixture()
def client():
    return TestClient(app)


def _seed(history: bool = True, n_screenings: int = 1) -> list[int]:
    conn = get_conn()
    for norad, name, typ in ((25544, "ISS (ZARYA)", "PAY"), (99001, "TEST DEB", "DEB")):
        conn.execute("INSERT INTO tle_current VALUES (?,?,?,?,?)",
                     (norad, name, EPOCH.isoformat(), *ISS_TLE))
        conn.execute("INSERT INTO objects (norad_id, name, object_type) VALUES (?,?,?)",
                     (norad, name, typ))
        if history:
            conn.execute(
                "INSERT INTO tle_history (norad_id, epoch, line1, line2, fetched_at)"
                " VALUES (?,?,?,?,?)", (norad, EPOCH.isoformat(), *ISS_TLE, EPOCH.isoformat()))
    ids = []
    for k in range(n_screenings):
        tca = TCA + timedelta(seconds=2 * k)
        geo = {"tca": tca.isoformat(),
               "asset_tle_age_days": (tca - EPOCH) / timedelta(days=1),
               "object_tle_age_days": (tca - EPOCH) / timedelta(days=1)}
        cur = conn.execute(
            "INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km,"
            " rel_speed_kms, pc, hbr_m, geometry, created_at)"
            " VALUES (25544, 99001, ?, 1.2, 10.0, 1e-5, 20.0, ?, ?)",
            (tca.isoformat(), json.dumps(geo), tca.isoformat()))
        ids.append(cur.lastrowid)
    conn.commit()
    return ids


def _row(cid: int):
    return get_conn().execute("SELECT * FROM conjunctions WHERE id=?", (cid,)).fetchone()


def test_encounter_uses_the_tles_it_was_screened_with():
    """A newer current TLE must not replace the one behind a past event."""
    cid, = _seed()
    conn = get_conn()
    newer = ISS_TLE[0].replace("19343.69339541", "19353.69339541")
    conn.execute("UPDATE tle_current SET line1=?", (newer,))
    conn.commit()
    asset, obj, source = encounter_view.screening_pair(conn, _row(cid))
    assert source == "screening"
    assert abs((asset.epoch - EPOCH).total_seconds()) < 1
    assert obj.name == "TEST DEB"


def test_encounter_falls_back_to_current_tles():
    cid, = _seed(history=False)
    asset, obj, source = encounter_view.screening_pair(get_conn(), _row(cid))
    assert source == "current" and asset is not None and obj is not None


def test_catalog_is_columnar_and_aligned(client):
    _seed()
    d = client.get("/api/globe/catalog").json()
    assert d["count"] == 2 and d["norad"] == [25544, 99001] and d["type"] == ["PAY", "DEB"]
    assert all(len(d[k]) == 2 for k in ("name", "line1", "line2", "country", "perigee_km"))


def test_sigma_only_inside_the_fitted_ages(client):
    _seed()
    inside = client.get("/api/globe/sigma", params={"at": "2019-12-11T00:00:00Z"}).json()
    assert len(inside["sigma_s_km"]) == 2 and all(s > 0 for s in inside["sigma_s_km"])
    for at in ("2019-12-01T00:00:00Z", "2020-02-01T00:00:00Z"):  # before the epoch; too stale
        assert client.get("/api/globe/sigma", params={"at": at}).json()["sigma_s_km"] == [None, None]
    assert client.get("/api/globe/sigma", params={"at": "yesterday"}).status_code == 422


def test_rescreened_encounter_shows_once(client):
    ids = _seed(n_screenings=3)
    d = client.get("/api/globe/events").json()
    assert d["id"] == ids
    assert d["superseded"] == [True, True, False]
    assert d["screenings"] == [3, 3, 3]


def test_uncertainty_at_a_chosen_time(client):
    _seed()
    d = client.get("/api/globe/uncertainty",
                   params={"ids": "25544,1,x", "at": "2019-12-11T00:00:00Z"}).json()
    assert list(d["objects"]) == ["25544"]
    u = d["objects"]["25544"]
    assert len(u["axes_rsw"]) == 3 and not u["extrapolated"]


def test_replay_encounter_without_tles_says_so(client):
    assert client.get("/api/globe/replay/nope/encounter").status_code == 404
    r = client.get("/api/globe/replay/iridium33-cosmos2251/encounter")
    assert r.status_code == 409


def test_history_lookup_takes_the_nearest_epoch():
    """Two epochs under a second apart: the stored age identifies one of them."""
    cid, = _seed()
    conn = get_conn()
    early = EPOCH - timedelta(seconds=0.4)
    other = (ISS_TLE[0].replace(" .00001764", " .00000001"), ISS_TLE[1])
    conn.execute("INSERT INTO tle_history (norad_id, epoch, line1, line2, fetched_at)"
                 " VALUES (99001, ?, ?, ?, ?)", (early.isoformat(), *other, early.isoformat()))
    conn.commit()
    _, obj, source = encounter_view.screening_pair(conn, _row(cid))
    assert source == "screening" and obj.line1 == ISS_TLE[0]


def _run(conn, rid: int, start: datetime):
    conn.execute("INSERT INTO screening_runs (id, started_at, status) VALUES (?,?,'done')",
                 (rid, start.isoformat()))


def test_pass_a_later_run_no_longer_finds_is_cleared(client):
    """A later run covers the TCA with a TLE that puts the pair far apart."""
    cid, = _seed()
    conn = get_conn()
    _run(conn, 1, EPOCH)
    _run(conn, 2, EPOCH + timedelta(hours=3))
    conn.execute("UPDATE conjunctions SET run_id=1")
    conn.execute(  # what run 2 did find, later, so that it covers the first TCA
        "INSERT INTO conjunctions (run_id, asset_norad, object_norad, tca, miss_km,"
        " rel_speed_kms, created_at) VALUES (2, 25544, 99002, ?, 5, 10, '')",
        ((TCA + timedelta(hours=9)).isoformat(),))
    conn.commit()
    cleared = lambda: dict(zip(*(client.get("/api/globe/events").json()[k] for k in ("id", "cleared"))))[cid]  # noqa: E731
    assert cleared() is False  # same orbit: still close, so the event stands

    from app.api import globe
    globe._cleared_memo.clear()
    moved = ISS_TLE[1].replace("  85.6398", " 265.6398")  # half an orbit away
    fresh = EPOCH + timedelta(hours=2)
    conn.execute("INSERT INTO tle_history (norad_id, epoch, line1, line2, fetched_at)"
                 " VALUES (99001, ?, ?, ?, '')", (fresh.isoformat(), ISS_TLE[0], moved))
    conn.commit()
    globe._events_cache["key"] = None
    assert cleared() is True


def test_coverage_reports_the_gaps(client):
    ids = _seed()
    conn = get_conn()
    _run(conn, 1, TCA - timedelta(hours=1))
    conn.execute("UPDATE conjunctions SET run_id=1 WHERE id=?", (ids[0],))
    conn.commit()
    (a, b), = client.get("/api/globe/events").json()["coverage"]
    assert b - a == pytest.approx(3600, abs=1)
