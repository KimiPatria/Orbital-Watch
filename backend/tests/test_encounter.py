"""The /conjunctions/{id}/encounter endpoint: TCA-centered dual tracks."""
import math

import pytest
from fastapi import HTTPException

from app.api.routes import conjunction_encounter
from app.core.db import get_conn
from conftest import ISS_TLE

# Just under an hour after the ISS TLE's epoch (2019-12-09 ~16:38 UTC).
TCA = "2019-12-09T17:30:00+00:00"


def _seed_conjunction() -> int:
    """Two catalog entries (same TLE lines under different NORAD ids — enough
    for propagation) and one conjunction between them at TCA."""
    conn = get_conn()
    for norad, name in ((25544, "ISS (ZARYA)"), (99001, "TEST DEB")):
        conn.execute(
            "INSERT INTO tle_current (norad_id, name, epoch, line1, line2)"
            " VALUES (?,?,?,?,?)",
            (norad, name, "2019-12-09T16:38:00", *ISS_TLE),
        )
    cur = conn.execute(
        "INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km,"
        " rel_speed_kms, pc, hbr_m, created_at)"
        " VALUES (25544, 99001, ?, 1.2, 10.0, 1e-5, 20.0, ?)",
        (TCA, TCA),
    )
    conn.commit()
    return cur.lastrowid


def test_unknown_conjunction_404s():
    with pytest.raises(HTTPException) as exc:
        conjunction_encounter(424242)
    assert exc.value.status_code == 404


def test_missing_tle_404s():
    cid = _seed_conjunction()
    conn = get_conn()
    conn.execute("DELETE FROM tle_current WHERE norad_id=99001")
    conn.commit()
    with pytest.raises(HTTPException) as exc:
        conjunction_encounter(cid)
    assert exc.value.status_code == 404
    assert "object" in exc.value.detail


def test_encounter_tracks_shape_and_alignment():
    cid = _seed_conjunction()
    d = conjunction_encounter(cid)

    assert d["tca"] == TCA
    assert d["miss_km"] == 1.2

    # fine window: TCA +/- 180 s at 0.5 s -> 721 aligned samples per track
    fine = d["fine"]
    assert fine["step_s"] == 0.5
    assert [t["role"] for t in fine["tracks"]] == ["asset", "object"]
    n = len(fine["tracks"][0]["points_teme_km"])
    assert n == 721
    assert len(fine["tracks"][1]["points_teme_km"]) == n

    # identical TLEs must yield identical tracks — the index-alignment check
    mid_a = fine["tracks"][0]["points_teme_km"][n // 2]
    mid_b = fine["tracks"][1]["points_teme_km"][n // 2]
    assert math.dist(mid_a, mid_b) < 1e-9

    # midpoint of the fine window sits at a plausible LEO radius
    r = math.hypot(*mid_a)
    assert 6600 < r < 7200

    # coarse: one full revolution each (~92.6 min for the ISS), 241 samples
    coarse = d["coarse"]["tracks"]
    assert len(coarse) == 2
    for t in coarse:
        assert 90 < t["period_min"] < 95
        assert len(t["points_teme_km"]) == 241
