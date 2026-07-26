"""Historical replay: the Iridium 33 / Cosmos 2251 backtest.

The end-to-end tests replay the committed archival TLE snapshots in
data/replay/ through the unchanged screening chain — no network, no
Space-Track account. They are skipped only if the snapshots are missing
(e.g. a stripped-down checkout)."""
from datetime import datetime, timedelta, timezone

import pytest

from app.services import replay
from app.services.replay import SCENARIOS, _latest_before, run_replay

IRIDIUM = SCENARIOS["iridium33-cosmos2251"]

snapshots_exist = all(
    replay._flat_file(IRIDIUM, n).exists()
    for n in (IRIDIUM.primary_norad, IRIDIUM.secondary_norad)
)
needs_snapshots = pytest.mark.skipif(
    not snapshots_exist, reason="archival TLE snapshots not present in data/replay/"
)


def test_scenario_preset():
    assert IRIDIUM.primary_norad == 24946      # Iridium 33
    assert IRIDIUM.secondary_norad == 22675    # Cosmos 2251
    assert IRIDIUM.outcome == "collision"
    assert IRIDIUM.outcome_utc == datetime(2009, 2, 10, 16, 56, tzinfo=timezone.utc)


def test_latest_before_picks_newest_not_after():
    class T:  # stand-in with just an epoch
        def __init__(self, epoch):
            self.epoch = epoch

    t0 = datetime(2009, 2, 1, tzinfo=timezone.utc)
    tles = [T(t0), T(t0 + timedelta(days=1)), T(t0 + timedelta(days=2))]
    assert _latest_before(tles, t0 - timedelta(hours=1)) is None
    assert _latest_before(tles, t0 + timedelta(hours=36)) is tles[1]
    assert _latest_before(tles, t0 + timedelta(days=9)) is tles[2]


@needs_snapshots
def test_replay_end_to_end_matches_history():
    """Replay the real 2009 lead-up offline and check it reproduces the
    known event: TCA at the actual collision time, ~11.6 km/s closing
    speed, miss estimate converging as TLEs freshen."""
    result = run_replay(IRIDIUM.id)
    assert result["points"] > 50

    from app.core.db import get_conn

    rows = get_conn().execute(
        "SELECT * FROM replay_points WHERE scenario_id=? ORDER BY as_of",
        (IRIDIUM.id,),
    ).fetchall()
    assert len(rows) == result["points"]
    assert all(r["data_source"] == "historical_replay" for r in rows)

    final = rows[-1]
    tca = datetime.fromisoformat(final["tca"])
    assert abs((tca - IRIDIUM.outcome_utc).total_seconds()) < 60
    assert final["rel_speed_kms"] == pytest.approx(11.6, abs=0.2)
    assert final["miss_km"] < 5.0            # TLE-grade close-approach estimate
    assert final["pc"] > rows[0]["pc"]       # risk sharpened as data freshened
    assert rows[0]["miss_km"] > final["miss_km"]


@needs_snapshots
def test_replay_api_surface():
    from fastapi.testclient import TestClient

    from app.main import app

    run_replay(IRIDIUM.id)
    client = TestClient(app)

    scenarios = client.get("/api/replay/scenarios").json()
    assert scenarios[0]["id"] == IRIDIUM.id
    assert scenarios[0]["data_source"] == "historical_replay"

    detail = client.get(f"/api/replay/{IRIDIUM.id}").json()
    assert detail["data_source"] == "historical_replay"
    assert all(p["data_source"] == "historical_replay" for p in detail["points"])
    assert detail["final"]["geometry"]["plane_cov_km2"] is not None
    # the alert gate (pc or miss threshold) must have tripped before the event
    assert detail["first_flagged"] is not None
    # frozen maneuver detector ran over both archival series
    names = {a["name"] for a in detail["anomaly_scan"]}
    assert names == {"IRIDIUM 33", "COSMOS 2251"}

    assert client.get("/api/replay/does-not-exist").status_code == 404
