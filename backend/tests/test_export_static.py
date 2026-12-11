"""The public-site exporter (scripts/export_static.py) and the scenario
publication rules it enforces.

STATIC_KEYS is mirrored in frontend/src/staticKey.test.ts: the two key
functions must agree, or the public site asks for files that do not exist."""
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest

from app.services import replay

BACKEND = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("export_static", BACKEND / "scripts" / "export_static.py")
export_static = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export_static)

STATIC_KEYS = [
    ("/api/status", "status.json"),
    ("/api/conjunctions/123/encounter", "conjunctions/123/encounter.json"),
    ("/api/globe/sigma?at=2026-12-10T06:00:00.000Z", "globe/sigma__at_2026-12-10T06_00_00.000Z.json"),
    ("/api/globe/replay/x/encounter?as_of=2026-07-26T13%3A17%3A54.606336%2B00%3A00",
     "globe/replay/x/encounter__as_of_2026-07-26T13_17_54.606336_00_00.json"),
    ("/api/globe/replay/x/encounter?as_of=2026-07-26T13:17:54.606336+00:00",
     "globe/replay/x/encounter__as_of_2026-07-26T13_17_54.606336_00_00.json"),
    ("/api/spaceweather?days_back=400&days_ahead=45", "spaceweather__days_back_400_days_ahead_45.json"),
    ("/api/anomalies?limit=1000", "anomalies__limit_1000.json"),
]


@pytest.mark.parametrize("url,key", STATIC_KEYS)
def test_static_key(url, key):
    assert export_static.static_key(url) == key


def test_iso_ms_matches_javascript_toISOString():
    from datetime import datetime, timezone
    t = datetime(2026, 12, 10, 6, tzinfo=timezone.utc)
    assert export_static.iso_ms(t) == "2026-12-10T06:00:00.000Z"


def test_build_refuses_a_database_with_spacetrack_rows(tmp_path):
    from app.core.config import settings
    from app.core.db import get_conn

    conn = get_conn()
    conn.execute(
        "INSERT INTO tle_history (norad_id, epoch, line1, line2, source, fetched_at)"
        " VALUES (1, '2026-01-01T00:00:00+00:00', 'l1', 'l2', 'spacetrack', '2026-01-01')")
    conn.commit()
    args = Namespace(db=str(settings.db_path), out=str(tmp_path / "out"), local_preview=False,
                     days_before=1.0, days_after=1.0, max_events=10)
    assert export_static.build(args) == 3
    assert not (tmp_path / "out").exists()


def test_only_celestrak_scenarios_are_publishable():
    sc = replay.SCENARIOS
    assert sc["iridium33-cosmos2251"].tle_source not in replay.PUBLISHABLE_SOURCES
    assert sc["flock4g15-starlink6194"].tle_source in replay.PUBLISHABLE_SOURCES


def test_case_study_replays_offline():
    """The case study's committed TLEs reproduce the README figure under v2,
    which needs no catalog context (PI-GAT does; see the frozen record)."""
    from app.api.globe import replay_encounter

    flock = replay.SCENARIOS["flock4g15-starlink6194"]
    assert replay.run_replay(flock.id)["points"] == 6
    uq = replay_encounter(flock.id)["uncertainty"]
    assert uq["miss_km"] == pytest.approx(1.18, abs=0.01)
    assert uq["rel_speed_kms"] == pytest.approx(10.8, abs=0.05)
    assert uq["models"]["v2"]["pc"] == pytest.approx(7.22e-7, rel=0.01)


def test_frozen_case_study_matches_the_readme_figure():
    root = export_static.CASE_DIR / "flock4g15-starlink6194"
    prov = json.loads((root / "provenance.json").read_text())
    assert prov["tle_source"] == "celestrak"
    assert prov["models"]["pigat"]["context_mode"] == "catalog_graph"
    enc = json.loads((root / export_static.static_key(
        "/api/globe/replay/flock4g15-starlink6194/encounter")).read_text())
    models = enc["uncertainty"]["models"]
    assert models["v2"]["pc"] == pytest.approx(7.2e-7, rel=0.02)
    assert models["pigat"]["pc"] == pytest.approx(8.7e-6, rel=0.02)
