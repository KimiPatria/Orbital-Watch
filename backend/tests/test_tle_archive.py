"""The pipeline's durable archive: export what a run collected, import it back."""
import importlib.util
from pathlib import Path

from app.core.db import get_conn, tx

_spec = importlib.util.spec_from_file_location(
    "tle_archive", Path(__file__).resolve().parents[1] / "scripts" / "tle_archive.py")
tle_archive = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tle_archive)

OLD = "2026-12-07T05:00:00.000000+00:00"
NEW = "2026-12-07T06:17:03.123456+00:00"


def _seed():
    with tx() as conn:
        conn.executemany(
            "INSERT INTO tle_history (norad_id, epoch, line1, line2, source, fetched_at) VALUES (?,?,?,?,?,?)",
            [(25544, "2026-12-06T22:32:47+00:00", "l1a", "l2a", "celestrak", NEW),
             (100057, "2026-12-06T20:59:56+00:00", "l1b", "l2b", "celestrak", NEW),
             (25544, "2026-12-05T10:00:00+00:00", "l1c", "l2c", "celestrak", OLD),      # earlier run
             (43013, "2026-12-06T12:00:00+00:00", "l1d", "l2d", "spacetrack", NEW)])    # not ours to publish
        conn.executemany(
            "INSERT INTO space_weather (day, f107_obs, data_type, fetched_at) VALUES (?,?,?,?)",
            [("2026-12-06", 150.0, "OBS", NEW),
             ("2026-12-20", 140.0, "PRD", NEW)])


def test_export_takes_only_this_runs_celestrak_rows_and_the_forecast(tmp_path):
    _seed()
    files = tle_archive.export("2026-12-07T06:00:00Z", tmp_path)
    assert sorted(f.name[:4] for f in files) == ["swf-", "tle-"]

    # a fresh database gets exactly the new CelesTrak rows back
    other = tmp_path / "other.sqlite3"
    added = tle_archive.import_files([f for f in files if f.name.startswith("tle-")], other)
    assert added == 2
    rows = get_conn(other).execute("SELECT norad_id, source, fetched_at FROM tle_history ORDER BY norad_id").fetchall()
    assert [tuple(r) for r in rows] == [(25544, "celestrak", NEW), (100057, "celestrak", NEW)]

    # importing again adds nothing
    assert tle_archive.import_files([f for f in files if f.name.startswith("tle-")], other) == 0


def test_export_writes_nothing_when_nothing_is_new(tmp_path):
    _seed()
    assert tle_archive.export("2026-12-08T00:00:00Z", tmp_path) == []
