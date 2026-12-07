"""Durable archive of what each scheduled pipeline run collected.

The scheduled pipeline used to persist its database only in the GitHub Actions
cache. The cache is evicted after 7 days unused, and GitHub disables a
scheduled workflow after 60 days without repository activity; both happened in
2026-10, and the TLE history collected from 2026-07-28 to 2026-10-04 was lost.
So each run now also writes what it newly collected to small gzipped CSVs,
which the workflow uploads as release assets (outside git history, so clones
stay small, and never evicted). `import` loads them back into any database:
the workflow does that when its cache is gone, and a developer can do it to
bring a local database up to date.

    python scripts/tle_archive.py export --since 2026-12-07T06:00:00Z --out DIR
    python scripts/tle_archive.py import FILE [FILE ...]

Only CelesTrak-sourced TLEs are exported. The assets are public, and
Space-Track's user agreement does not allow redistributing its data.

Also exported: each space-weather forecast vintage (rows not yet observed).
The space_weather table overwrites a day's forecast with the next one, so
without this the forecast error the drag planner assumes (6% per day of lead)
could never be measured. Forecast files are for analysis and are not imported.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.db import get_conn, tx  # noqa: E402
from app.services.spaceweather import OBSERVED_TYPES  # noqa: E402

TLE_COLUMNS = ["norad_id", "epoch", "line1", "line2", "source", "fetched_at"]
SW_COLUMNS = ["day", "f107_obs", "f107_adj", "f107_c81", "ap_avg", "kp_sum", "data_type", "fetched_at"]
ARCHIVED_SOURCES = ("celestrak",)


def _since_iso(raw: str) -> str:
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    # Same isoformat the ingest writes, so the string comparison in SQL is exact.
    return dt.astimezone(timezone.utc).isoformat()


def _write(path: Path, columns: list[str], rows) -> int:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    n = 0
    for r in rows:
        w.writerow([r[c] for c in columns])
        n += 1
    if n:
        with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
            f.write(buf.getvalue())
    return n


def export(since: str, out_dir: Path, db_path: Path | None = None) -> list[Path]:
    """Write tle-<stamp>.csv.gz (and swf-<stamp>.csv.gz) for rows fetched since `since`."""
    since_iso = _since_iso(since)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with get_conn(db_path) as conn:
        marks = ",".join("?" * len(ARCHIVED_SOURCES))
        tles = conn.execute(
            f"SELECT {', '.join(TLE_COLUMNS)} FROM tle_history"
            f" WHERE fetched_at >= ? AND source IN ({marks}) ORDER BY norad_id, epoch",
            (since_iso, *ARCHIVED_SOURCES))
        p = out_dir / f"tle-{stamp}.csv.gz"
        n_tle = _write(p, TLE_COLUMNS, tles)
        if n_tle:
            written.append(p)
        types = ",".join("?" * len(OBSERVED_TYPES))
        sw = conn.execute(
            f"SELECT {', '.join(SW_COLUMNS)} FROM space_weather"
            f" WHERE fetched_at >= ? AND (data_type IS NULL OR data_type NOT IN ({types})) ORDER BY day",
            (since_iso, *OBSERVED_TYPES))
        p = out_dir / f"swf-{stamp}.csv.gz"
        n_sw = _write(p, SW_COLUMNS, sw)
        if n_sw:
            written.append(p)
    print(f"exported {n_tle} TLEs and {n_sw} forecast days fetched since {since_iso}")
    return written


def import_files(paths: list[Path], db_path: Path | None = None) -> int:
    """INSERT OR IGNORE archived TLEs into tle_history. Returns rows added."""
    added = 0
    with tx(db_path) as conn:
        for path in paths:
            with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
                rows = [tuple(r[c] for c in TLE_COLUMNS) for r in csv.DictReader(f)]
            before = conn.total_changes
            conn.executemany(
                f"INSERT OR IGNORE INTO tle_history ({', '.join(TLE_COLUMNS)}) VALUES (?,?,?,?,?,?)",
                [(int(r[0]), *r[1:]) for r in rows])
            added += conn.total_changes - before
    print(f"imported {added} new TLEs from {len(paths)} file(s)")
    return added


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--since", required=True, help="ISO time; rows fetched at or after it")
    e.add_argument("--out", required=True, type=Path)
    i = sub.add_parser("import")
    i.add_argument("files", nargs="*", type=Path)
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.since, args.out)
    else:
        files = [f for f in args.files if f.name.startswith("tle-")]
        import_files(files)


if __name__ == "__main__":
    main()
