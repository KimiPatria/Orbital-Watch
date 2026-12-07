"""Load Space-Track's yearly TLE bundles into tle_history — no API requests.

Space-Track publishes the full TLE history as one zip per year on their cloud
storage (link in their API usage policy emails/docs). Download those by hand,
then:

    python training/load_tle_zip.py path/to/2025.zip [more.zip ...] --sample 200

Each zip member is streamed as text (2-line or 3-line TLE format) and only
the target objects are kept (watchlist + the same seeded sample that
collect_history.py uses), so a multi-GB year never sits in memory. Loading is
idempotent: (norad_id, epoch) is the primary key and rows are INSERT OR
IGNORE, so re-running a file changes nothing.
"""
from __future__ import annotations

import argparse
import io
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import _common  # noqa: F401  (sys.path bootstrap)

from app.astro.tle import parse_tle
from app.core.db import get_conn, tx
from collect_history import _targets

BATCH = 5000


def _norad_of(line1: str) -> int | None:
    """Catalog number from TLE columns 3-7, including Alpha-5 ("A0001" =
    100001): a leading letter (I and O skipped) stands for 10..33 in the
    ten-thousands place. None if malformed."""
    field = line1[2:7]
    try:
        if field[:1].isalpha():
            letter = field[0].upper()
            if letter in "IO":
                return None
            idx = ord(letter) - ord("A") + 10
            idx -= (letter > "I") + (letter > "O")
            return idx * 10000 + int(field[1:])
        return int(field)
    except ValueError:
        return None


def iter_tles(stream, targets: set[int]):
    """Yield (name, line1, line2) for target objects from a text stream."""
    name = ""
    pending: str | None = None
    for raw in stream:
        line = raw.rstrip()
        if line.startswith("1 "):
            pending = line if _norad_of(line) in targets else None
        elif line.startswith("2 "):
            if pending is not None:
                yield name, pending, line
            pending = None
        else:
            name = line.strip()
            pending = None


def load_zip(conn, path: Path, targets: set[int]) -> tuple[int, int]:
    """Returns (rows seen for targets, rows newly inserted)."""
    fetched_at = datetime.now(timezone.utc).isoformat()
    seen = inserted = 0
    batch: list[tuple] = []

    def flush() -> None:
        nonlocal inserted
        if not batch:
            return
        before = conn.total_changes
        with tx() as c:
            c.executemany(
                "INSERT OR IGNORE INTO tle_history"
                " (norad_id, epoch, line1, line2, source, fetched_at)"
                " VALUES (?,?,?,?,?,?)",
                batch,
            )
        inserted += conn.total_changes - before
        batch.clear()

    with zipfile.ZipFile(path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            with zf.open(member) as raw:
                for name, l1, l2 in iter_tles(io.TextIOWrapper(raw, errors="replace"), targets):
                    try:
                        t = parse_tle(l1, l2, name)
                    except Exception:
                        continue  # malformed entry — skip
                    seen += 1
                    batch.append((t.norad_id, t.epoch.isoformat(), l1, l2,
                                  "spacetrack_bulk", fetched_at))
                    if len(batch) >= BATCH:
                        flush()
    flush()
    return seen, inserted


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+", type=Path)
    ap.add_argument("--sample", type=int, default=200,
                    help="random catalog objects beyond the watchlist to keep")
    args = ap.parse_args()
    conn = get_conn()
    targets = set(_targets(conn, args.sample))
    print(f"{len(targets)} target objects")
    for z in args.zips:
        seen, new = load_zip(conn, z, targets)
        print(f"{z.name}: {seen} TLEs for targets, {new} new")
