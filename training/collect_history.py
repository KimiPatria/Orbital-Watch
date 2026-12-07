"""Populate the TLE history store used for training.

Sources:
1. The pipeline itself — every ingest appends to tle_history, so simply
   running the daily pipeline builds a training corpus over time for free.
2. Bulk history — Space-Track's yearly zip bundles, loaded once with
   training/load_tle_zip.py. No API requests.
3. This script — new Space-Track element sets since the previous check:

       python training/collect_history.py --sample 200

It sends exactly ONE request per run, Space-Track's recommended optimized
GP query filtered on CREATION_DATE:

    /basicspacedata/query/class/gp/decay_date/null-val
        /CREATION_DATE/>{time of my previous successful check}/format/tle

- **No duplicates by construction.** The CREATION_DATE lower bound is the
  time of the previous successful check (stored in the meta table), so each
  published element set is requested once. There is no overlap window.
- **No gp_history.** That class is for ad-hoc one-off queries, not for this.
- **No retries, no fan-out.** A failed request ends the run; the stored
  checkpoint is not advanced, so the next run asks for the same range.
- **At most once per day**, and production requests are refused outside the
  :10-:20 / :40-:50 UTC minutes (see app/services/spacetrack.py). By default
  everything goes to Space-Track's test server.
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta, timezone

import _common  # noqa: F401  (sys.path bootstrap)

from app.astro.tle import parse_tle_text
from app.core.db import get_conn, tx
from app.services.spacetrack import SpaceTrackClient

META_KEY = "spacetrack_gp_last_check"
MIN_INTERVAL_HOURS = 20.0   # refuse to query more often than this
FIRST_RUN_LOOKBACK_H = 24.0  # no checkpoint yet: ask for the last day only


def _targets(conn, sample: int) -> list[int]:
    watch = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM watchlist")]
    catalog = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM tle_current")]
    pool = [n for n in catalog if n not in set(watch)]
    random.seed(42)  # stable sample so the corpus accumulates, not churns
    return sorted(set(watch) | set(random.sample(pool, min(sample, len(pool)))))


def last_check(conn) -> datetime | None:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (META_KEY,)).fetchone()
    return datetime.fromisoformat(row["value"]) if row and row["value"] else None


def plan(conn, now: datetime, min_interval_hours: float = MIN_INTERVAL_HOURS
         ) -> tuple[datetime | None, str]:
    """Decide the CREATION_DATE lower bound for this run, or None to skip.
    Pure/offline — no network."""
    prev = last_check(conn)
    if prev is None:
        return now - timedelta(hours=FIRST_RUN_LOOKBACK_H), "no previous check: last day only"
    if now - prev < timedelta(hours=min_interval_hours):
        age_h = (now - prev).total_seconds() / 3600
        return None, (f"last check was {age_h:.1f} h ago "
                      f"(minimum {min_interval_hours:.0f} h) — nothing to do")
    return prev, f"everything created since the previous check ({prev.isoformat()})"


def collect(sample: int, min_interval_hours: float = MIN_INTERVAL_HOURS,
            client_factory=SpaceTrackClient) -> int:
    conn = get_conn()
    # Captured BEFORE the request: anything published while the request is in
    # flight is picked up by the next run, never lost.
    now = datetime.now(timezone.utc)
    since, why = plan(conn, now, min_interval_hours)
    print(why)
    if since is None:
        return 0

    targets = set(_targets(conn, sample))
    client = client_factory()
    try:
        text = client.gp_created_since(since)   # the only request this run
    finally:
        client.close()

    stored = _store(conn, parse_tle_text(text), targets, now.isoformat())
    # Advance the checkpoint only after the data is safely stored.
    with tx() as c:
        c.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                  (META_KEY, now.isoformat()))
    print(f"done: 1 request, {stored} TLEs stored for {len(targets)} targets")
    return stored


def _store(conn, tles, allowed_ids: set[int], fetched_at: str) -> int:
    rows = [
        (t.norad_id, t.epoch.isoformat(), t.line1, t.line2, "spacetrack", fetched_at)
        for t in tles if t.norad_id in allowed_ids
    ]
    with tx() as c:
        c.executemany(
            "INSERT OR IGNORE INTO tle_history"
            " (norad_id, epoch, line1, line2, source, fetched_at)"
            " VALUES (?,?,?,?,?,?)",
            rows,
        )
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=200,
                    help="random catalog objects beyond the watchlist to keep")
    args = ap.parse_args()
    collect(args.sample)
