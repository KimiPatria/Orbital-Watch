"""Populate the TLE history store used for training.

Two sources:
1. The pipeline itself — every ingest appends to tle_history, so simply
   running the daily pipeline builds a training corpus over time for free.
2. Space-Track gp_history (free account) — instant deep history. Set
   OCW_SPACETRACK_USER / OCW_SPACETRACK_PASSWORD and run:

       python training/collect_history.py --days 90 --sample 300

   Pulls history for the watchlist plus a random catalog sample. The
   client is deliberately rate-limited (~1 request / 3 s), so 300 objects
   takes ~15 minutes.
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta, timezone

import _common  # noqa: F401  (sys.path bootstrap)

from app.astro.tle import parse_tle_text
from app.core.db import get_conn, tx
from app.services.spacetrack import SpaceTrackClient


def collect(days: int, sample: int) -> None:
    conn = get_conn()
    watch = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM watchlist")]
    catalog = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM tle_current")]
    pool = [n for n in catalog if n not in set(watch)]
    random.seed(42)
    targets = watch + random.sample(pool, min(sample, len(pool)))
    print(f"fetching {days}d of history for {len(targets)} objects from Space-Track")

    client = SpaceTrackClient()
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    start_s, end_s = start.date().isoformat(), end.date().isoformat()
    fetched_at = end.isoformat()

    total = 0
    try:
        for i, norad in enumerate(targets, 1):
            try:
                text = client.gp_history_tle(norad, start_s, end_s)
            except Exception as exc:
                print(f"  [{i}/{len(targets)}] {norad}: FAILED ({exc})")
                continue
            tles = parse_tle_text(text)
            with tx() as c:
                c.executemany(
                    "INSERT OR IGNORE INTO tle_history"
                    " (norad_id, epoch, line1, line2, source, fetched_at)"
                    " VALUES (?,?,?,?,?,?)",
                    [
                        (t.norad_id, t.epoch.isoformat(), t.line1, t.line2,
                         "spacetrack", fetched_at)
                        for t in tles
                    ],
                )
            total += len(tles)
            print(f"  [{i}/{len(targets)}] {norad}: {len(tles)} TLEs")
    finally:
        client.close()
    print(f"done: {total} TLEs stored")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--sample", type=int, default=300,
                    help="random catalog objects beyond the watchlist")
    args = ap.parse_args()
    collect(args.days, args.sample)
