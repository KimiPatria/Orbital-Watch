"""Populate the TLE history store used for training.

Two sources:
1. The pipeline itself — every ingest appends to tle_history, so simply
   running the daily pipeline builds a training corpus over time for free.
2. Space-Track gp_history (free account) — deeper history on demand:

       python training/collect_history.py --days 90 --sample 200

Space-Track's usage policy is explicit that gp_history is for *one-time*
per-object backfills, not repeated re-downloads: "once you download an
object's history, you need to store it on your own servers, not download
it again" (see their /documentation#api-basicSpaceDataGpHistory page).
This script honors that:

- **Incremental, not repeated.** Before fetching, each target's newest
  already-stored Space-Track epoch is read from tle_history. An object
  fetched within COOLDOWN_HOURS is skipped outright; otherwise only the
  gap since its last stored epoch (plus a small overlap) is requested,
  never a full re-pull of the whole window.
- **Batched, not one-request-per-object.** gp_history's NORAD_CAT_ID
  predicate accepts a comma-delimited id list, so up to CHUNK_SIZE objects
  share one request (falling back to per-object requests only if a batch
  itself fails — e.g. an unexpectedly long URL).
- **Persisted across CI runs.** .github/workflows/train.yml caches
  data/ocw.sqlite3 (the store this script writes to) between runs, so the
  incremental logic above actually has state to compare against instead
  of starting cold — and therefore genuinely fetching-once — every time.
"""
from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta, timezone

import _common  # noqa: F401  (sys.path bootstrap)

from app.astro.tle import parse_tle_text
from app.core.db import get_conn, tx
from app.services.spacetrack import SpaceTrackClient

CHUNK_SIZE = 50       # objects per batched gp_history request
COOLDOWN_HOURS = 20.0  # skip an object already fetched this recently
OVERLAP_DAYS = 2.0    # re-pull a small overlap past the last stored epoch


def _targets(conn, sample: int) -> list[int]:
    watch = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM watchlist")]
    catalog = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM tle_current")]
    pool = [n for n in catalog if n not in set(watch)]
    random.seed(42)  # stable sample so the corpus accumulates, not churns
    return sorted(set(watch) | set(random.sample(pool, min(sample, len(pool)))))


def _last_spacetrack_epoch(conn, norad_id: int) -> datetime | None:
    row = conn.execute(
        "SELECT MAX(epoch) e FROM tle_history WHERE norad_id=? AND source='spacetrack'",
        (norad_id,),
    ).fetchone()
    return datetime.fromisoformat(row["e"]) if row and row["e"] else None


def _partition(
    conn, targets: list[int], days: int, now: datetime, cooldown_hours: float,
) -> tuple[list[tuple[int, datetime]], int]:
    """Split targets into (norad_id, fetch_start) pairs still due, plus a
    count of objects skipped as already fresh. Pure/offline — no network."""
    cooldown = timedelta(hours=cooldown_hours)
    due: list[tuple[int, datetime]] = []
    skipped = 0
    for norad in targets:
        last = _last_spacetrack_epoch(conn, norad)
        if last is not None and now - last < cooldown:
            skipped += 1
            continue
        start = (last - timedelta(days=OVERLAP_DAYS)) if last else (now - timedelta(days=days))
        due.append((norad, start))
    return due, skipped


def collect(days: int, sample: int, cooldown_hours: float = COOLDOWN_HOURS) -> None:
    conn = get_conn()
    targets = _targets(conn, sample)
    now = datetime.now(timezone.utc)
    due, skipped = _partition(conn, targets, days, now, cooldown_hours)

    print(f"{len(targets)} targets: {skipped} skipped (fetched within {cooldown_hours:.0f}h), "
          f"{len(due)} due for fetch")
    if not due:
        print("nothing to fetch — every target is already fresh")
        return

    client = SpaceTrackClient()
    end_s = now.date().isoformat()
    fetched_at = now.isoformat()
    total_tles = 0
    total_requests = 0
    n_chunks = (len(due) + CHUNK_SIZE - 1) // CHUNK_SIZE
    try:
        for c_idx in range(0, len(due), CHUNK_SIZE):
            chunk = due[c_idx : c_idx + CHUNK_SIZE]
            ids = [n for n, _ in chunk]
            start_s = min(s for _, s in chunk).date().isoformat()
            label = f"batch {c_idx // CHUNK_SIZE + 1}/{n_chunks}"
            try:
                text = client.gp_history_tle_batch(ids, start_s, end_s)
                total_requests += 1
                stored = _store(conn, parse_tle_text(text), set(ids), fetched_at)
                total_tles += stored
                print(f"  {label}: {len(chunk)} objects -> {stored} TLEs (1 request)")
            except Exception as exc:
                # Batched predicate rejected or the URL was too long for this
                # chunk size — fall back to one request per object rather
                # than losing the whole chunk.
                print(f"  {label}: batch failed ({exc}); falling back per-object")
                for norad, start in chunk:
                    try:
                        text = client.gp_history_tle(norad, start.date().isoformat(), end_s)
                        total_requests += 1
                        stored = _store(conn, parse_tle_text(text), {norad}, fetched_at)
                        total_tles += stored
                    except Exception as exc2:
                        print(f"    {norad}: FAILED ({exc2})")
    finally:
        client.close()
    print(f"done: {total_requests} requests, {total_tles} TLEs stored, "
          f"{skipped} objects skipped as already fresh")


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
    ap.add_argument("--days", type=int, default=90,
                     help="backfill window for objects with no prior Space-Track data")
    ap.add_argument("--sample", type=int, default=200,
                     help="random catalog objects beyond the watchlist")
    ap.add_argument("--cooldown-hours", type=float, default=COOLDOWN_HOURS,
                     help="skip objects fetched more recently than this")
    args = ap.parse_args()
    collect(args.days, args.sample, args.cooldown_hours)
