"""Pipeline orchestration + CLI.

Stages are deterministic and idempotent; each publishes progress on the
event bus so the UI can watch. Run from backend/:

    python -m app.pipeline seed        # default watchlist
    python -m app.pipeline ingest      # TLE catalog from CelesTrak
    python -m app.pipeline satcat      # reference catalog (once / rarely)
    python -m app.pipeline screen      # conjunction screening
    python -m app.pipeline anomalies   # maneuver detector over history
    python -m app.pipeline briefings   # threshold-gated briefings
    python -m app.pipeline spaceweather # F10.7 / Ap (cached, skipped if fresh)
    python -m app.pipeline campaigns   # drag-avoidance plans for steerable assets
    python -m app.pipeline all
"""
from __future__ import annotations

import sys
import threading
from datetime import datetime, timedelta, timezone

from .briefing.generator import run_briefings
from .campaign.planner import run_campaigns
from .core import events
from .core.db import get_conn, tx
from .services.anomaly_scan import run_anomaly_scan
from .services.ingest import ingest_catalog, ingest_satcat
from .services.screening import run_screening
from .services.spaceweather import ingest_space_weather

# NORAD IDs for the default watchlist: ISS + a set of flagship EO/science
# satellites sitting in the crowded 500-800 km band, plus two real 3U
# CubeSats that carry vehicle properties in vehicles.json and are therefore
# the only assets differential-drag campaigns can be planned for. Everything
# else here is either too massive to steer with drag or has thrusters.
DEFAULT_WATCHLIST = [
    (25544, "ISS (ZARYA)"),
    (20580, "HUBBLE SPACE TELESCOPE"),
    (25994, "TERRA"),
    (27424, "AQUA"),
    (39084, "LANDSAT 8"),
    (49260, "LANDSAT 9"),
    (43013, "NOAA-20 (JPSS-1)"),
    (40697, "SENTINEL-2A"),
    (66725, "FLOCK 4H-22"),
    (62678, "FLOCK 4G-15"),
]

_run_lock = threading.Lock()


def is_running() -> bool:
    return _run_lock.locked()


def seed_watchlist() -> int:
    now = datetime.now(timezone.utc).isoformat()
    with tx() as conn:
        for norad, label in DEFAULT_WATCHLIST:
            conn.execute(
                "INSERT OR IGNORE INTO watchlist (norad_id, label, added_at) VALUES (?,?,?)",
                (norad, label, now),
            )
    return len(DEFAULT_WATCHLIST)


def _satcat_stale() -> bool:
    conn = get_conn()
    row = conn.execute("SELECT value FROM meta WHERE key='last_satcat'").fetchone()
    if row is None:
        return True
    last = datetime.fromisoformat(row["value"])
    return datetime.now(timezone.utc) - last > timedelta(days=7)


def run_stage(stage: str) -> dict:
    pub = lambda msg, **kw: events.publish(stage, msg, **kw)  # noqa: E731
    if stage == "seed":
        n = seed_watchlist()
        pub(f"watchlist seeded ({n} assets)")
        return {"seeded": n}
    if stage == "ingest":
        result = ingest_catalog(progress=lambda m: pub(m))
        pub(f"ingest done: {result['objects']} objects", result=result)
        return result
    if stage == "satcat":
        n = ingest_satcat(progress=lambda m: pub(m))
        pub(f"satcat cached: {n} rows")
        return {"rows": n}
    if stage == "screen":
        result = run_screening(progress=lambda m: pub(m))
        pub(f"screening done: {result['events']} events", result=result)
        return result
    if stage == "anomalies":
        result = run_anomaly_scan(progress=lambda m: pub(m))
        pub(f"anomaly scan done: {result['flagged']} flagged", result=result)
        return result
    if stage == "briefings":
        result = run_briefings(progress=lambda m: pub(m))
        pub(f"briefings done: {result['generated']} generated", result=result)
        return result
    if stage == "spaceweather":
        result = ingest_space_weather(progress=lambda m: pub(m))
        pub(f"space weather: {result['rows']} days cached", result=result)
        return result
    if stage == "campaigns":
        result = run_campaigns(progress=lambda m: pub(m))
        pub(f"campaigns done: {result['certified']} certified, "
            f"{result['infeasible']} infeasible", result=result)
        return result
    raise ValueError(f"unknown stage: {stage}")


def run_pipeline(stages: list[str] | None = None) -> dict:
    """Run stages in order under the global lock (one pipeline at a time)."""
    if stages is None:
        stages = ["seed", "ingest"]
        if _satcat_stale():
            stages.append("satcat")
        # spaceweather before screening so campaign planning has current
        # flux; it self-skips when the cached copy is still fresh.
        stages += ["spaceweather", "screen", "anomalies", "briefings", "campaigns"]

    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("pipeline already running")
    results: dict = {}
    try:
        for stage in stages:
            try:
                results[stage] = run_stage(stage)
            except Exception as exc:
                events.publish(stage, f"FAILED: {exc}", error=True)
                results[stage] = {"error": repr(exc)}
                if stage in ("ingest",):  # later stages need fresh TLEs
                    break
        events.publish("idle", "pipeline finished", results={
            k: v for k, v in results.items()
        })
        return results
    finally:
        _run_lock.release()


def main() -> None:
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "all":
        results = run_pipeline()
    else:
        results = {arg: run_stage(arg)}
    for stage, res in results.items():
        print(f"[{stage}] {res}")


if __name__ == "__main__":
    main()
