"""Apply the frozen maneuver detector to accumulated TLE history.
Scans watchlist assets plus any object that recently appeared as a
conjunction secondary — a maneuvering secondary invalidates a screening."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

import json

from ..astro.tle import parse_tle
from ..core.db import get_conn, tx
from ..ml.anomaly import ManeuverDetector

ProgressCb = Callable[[str], None]

HISTORY_DEPTH = 60  # most recent TLEs per object to scan


def _targets(conn) -> list[int]:
    watch = [r["norad_id"] for r in conn.execute("SELECT norad_id FROM watchlist")]
    secondaries = [
        r["object_norad"]
        for r in conn.execute(
            "SELECT DISTINCT object_norad FROM conjunctions"
            " WHERE created_at > datetime('now', '-14 days')"
        )
    ]
    return sorted(set(watch) | set(secondaries))


def run_anomaly_scan(progress: ProgressCb = lambda m: None) -> dict:
    conn = get_conn()
    detector = ManeuverDetector()
    targets = _targets(conn)
    progress(f"anomaly scan over {len(targets)} objects")

    now = datetime.now(timezone.utc).isoformat()
    flagged = 0
    scored_pairs = 0
    for norad in targets:
        rows = conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE norad_id=?"
            " ORDER BY epoch DESC LIMIT ?",
            (norad, HISTORY_DEPTH),
        ).fetchall()
        if len(rows) < 2:
            continue
        tles = []
        for r in reversed(rows):  # chronological
            try:
                tles.append(parse_tle(r["line1"], r["line2"]))
            except Exception:
                continue
        results = detector.scan_series(tles)
        scored_pairs += len(results)
        hits = [r for r in results if r["flag"]]
        if not hits:
            continue
        with tx() as c:
            for h in hits:
                c.execute(
                    "INSERT OR IGNORE INTO anomalies"
                    " (norad_id, epoch, prev_epoch, score, kind, features, detected_at)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (norad, h["epoch"], h["prev_epoch"], h["score"], h["kind"],
                     json.dumps(h["z"]), now),
                )
        flagged += len(hits)

    return {"targets": len(targets), "pairs_scored": scored_pairs, "flagged": flagged,
            "detector": detector.provenance}
