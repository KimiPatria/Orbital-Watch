"""Data ingest: CelesTrak GP groups (no auth) and the SATCAT reference
catalog. Every fetched TLE is appended to tle_history — the pipeline's own
operation builds the training corpus over time."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Callable

import httpx

from ..astro.tle import ParsedTLE, parse_tle_text
from ..core.config import settings
from ..core.db import tx

ProgressCb = Callable[[str], None]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_celestrak_group(group: str, client: httpx.Client) -> list[ParsedTLE]:
    resp = client.get(
        settings.celestrak_base,
        params={"GROUP": group, "FORMAT": "tle"},
    )
    resp.raise_for_status()
    if "No GP data found" in resp.text[:200]:
        return []
    return parse_tle_text(resp.text)


def ingest_catalog(progress: ProgressCb = lambda m: None) -> dict:
    """Fetch all configured groups, dedupe by NORAD id (newest epoch wins),
    replace tle_current, append tle_history."""
    fetched: dict[int, ParsedTLE] = {}
    counts: dict[str, int] = {}
    with httpx.Client(timeout=settings.http_timeout_s, follow_redirects=True) as client:
        for group in settings.celestrak_groups:
            progress(f"fetching celestrak group '{group}'")
            tles = fetch_celestrak_group(group, client)
            counts[group] = len(tles)
            for t in tles:
                cur = fetched.get(t.norad_id)
                if cur is None or t.epoch > cur.epoch:
                    fetched[t.norad_id] = t

    progress(f"storing {len(fetched)} objects")
    now = _now_iso()
    with tx() as conn:
        conn.execute("DELETE FROM tle_current")
        conn.executemany(
            "INSERT INTO tle_current (norad_id, name, epoch, line1, line2) VALUES (?,?,?,?,?)",
            [
                (t.norad_id, t.name, t.epoch.isoformat(), t.line1, t.line2)
                for t in fetched.values()
            ],
        )
        conn.executemany(
            "INSERT OR IGNORE INTO tle_history (norad_id, epoch, line1, line2, source, fetched_at)"
            " VALUES (?,?,?,?,?,?)",
            [
                (t.norad_id, t.epoch.isoformat(), t.line1, t.line2, "celestrak", now)
                for t in fetched.values()
            ],
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_ingest', ?)", (now,)
        )
    return {"objects": len(fetched), "groups": counts}


def _rcs_class(rcs: str) -> str:
    try:
        v = float(rcs)
    except (TypeError, ValueError):
        return ""
    if v < 0.1:
        return "SMALL"
    if v < 1.0:
        return "MEDIUM"
    return "LARGE"


def ingest_satcat(progress: ProgressCb = lambda m: None) -> int:
    """Fetch the SATCAT once and cache it — static reference data for
    briefing context (name, type, owner, launch date, RCS)."""
    progress("fetching SATCAT")
    with httpx.Client(timeout=settings.http_timeout_s, follow_redirects=True) as client:
        resp = client.get(settings.satcat_url)
        resp.raise_for_status()

    rows = []
    reader = csv.DictReader(io.StringIO(resp.text))
    for rec in reader:
        try:
            norad = int(rec["NORAD_CAT_ID"])
        except (KeyError, ValueError):
            continue
        rows.append(
            (
                norad,
                rec.get("OBJECT_NAME", ""),
                rec.get("OBJECT_ID", ""),
                rec.get("OBJECT_TYPE", ""),
                rec.get("OWNER", ""),
                rec.get("LAUNCH_DATE", ""),
                rec.get("DECAY_DATE", ""),
                _rcs_class(rec.get("RCS", "")),
                float(rec["PERIOD"]) if rec.get("PERIOD") else None,
                float(rec["INCLINATION"]) if rec.get("INCLINATION") else None,
                float(rec["APOGEE"]) if rec.get("APOGEE") else None,
                float(rec["PERIGEE"]) if rec.get("PERIGEE") else None,
            )
        )
    progress(f"storing {len(rows)} SATCAT rows")
    with tx() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO objects (norad_id, name, intl_des, object_type,"
            " country, launch_date, decay_date, rcs_size, period_min, inclination,"
            " apogee_km, perigee_km) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_satcat', ?)",
            (_now_iso(),),
        )
    return len(rows)
