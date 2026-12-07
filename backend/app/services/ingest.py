"""Data ingest: CelesTrak GP groups (no auth) and the SATCAT reference
catalog. Every fetched TLE is appended to tle_history — the pipeline's own
operation builds the training corpus over time."""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Callable

import httpx

from ..astro.tle import ParsedTLE, parse_omm_csv
from ..core.config import settings
from ..core.db import tx

ProgressCb = Callable[[str], None]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_celestrak_group(group: str, client: httpx.Client) -> list[ParsedTLE] | None:
    """One GP group as OMM CSV, converted to TLE text (astro.tle.omm_to_tle).

    Not FORMAT=tle: catalog numbers passed 99999 on 2026-07-11 and CelesTrak
    serves no TLE text for 6-digit objects, so a TLE query silently drops every
    object catalogued since (crew and cargo vehicles at both stations among
    them). CSV is CelesTrak's recommended format.

    Returns None when CelesTrak answers 403 "has not updated": since 2026-03-26
    a repeat download before the next 2-hourly update is refused that way, and
    it means "unchanged", not "empty". Any other non-200 raises: CelesTrak's
    policy is that automated clients stop at the first error (and it firewalls
    an IP after 50 errors in 2 h), so the caller must not carry on to the next
    group.
    """
    return _fetch_gp({"GROUP": group}, client)


def fetch_celestrak_object(norad_id: int, client: httpx.Client) -> list[ParsedTLE] | None:
    """One object by catalog number; same contract as fetch_celestrak_group."""
    return _fetch_gp({"CATNR": str(norad_id)}, client)


def _fetch_gp(query: dict, client: httpx.Client) -> list[ParsedTLE] | None:
    resp = client.get(settings.celestrak_base, params={**query, "FORMAT": "csv"})
    if resp.status_code == 403 and "has not updated" in resp.text[:500]:
        return None
    resp.raise_for_status()
    if "No GP data found" in resp.text[:200]:
        return []
    return parse_omm_csv(resp.text)


def _merge(fetched: dict[int, ParsedTLE], tles: list[ParsedTLE]) -> None:
    for t in tles:
        cur = fetched.get(t.norad_id)
        if cur is None or t.epoch > cur.epoch:
            fetched[t.norad_id] = t


def _current_ids() -> set[int]:
    with tx() as conn:
        return {r[0] for r in conn.execute("SELECT norad_id FROM tle_current")}


def _watchlist_ids() -> list[int]:
    with tx() as conn:
        return [r[0] for r in conn.execute("SELECT norad_id FROM watchlist ORDER BY norad_id")]


def ingest_catalog(progress: ProgressCb = lambda m: None) -> dict:
    """Fetch all configured groups, dedupe by NORAD id (newest epoch wins),
    upsert tle_current, append tle_history.

    tle_current is pruned of objects absent from this fetch only when every
    group was actually downloaded. A group CelesTrak reports as unchanged keeps
    its objects' current rows, since there is no way to tell which ones they are."""
    fetched: dict[int, ParsedTLE] = {}
    counts: dict[str, int | str] = {}
    with httpx.Client(timeout=settings.http_timeout_s, follow_redirects=True) as client:
        for group in settings.celestrak_groups:
            progress(f"fetching celestrak group '{group}'")
            tles = fetch_celestrak_group(group, client)
            if tles is None:
                counts[group] = "unchanged"
                progress(f"  '{group}' has not updated since the last download")
                continue
            counts[group] = len(tles)
            _merge(fetched, tles)

        # A watched asset must never drop out of screening because it left a
        # group: TERRA fell out of "active" in 2026 and was silently unscreened.
        # Groups CelesTrak reported unchanged may still hold it, so only ask
        # when every group was downloaded or the asset has no current row.
        held = _current_ids() if any(v == "unchanged" for v in counts.values()) else set()
        missing = [n for n in _watchlist_ids() if n not in fetched and n not in held]
        found = 0
        for norad in missing:
            progress(f"fetching watchlist object {norad} by catalog number")
            tles = fetch_celestrak_object(norad, client)
            if tles:
                _merge(fetched, tles)
                found += 1
            elif tles is None:
                counts["watchlist"] = "unchanged"
        if missing:
            counts.setdefault("watchlist", found)

    complete = all(v != "unchanged" for v in counts.values())
    progress(f"storing {len(fetched)} objects")
    now = _now_iso()
    with tx() as conn:
        if complete:
            conn.execute("DELETE FROM tle_current")
        conn.executemany(
            "INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2) VALUES (?,?,?,?,?)",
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
    return {"objects": len(fetched), "groups": counts, "pruned": complete,
            "six_digit": sum(1 for n in fetched if n > 99999)}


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
