"""Space weather ingest: daily F10.7 solar flux and Ap geomagnetic index
from CelesTrak, covering observed history *and* their 45-day forecast.

Same free-tier discipline as the TLE ingest: one unauthenticated GET of a
single file, cached in SQLite, and skipped entirely when the local copy is
fresh (`space_weather_max_age_h`). CelesTrak serves this file to everyone;
re-pulling it on every planning request would be rude and pointless.

Two consumers by design, which is why this lands in its own table rather
than inside the planner:

1. The atmosphere model behind differential-drag campaign planning, which
   needs *forecast* flux over the campaign window.
2. Drag-error features for the uncertainty model (on the roadmap): the
   along-track error the model currently fits from TLE age alone is
   substantially driven by unmodeled density variation, which is exactly
   what these columns carry.

The `data_type` column is the provenance marker and is never dropped:
OBS/INT are measured, PRD is CelesTrak's 45-day daily forecast, PRM is
their long-range monthly prediction. A campaign planned against PRD days
carries more displacement uncertainty than one planned against OBS days,
and the planner charges for that difference.
"""
from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone
from typing import Callable

import httpx

from ..astro import atmosphere
from ..core.config import settings
from ..core.db import get_conn, tx

ProgressCb = Callable[[str], None]

# Measured, as opposed to forecast. Used to tag campaign provenance.
OBSERVED_TYPES = ("OBS", "INT")


def _f(rec: dict, key: str) -> float | None:
    raw = (rec.get(key) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _last_fetch(conn) -> datetime | None:
    row = conn.execute("SELECT value FROM meta WHERE key='last_space_weather'").fetchone()
    if row is None:
        return None
    try:
        return datetime.fromisoformat(row["value"])
    except ValueError:
        return None


def is_fresh(conn=None) -> bool:
    last = _last_fetch(conn or get_conn())
    if last is None:
        return False
    age_h = (datetime.now(timezone.utc) - last).total_seconds() / 3600.0
    return age_h < settings.space_weather_max_age_h


def ingest_space_weather(progress: ProgressCb = lambda m: None, force: bool = False) -> dict:
    """Fetch and cache the daily space weather series."""
    conn = get_conn()
    if not force and is_fresh(conn):
        n = conn.execute("SELECT COUNT(*) c FROM space_weather").fetchone()["c"]
        progress("space weather cache is fresh — skipping fetch")
        return {"rows": n, "fetched": False}

    progress("fetching CelesTrak space weather")
    with httpx.Client(timeout=settings.http_timeout_s, follow_redirects=True) as client:
        resp = client.get(settings.space_weather_url)
        resp.raise_for_status()

    now = datetime.now(timezone.utc).isoformat()
    rows = []
    for rec in csv.DictReader(io.StringIO(resp.text)):
        day = (rec.get("DATE") or "").strip()
        if not day:
            continue
        kp_sum = _f(rec, "KP_SUM")
        rows.append((
            day,
            _f(rec, "F10.7_OBS"),
            _f(rec, "F10.7_ADJ"),
            _f(rec, "F10.7_OBS_CENTER81"),
            _f(rec, "AP_AVG"),
            # CelesTrak stores Kp scaled by 10; normalise so the column
            # means what its name says.
            kp_sum / 10.0 if kp_sum is not None else None,
            (rec.get("F10.7_DATA_TYPE") or "").strip(),
            now,
        ))

    with tx() as c:
        c.executemany(
            "INSERT OR REPLACE INTO space_weather (day, f107_obs, f107_adj,"
            " f107_c81, ap_avg, kp_sum, data_type, fetched_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            rows,
        )
        c.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_space_weather', ?)",
            (now,),
        )
    observed = sum(1 for r in rows if r[6] in OBSERVED_TYPES)
    progress(f"cached {len(rows)} space weather days ({observed} observed)")
    return {"rows": len(rows), "observed": observed,
            "forecast": len(rows) - observed, "fetched": True}


# ------------------------------------------------------------- lookup ---

def conditions_for(day: date, conn=None) -> dict | None:
    """Space weather for one UTC day, or None if not cached.

    Falls back to the nearest earlier day when the exact date is missing
    (the long-range PRM rows are monthly, not daily).
    """
    conn = conn or get_conn()
    row = conn.execute(
        "SELECT * FROM space_weather WHERE day <= ? ORDER BY day DESC LIMIT 1",
        (day.isoformat(),),
    ).fetchone()
    if row is None:
        return None
    f107 = row["f107_obs"] or row["f107_adj"]
    if f107 is None:
        return None
    return {
        "day": row["day"],
        "f107": f107,
        "f107_81": row["f107_c81"] or f107,
        "ap": row["ap_avg"] if row["ap_avg"] is not None else atmosphere.REFERENCE_AP,
        "data_type": row["data_type"],
        "observed": row["data_type"] in OBSERVED_TYPES,
        "exact": row["day"] == day.isoformat(),
    }


def default_conditions() -> dict:
    """What to use when nothing is cached. Flagged so callers can say so
    rather than silently planning against invented weather."""
    return {
        "day": None,
        "f107": atmosphere.REFERENCE_F107,
        "f107_81": atmosphere.REFERENCE_F107,
        "ap": atmosphere.REFERENCE_AP,
        "data_type": "DEFAULT",
        "observed": False,
        "exact": False,
    }


def window_conditions(start: datetime, end: datetime, conn=None) -> list[dict]:
    """Daily space weather across a campaign window, one entry per UTC day.

    Returns the model defaults (tagged data_type='DEFAULT') when nothing is
    cached, so planning still works offline — but the tag travels with the
    result and shows up in the API response and the UI.
    """
    conn = conn or get_conn()
    out = []
    day = start.date()
    while day <= end.date():
        out.append(conditions_for(day, conn) or default_conditions())
        day += timedelta(days=1)
    return out


def coverage(conn=None) -> dict:
    """Summary for the status endpoint."""
    conn = conn or get_conn()
    row = conn.execute(
        "SELECT COUNT(*) c, MIN(day) lo, MAX(day) hi, MAX(fetched_at) at"
        " FROM space_weather"
    ).fetchone()
    obs = conn.execute(
        "SELECT MAX(day) hi FROM space_weather WHERE data_type IN ('OBS','INT')"
    ).fetchone()
    latest = conditions_for(datetime.now(timezone.utc).date(), conn)
    return {
        "days": row["c"],
        "first": row["lo"],
        "last": row["hi"],
        "last_observed": obs["hi"],
        "fetched_at": row["at"],
        "today": latest,
    }
