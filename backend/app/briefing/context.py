"""Deterministic context assembly for briefings.

Everything the LLM needs is fetched from the local database — SATCAT rows
cached at ingest, conjunction history, anomaly flags. No network calls,
no tool use: by the time the model runs, its only job is prose."""
from __future__ import annotations

import json

from ..core.config import settings
from ..core.db import get_conn


def _object_info(conn, norad: int) -> dict:
    row = conn.execute("SELECT * FROM objects WHERE norad_id=?", (norad,)).fetchone()
    if not row:
        return {"norad_id": norad, "name": f"OBJECT {norad}", "object_type": "UNK"}
    return {
        "norad_id": norad,
        "name": row["name"],
        "intl_des": row["intl_des"],
        "object_type": row["object_type"],
        "country": row["country"],
        "launch_date": row["launch_date"],
        "rcs_size": row["rcs_size"],
        "period_min": row["period_min"],
        "inclination": row["inclination"],
        "apogee_km": row["apogee_km"],
        "perigee_km": row["perigee_km"],
    }


def _risk_trend(conn, asset_norad: int, days: int = 14) -> list[dict]:
    rows = conn.execute(
        """SELECT date(tca) AS day, MAX(pc) AS max_pc, MIN(miss_km) AS min_miss,
                  COUNT(*) AS events
           FROM conjunctions WHERE asset_norad=?
             AND tca > datetime('now', ?)
           GROUP BY date(tca) ORDER BY day""",
        (asset_norad, f"-{days} days"),
    ).fetchall()
    return [dict(r) for r in rows]


def _recent_anomalies(conn, norad: int, days: int = 30) -> list[dict]:
    rows = conn.execute(
        """SELECT epoch, score, kind FROM anomalies
           WHERE norad_id=? AND detected_at > datetime('now', ?)
           ORDER BY epoch DESC LIMIT 5""",
        (norad, f"-{days} days"),
    ).fetchall()
    return [dict(r) for r in rows]


def build_context(conjunction_id: int) -> dict | None:
    """Structured context bundle for one flagged conjunction."""
    conn = get_conn()
    ev = conn.execute("SELECT * FROM conjunctions WHERE id=?", (conjunction_id,)).fetchone()
    if ev is None:
        return None
    geometry = json.loads(ev["geometry"]) if ev["geometry"] else {}
    watch = conn.execute(
        "SELECT label, hbr_m FROM watchlist WHERE norad_id=?", (ev["asset_norad"],)
    ).fetchone()
    return {
        "event": {
            "id": ev["id"],
            "tca": ev["tca"],
            "miss_km": ev["miss_km"],
            "rel_speed_kms": ev["rel_speed_kms"],
            "pc": ev["pc"],
            "hbr_m": ev["hbr_m"],
            "sigma_asset_km": json.loads(ev["sigma_asset"]) if ev["sigma_asset"] else None,
            "sigma_object_km": json.loads(ev["sigma_object"]) if ev["sigma_object"] else None,
            "asset_tle_age_days": geometry.get("asset_tle_age_days"),
            "object_tle_age_days": geometry.get("object_tle_age_days"),
            "rel_r_rsw_km": geometry.get("rel_r_rsw_km"),
            "uncertainty_provenance": geometry.get("uncertainty_provenance"),
        },
        "asset": {
            **_object_info(conn, ev["asset_norad"]),
            "watchlist_label": watch["label"] if watch else None,
        },
        "secondary": _object_info(conn, ev["object_norad"]),
        "asset_risk_trend_14d": _risk_trend(conn, ev["asset_norad"]),
        "secondary_recent_anomalies": _recent_anomalies(conn, ev["object_norad"]),
        "thresholds": {
            "pc_alert": settings.pc_alert_threshold,
            "miss_alert_km": settings.miss_alert_km,
            "screen_threshold_km": settings.screen_threshold_km,
        },
    }
