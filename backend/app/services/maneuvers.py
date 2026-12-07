"""Burns found in an object's TLE history, and what they mean for a screening.

A screening propagates each object's TLE to the encounter. A burn after that TLE
makes the prediction wrong; one just before it is still mixed into the TLE's fit."""
from __future__ import annotations

from datetime import datetime, timezone

from ..astro.tle import parse_tle
from ..ml.maneuver_seq import load_detector
from . import encounter_view

WARN_SHARE = 0.8        # only alarms this reliable may question a screening
UNSETTLED_DAYS = 2.0   # a TLE this soon after a burn still fits tracking from before it

_cache: dict[tuple, dict | None] = {}


def _iso(day: float) -> str:
    return datetime.fromtimestamp(day * 86400.0, timezone.utc).isoformat(timespec="seconds")


def history(conn, norad: int) -> dict | None:
    """Detected burns over the stored TLE history, or None if it is too short."""
    head = conn.execute("SELECT COUNT(*) c, MAX(epoch) e FROM tle_history WHERE norad_id=?", (norad,)).fetchone()
    db = conn.execute("PRAGMA database_list").fetchone()["file"]
    key = (db, norad, head["c"], head["e"])
    if key not in _cache:
        tles = []
        for r in conn.execute("SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch", (norad,)):
            try:
                tles.append(parse_tle(r["line1"], r["line2"]))
            except Exception:  # noqa: BLE001 -- one unparseable TLE must not cost the history
                continue
        if len(_cache) > 500:
            _cache.clear()
        _cache[key] = load_detector().scan(tles)
    return _cache[key]


def payload(conn, norad: int) -> dict:
    """The object's burn timeline for the globe."""
    if load_detector() is None:
        return {"status": "no_model"}
    h = history(conn, norad)
    if h is None:
        return {"status": "short_history"}
    return {
        "status": "ok",
        "t": [_iso(t) for t in h["t"]],
        "margin": [None if m != m else round(float(m), 2) for m in h["margin"]],
        "burns": [{**b, "after": _iso(b["after"]), "by": _iso(b["by"])} for b in h["found"]],
    }


def for_event(conn, row) -> list[dict]:
    """Per object of a conjunction: did it burn after, or just before, the TLE
    its position was predicted from?"""
    asset, obj, source = encounter_view.screening_pair(conn, row)
    tca = datetime.fromisoformat(row["tca"])
    tca = (tca if tca.tzinfo else tca.replace(tzinfo=timezone.utc)).timestamp() / 86400.0
    out = []
    for role, tle in (("asset", asset), ("object", obj)):
        item: dict = {"role": role, "norad": row[f"{role}_norad"], "status": "unknown"}
        out.append(item)
        if tle is None or source != "screening" or load_detector() is None:
            continue
        kind = conn.execute("SELECT object_type FROM objects WHERE norad_id=?", (item["norad"],)).fetchone()
        if kind and kind["object_type"] in ("DEB", "R/B"):
            item["status"] = "quiet"   # no propulsion
            continue
        h = history(conn, item["norad"])
        if h is None:
            item["status"] = "short_history"
            continue
        used = tle.epoch.timestamp() / 86400.0
        item["status"] = "quiet"
        for b in h["found"]:
            if b["real_share"] < WARN_SHARE:
                continue
            if b["by"] > used and b["after"] < tca:
                item.update(status="burned_after", burn=_iso(b["by"]), real_share=b["real_share"])
                break
            if 0.0 <= used - b["by"] <= UNSETTLED_DAYS:
                item.update(status="unsettled", burn=_iso(b["by"]), real_share=b["real_share"])
    return out
