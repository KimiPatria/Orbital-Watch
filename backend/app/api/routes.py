"""REST surface consumed by the React frontend."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from .. import pipeline
from ..astro.propagate import ground_track, propagate_one, time_grid
from ..astro.frames import gmst_rad
from ..astro.tle import parse_tle
from ..core.config import settings
from ..core.db import get_conn, tx
from ..briefing.generator import generate_briefing
from ..ml.anomaly import ManeuverDetector
from ..ml.uncertainty import UncertaintyModel

router = APIRouter(prefix="/api")


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------- status ---

@router.get("/status")
def status() -> dict:
    conn = get_conn()
    meta = {r["key"]: r["value"] for r in conn.execute("SELECT * FROM meta")}
    catalog = conn.execute("SELECT COUNT(*) c FROM tle_current").fetchone()["c"]
    watch = conn.execute("SELECT COUNT(*) c FROM watchlist").fetchone()["c"]
    last_run = conn.execute(
        "SELECT * FROM screening_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    llm_today = conn.execute(
        "SELECT calls FROM llm_usage WHERE day=date('now')"
    ).fetchone()
    return {
        "last_ingest": meta.get("last_ingest"),
        "last_satcat": meta.get("last_satcat"),
        "catalog_size": catalog,
        "watchlist_size": watch,
        "pipeline_running": pipeline.is_running(),
        "last_screening": dict(last_run) if last_run else None,
        "llm": {
            "enabled": settings.llm_enabled,
            "model": settings.llm_model,
            "calls_today": llm_today["calls"] if llm_today else 0,
            "daily_cap": settings.llm_daily_cap,
        },
        "models": {
            "uncertainty": UncertaintyModel().provenance,
            "anomaly": ManeuverDetector().provenance,
        },
        "thresholds": {
            "screen_km": settings.screen_threshold_km,
            "pc_alert": settings.pc_alert_threshold,
            "miss_alert_km": settings.miss_alert_km,
            "horizon_days": settings.horizon_days,
        },
    }


# ------------------------------------------------------------- watchlist ---

class WatchlistAdd(BaseModel):
    norad_id: int
    label: str | None = None
    hbr_m: float | None = None


@router.get("/watchlist")
def watchlist() -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        """SELECT w.norad_id, w.label, w.hbr_m, w.added_at,
                  t.name, t.epoch AS tle_epoch,
                  o.object_type, o.country, o.launch_date,
                  o.perigee_km, o.apogee_km, o.inclination
           FROM watchlist w
           LEFT JOIN tle_current t ON t.norad_id = w.norad_id
           LEFT JOIN objects o ON o.norad_id = w.norad_id
           ORDER BY w.norad_id"""
    ).fetchall()
    out = []
    for r in rows:
        risk = conn.execute(
            """SELECT MAX(pc) AS max_pc, MIN(miss_km) AS min_miss, COUNT(*) AS events
               FROM conjunctions WHERE asset_norad=? AND tca > datetime('now')""",
            (r["norad_id"],),
        ).fetchone()
        spark = conn.execute(
            """SELECT date(tca) AS day, MAX(pc) AS max_pc, COUNT(*) AS events
               FROM conjunctions WHERE asset_norad=?
                 AND tca > datetime('now', '-14 days')
               GROUP BY date(tca) ORDER BY day""",
            (r["norad_id"],),
        ).fetchall()
        out.append({
            **dict(r),
            "upcoming_max_pc": risk["max_pc"],
            "upcoming_min_miss_km": risk["min_miss"],
            "upcoming_events": risk["events"],
            "pc_trend": [dict(s) for s in spark],
        })
    return out


@router.post("/watchlist")
def watchlist_add(item: WatchlistAdd) -> dict:
    with tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO watchlist (norad_id, label, hbr_m, added_at)"
            " VALUES (?,?,?,?)",
            (item.norad_id, item.label, item.hbr_m, _now().isoformat()),
        )
    return {"ok": True}


@router.delete("/watchlist/{norad_id}")
def watchlist_remove(norad_id: int) -> dict:
    with tx() as conn:
        conn.execute("DELETE FROM watchlist WHERE norad_id=?", (norad_id,))
    return {"ok": True}


# ----------------------------------------------------------- conjunctions ---

@router.get("/conjunctions")
def conjunctions(
    asset: int | None = None,
    upcoming: bool = True,
    min_pc: float | None = None,
    limit: int = Query(default=100, le=1000),
) -> list[dict]:
    conn = get_conn()
    q = """SELECT c.id, c.asset_norad, c.object_norad, c.tca, c.miss_km,
                  c.rel_speed_kms, c.pc, c.hbr_m, c.alerted, c.created_at,
                  a.name AS asset_name, o.name AS object_name,
                  o.object_type AS object_type
           FROM conjunctions c
           LEFT JOIN objects a ON a.norad_id = c.asset_norad
           LEFT JOIN objects o ON o.norad_id = c.object_norad
           WHERE 1=1"""
    args: list = []
    if asset is not None:
        q += " AND c.asset_norad=?"
        args.append(asset)
    if upcoming:
        q += " AND c.tca > datetime('now')"
    if min_pc is not None:
        q += " AND c.pc >= ?"
        args.append(min_pc)
    q += " ORDER BY c.pc DESC, c.miss_km ASC LIMIT ?"
    args.append(limit)
    return [dict(r) for r in conn.execute(q, args)]


@router.get("/conjunctions/{conj_id}")
def conjunction_detail(conj_id: int) -> dict:
    conn = get_conn()
    r = conn.execute("SELECT * FROM conjunctions WHERE id=?", (conj_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "conjunction not found")
    d = dict(r)
    d["geometry"] = json.loads(d["geometry"]) if d["geometry"] else None
    d["sigma_asset"] = json.loads(d["sigma_asset"]) if d["sigma_asset"] else None
    d["sigma_object"] = json.loads(d["sigma_object"]) if d["sigma_object"] else None
    for col, key in (("asset_norad", "asset"), ("object_norad", "object")):
        obj = conn.execute("SELECT * FROM objects WHERE norad_id=?", (d[col],)).fetchone()
        d[key] = dict(obj) if obj else {"norad_id": d[col]}
    briefing = conn.execute(
        "SELECT id, mode, model, created_at FROM briefings WHERE conjunction_id=?"
        " ORDER BY id DESC LIMIT 1", (conj_id,),
    ).fetchone()
    d["briefing"] = dict(briefing) if briefing else None
    return d


@router.post("/conjunctions/{conj_id}/briefing")
def force_briefing(conj_id: int) -> dict:
    result = generate_briefing(conj_id, force=True)
    if result is None:
        raise HTTPException(404, "conjunction not found")
    return result


# ---------------------------------------------------------------- objects ---

def _get_tle(conn, norad_id: int):
    r = conn.execute("SELECT * FROM tle_current WHERE norad_id=?", (norad_id,)).fetchone()
    if r is None:
        return None
    return parse_tle(r["line1"], r["line2"], r["name"] or "")


@router.get("/objects/{norad_id}")
def object_detail(norad_id: int) -> dict:
    conn = get_conn()
    obj = conn.execute("SELECT * FROM objects WHERE norad_id=?", (norad_id,)).fetchone()
    tle_row = conn.execute("SELECT * FROM tle_current WHERE norad_id=?", (norad_id,)).fetchone()
    if obj is None and tle_row is None:
        raise HTTPException(404, "object not known")
    d: dict = {"norad_id": norad_id, "satcat": dict(obj) if obj else None}
    if tle_row:
        tle = parse_tle(tle_row["line1"], tle_row["line2"], tle_row["name"] or "")
        umodel = UncertaintyModel()
        age = (_now() - tle.epoch).total_seconds() / 86400.0
        d["tle"] = {
            "epoch": tle.epoch.isoformat(),
            "age_days": age,
            "perigee_alt_km": tle.perigee_alt_km,
            "apogee_alt_km": tle.apogee_alt_km,
            "incl_deg": tle.incl_deg,
            "ecc": tle.ecc,
            "mean_motion_rev_day": tle.mean_motion_rev_day,
            "bstar": tle.bstar,
        }
        d["sigma_now_km"] = umodel.sigma_for_tle(tle, _now()).tolist()
        d["uncertainty_curve"] = umodel.growth_curve(tle)
        d["uncertainty_provenance"] = umodel.provenance
    anomalies = conn.execute(
        "SELECT epoch, prev_epoch, score, kind, features FROM anomalies"
        " WHERE norad_id=? ORDER BY epoch DESC LIMIT 20", (norad_id,),
    ).fetchall()
    d["anomalies"] = [
        {**dict(a), "features": json.loads(a["features"]) if a["features"] else None}
        for a in anomalies
    ]
    hist = conn.execute(
        "SELECT COUNT(*) c, MIN(epoch) lo, MAX(epoch) hi FROM tle_history WHERE norad_id=?",
        (norad_id,),
    ).fetchone()
    d["tle_history"] = {"count": hist["c"], "first": hist["lo"], "last": hist["hi"]}
    return d


@router.get("/objects/{norad_id}/groundtrack")
def object_groundtrack(norad_id: int, minutes: float = 100.0, step_s: float = 30.0) -> list[dict]:
    conn = get_conn()
    tle = _get_tle(conn, norad_id)
    if tle is None:
        raise HTTPException(404, "no current TLE for object")
    return ground_track(tle.satrec, _now(), minutes, step_s)


# ----------------------------------------------------------------- orbits ---

@router.get("/orbits")
def orbits(
    ids: str = Query(description="comma-separated NORAD ids"),
    minutes: float = 100.0,
    step_s: float = 60.0,
) -> dict:
    """TEME position tracks for the 3D view, plus GMST so the client can
    spin the Earth correctly under the (quasi-inertial) tracks."""
    conn = get_conn()
    start = _now()
    jd, fr, dts = time_grid(start, minutes * 60.0, step_s)
    tracks = []
    for raw in ids.split(","):
        try:
            norad = int(raw.strip())
        except ValueError:
            continue
        tle = _get_tle(conn, norad)
        if tle is None:
            continue
        e, r, _ = propagate_one(tle.satrec, jd, fr)
        pts = [
            [round(float(x), 3) for x in r[i]]
            for i in range(len(dts)) if e[i] == 0
        ]
        tracks.append({
            "norad_id": norad,
            "name": tle.name,
            "points_teme_km": pts,
        })
    return {
        "t0": start.isoformat(),
        "step_s": step_s,
        "gmst_rad_t0": gmst_rad(start),
        "tracks": tracks,
    }


_catalog_cache: dict = {"at": 0.0, "data": None}
_catalog_cache_lock = threading.Lock()


@router.get("/catalog/positions")
def catalog_positions(limit: int = Query(default=4000, le=20000)) -> dict:
    """Instantaneous TEME positions for (a subsample of) the whole catalog —
    the debris point cloud in the 3D view. Cached for 60 s."""
    with _catalog_cache_lock:
        if _catalog_cache["data"] is not None and time.time() - _catalog_cache["at"] < 60:
            return _catalog_cache["data"]

        conn = get_conn()
        rows = conn.execute(
            "SELECT norad_id, name, line1, line2 FROM tle_current"
        ).fetchall()
        stride = max(1, len(rows) // limit)
        now = _now()
        jd, fr, _ = time_grid(now, 0.0, 60.0)
        watch_ids = {r["norad_id"] for r in conn.execute("SELECT norad_id FROM watchlist")}
        points = []
        for row in rows[::stride]:
            try:
                tle = parse_tle(row["line1"], row["line2"])
            except Exception:
                continue
            e, r, _v = tle.satrec.sgp4(float(jd[0]), float(fr[0]))
            if e != 0:
                continue
            points.append({
                "norad_id": row["norad_id"],
                "name": row["name"],
                "r": [round(float(x), 1) for x in r],
                "watched": row["norad_id"] in watch_ids,
            })
        data = {
            "t": now.isoformat(),
            "gmst_rad": gmst_rad(now),
            "count": len(points),
            "points": points,
        }
        _catalog_cache.update(at=time.time(), data=data)
        return data


# -------------------------------------------------------------- anomalies ---

@router.get("/anomalies")
def anomalies(norad: int | None = None, limit: int = Query(default=100, le=1000)) -> list[dict]:
    conn = get_conn()
    q = """SELECT an.*, o.name FROM anomalies an
           LEFT JOIN objects o ON o.norad_id = an.norad_id WHERE 1=1"""
    args: list = []
    if norad is not None:
        q += " AND an.norad_id=?"
        args.append(norad)
    q += " ORDER BY an.epoch DESC LIMIT ?"
    args.append(limit)
    out = []
    for r in conn.execute(q, args):
        d = dict(r)
        d["features"] = json.loads(d["features"]) if d["features"] else None
        out.append(d)
    return out


# -------------------------------------------------------------- briefings ---

@router.get("/briefings")
def briefings(limit: int = Query(default=50, le=500)) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        """SELECT b.id, b.conjunction_id, b.created_at, b.mode, b.model,
                  c.asset_norad, c.object_norad, c.tca, c.miss_km, c.pc,
                  a.name AS asset_name, o.name AS object_name
           FROM briefings b
           JOIN conjunctions c ON c.id = b.conjunction_id
           LEFT JOIN objects a ON a.norad_id = c.asset_norad
           LEFT JOIN objects o ON o.norad_id = c.object_norad
           ORDER BY b.id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


@router.get("/briefings/{briefing_id}")
def briefing_detail(briefing_id: int) -> dict:
    conn = get_conn()
    r = conn.execute("SELECT * FROM briefings WHERE id=?", (briefing_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "briefing not found")
    return dict(r)


# ------------------------------------------------------------ ML explorer ---

@router.get("/uncertainty/model")
def uncertainty_model() -> dict:
    """Artifact metadata + growth curves for representative orbit regimes —
    powers the model-explorer view."""
    umodel = UncertaintyModel()
    regimes = [
        {"name": "ISS-like (420 km)", "perigee_alt_km": 420.0, "ecc": 0.0005, "bstar": 3e-4},
        {"name": "Sun-sync (700 km)", "perigee_alt_km": 700.0, "ecc": 0.001, "bstar": 5e-5},
        {"name": "High LEO (1200 km)", "perigee_alt_km": 1200.0, "ecc": 0.002, "bstar": 1e-5},
        {"name": "GEO", "perigee_alt_km": 35780.0, "ecc": 0.0002, "bstar": 1e-8},
    ]
    ages = np.linspace(0, 10, 60)
    curves = []
    for reg in regimes:
        pts = []
        for a in ages:
            s = umodel.sigma_rsw_km(float(a), reg["perigee_alt_km"], reg["ecc"], reg["bstar"])
            pts.append({
                "age_days": round(float(a), 3),
                "sigma_r_km": round(float(s[0]), 4),
                "sigma_s_km": round(float(s[1]), 4),
                "sigma_w_km": round(float(s[2]), 4),
            })
        curves.append({"regime": reg["name"], "points": pts})
    return {"provenance": umodel.provenance, "curves": curves}


# ---------------------------------------------------------------- pipeline ---

class PipelineRun(BaseModel):
    stages: list[str] | None = None


@router.post("/pipeline/run")
def pipeline_run(body: PipelineRun) -> dict:
    if pipeline.is_running():
        raise HTTPException(409, "pipeline already running")
    thread = threading.Thread(
        target=pipeline.run_pipeline, args=(body.stages,), daemon=True
    )
    thread.start()
    return {"started": True, "stages": body.stages or "default"}
