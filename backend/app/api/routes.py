"""REST surface consumed by the React frontend."""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from .. import pipeline
from ..astro.propagate import ground_track, propagate_one, time_grid
from ..astro.frames import gmst_rad
from ..astro.tle import parse_tle
from ..campaign import contract, planner
from ..campaign import vehicles as campaign_vehicles
from ..core.config import settings
from ..core.db import get_conn, tx
from ..briefing.generator import generate_briefing
from ..ml.anomaly import ManeuverDetector
from ..ml.uncertainty import UncertaintyModel
from ..services import replay as replay_svc
from ..services import spaceweather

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
        "campaigns": {
            "steerable_assets": campaign_vehicles.steerable_ids(),
            "planning": planner.is_running(),
            "certified": conn.execute(
                "SELECT COUNT(*) c FROM campaigns WHERE status='certified'"
            ).fetchone()["c"],
            "margin_sigma": settings.campaign_margin_sigma,
            "space_weather": spaceweather.coverage(conn),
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
                  c.rel_speed_kms, c.pc, c.pc_lo, c.pc_hi,
                  c.hbr_m, c.alerted, c.created_at,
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


@router.get("/conjunctions/{conj_id}/encounter")
def conjunction_encounter(conj_id: int) -> dict:
    """TCA-centered TEME tracks for both objects of a conjunction — powers the
    3D encounter inspector. Two resolutions from the same TLEs: one full orbit
    per object for the geometry lines, plus a dense TCA±3 min window sampled at
    0.5 s. The dense grid matters: at ~7.6 km/s a 60 s step moves an object
    ~450 km per sample, far coarser than a km-scale miss distance.

    Tracks are re-propagated from *current* TLEs, so positions at TCA can
    drift slightly from the stored screening geometry if a fresher TLE has
    arrived since — the frontend says so rather than hiding it."""
    conn = get_conn()
    row = conn.execute("SELECT * FROM conjunctions WHERE id=?", (conj_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "conjunction not found")
    tca = datetime.fromisoformat(row["tca"])
    if tca.tzinfo is None:
        tca = tca.replace(tzinfo=timezone.utc)

    pair = []
    for role, col in (("asset", "asset_norad"), ("object", "object_norad")):
        tle = _get_tle(conn, row[col])
        if tle is None:
            raise HTTPException(404, f"no current TLE for {role} {row[col]}")
        pair.append((role, row[col], tle))

    fine_half_s = 180.0
    fine_step_s = 0.5
    fine_start = tca - timedelta(seconds=fine_half_s)
    jd_f, fr_f, dts_f = time_grid(fine_start, 2 * fine_half_s, fine_step_s)

    coarse_tracks = []
    fine_raw = []
    for role, norad, tle in pair:
        # one full revolution centered on TCA (capped for near-GEO periods),
        # ~240 segments regardless of period
        period_min = min(1440.0 / tle.mean_motion_rev_day, 1500.0)
        span_s = period_min * 60.0
        jd_c, fr_c, dts_c = time_grid(tca - timedelta(seconds=span_s / 2), span_s, span_s / 240.0)
        e, r, _ = propagate_one(tle.satrec, jd_c, fr_c)
        coarse_tracks.append({
            "role": role,
            "norad_id": norad,
            "name": tle.name,
            "period_min": round(period_min, 2),
            "points_teme_km": [
                [round(float(x), 3) for x in r[i]]
                for i in range(len(dts_c)) if e[i] == 0
            ],
        })
        e_f, r_f, _ = propagate_one(tle.satrec, jd_f, fr_f)
        fine_raw.append((role, norad, tle.name, e_f, r_f))

    # The fine tracks animate on one shared clock, so they must stay
    # index-aligned on the grid: truncate both at the first propagation error
    # on either (rare; keeps the time step uniform).
    n_ok = len(dts_f)
    for _, _, _, e_f, _ in fine_raw:
        bad = np.nonzero(e_f != 0)[0]
        if bad.size:
            n_ok = min(n_ok, int(bad[0]))
    fine_tracks = [
        {
            "role": role,
            "norad_id": norad,
            "name": name,
            "points_teme_km": [[round(float(x), 4) for x in r_f[i]] for i in range(n_ok)],
        }
        for role, norad, name, _, r_f in fine_raw
    ]

    return {
        "id": conj_id,
        "tca": tca.isoformat(),
        "miss_km": row["miss_km"],
        "rel_speed_kms": row["rel_speed_kms"],
        "pc": row["pc"],
        "gmst_rad_fine_t0": gmst_rad(fine_start),
        "fine": {"t0": fine_start.isoformat(), "step_s": fine_step_s, "tracks": fine_tracks},
        "coarse": {"tracks": coarse_tracks},
    }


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
    """Artifact metadata, growth curves and calibration evidence — powers the
    model-explorer view.

    The calibration blocks (reliability, per-level metrics, the v1 baseline)
    are read straight out of the frozen artifact rather than recomputed: they
    are out-of-sample numbers measured at training time on a held-out split,
    and recomputing them here against live data would quietly turn a holdout
    measurement into an in-sample one.
    """
    umodel = UncertaintyModel()
    art = umodel.art
    regimes = [
        {"name": "ISS-like (420 km)", "perigee_alt_km": 420.0, "ecc": 0.0005, "bstar": 3e-4},
        {"name": "Sun-sync (700 km)", "perigee_alt_km": 700.0, "ecc": 0.001, "bstar": 5e-5},
        {"name": "High LEO (1200 km)", "perigee_alt_km": 1200.0, "ecc": 0.002, "bstar": 1e-5},
        {"name": "GEO", "perigee_alt_km": 35780.0, "ecc": 0.0002, "bstar": 1e-8},
    ]
    ages = np.linspace(0, 10, 60)
    band_levels = [lv for lv in umodel.levels if lv >= 0.5] if umodel.version >= 2 else []
    curves = []
    for reg in regimes:
        pts = []
        for a in ages:
            s = umodel.sigma_rsw_km(float(a), reg["perigee_alt_km"], reg["ecc"], reg["bstar"])
            pt = {
                "age_days": round(float(a), 3),
                "sigma_r_km": round(float(s[0]), 4),
                "sigma_s_km": round(float(s[1]), 4),
                "sigma_w_km": round(float(s[2]), 4),
            }
            # Calibrated quantile ribbons: the band a v2 artifact can actually
            # certify, rather than a multiple of sigma the data never supported.
            for lv in band_levels:
                q = umodel.quantile_rsw_km(lv, float(a), reg["perigee_alt_km"],
                                           reg["ecc"], reg["bstar"])
                pt[f"q{lv}_r_km"] = round(float(q[0]), 4)
                pt[f"q{lv}_s_km"] = round(float(q[1]), 4)
                pt[f"q{lv}_w_km"] = round(float(q[2]), 4)
            pts.append(pt)
        curves.append({"regime": reg["name"], "points": pts})

    return {
        "provenance": umodel.provenance,
        "curves": curves,
        "levels": band_levels,
        "calibration": {
            "reliability": art.get("reliability"),
            "metrics": art.get("metrics"),
            "baseline_metrics": art.get("baseline_metrics"),
            "conformal_fallbacks": art.get("conformal_fallbacks"),
            "rejected_models": art.get("rejected_models"),
            "regimes": art.get("regimes"),
        } if umodel.version >= 2 else None,
    }


@router.get("/anomalies/model")
def anomaly_model() -> dict:
    """Detector provenance plus its measured operating-point curve.

    The curve's y axis is a flag rate over an unlabeled payload population, not
    a recall against known positives — there is no public maneuver log to score
    against. Labeled as such so the UI cannot present it as a true ROC.
    """
    det = ManeuverDetector()
    metrics = det.art.get("metrics") or {}
    return {
        "provenance": det.provenance,
        "weak_labels": {
            "negatives": "SATCAT DEB and R/B — no propulsion, so any flag is a "
                         "false positive",
            "positive_pool": "SATCAT PAY — an unlabeled mixture, not known "
                             "positives",
            "n_never_maneuvers": metrics.get("n_never_maneuvers"),
            "n_payloads": metrics.get("n_payloads"),
        },
        "operating_point": metrics.get("operating_point"),
        "sweep": metrics.get("sweep"),
        "roc": metrics.get("roc"),
        "regimes_without_measured_fpr": det.art.get("regimes_without_measured_fpr", []),
    }


# -------------------------------------------------------- historical replay ---
# Backtest mode: archival TLEs through the unchanged screening chain.
# Everything returned here is tagged data_source="historical_replay" so it
# can never be mistaken for live monitoring output downstream.

@router.get("/replay/scenarios")
def replay_scenarios() -> list[dict]:
    conn = get_conn()
    return [
        {**replay_svc.scenario_status(conn, sc), "running": replay_svc.is_running()}
        for sc in replay_svc.SCENARIOS.values()
    ]


@router.post("/replay/{scenario_id}/run")
def replay_run(scenario_id: str) -> dict:
    if scenario_id not in replay_svc.SCENARIOS:
        raise HTTPException(404, "unknown replay scenario")
    if replay_svc.is_running():
        raise HTTPException(409, "replay already running")
    thread = threading.Thread(
        target=replay_svc.run_replay_published, args=(scenario_id,), daemon=True
    )
    thread.start()
    return {"started": True, "scenario": scenario_id}


@router.get("/replay/{scenario_id}")
def replay_detail(scenario_id: str) -> dict:
    sc = replay_svc.SCENARIOS.get(scenario_id)
    if sc is None:
        raise HTTPException(404, "unknown replay scenario")
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM replay_points WHERE scenario_id=? ORDER BY as_of",
        (scenario_id,),
    ).fetchall()
    outcome_ts = sc.outcome_utc.timestamp()
    points = []
    for r in rows:
        points.append({
            "as_of": r["as_of"],
            # hours before the real event — the replay charts' time axis
            "lead_hours": (outcome_ts - datetime.fromisoformat(r["as_of"]).timestamp()) / 3600.0,
            "tca": r["tca"],
            "miss_km": r["miss_km"],
            "rel_speed_kms": r["rel_speed_kms"],
            "pc": r["pc"],
            "sigma_primary": json.loads(r["sigma_primary"]) if r["sigma_primary"] else None,
            "sigma_secondary": json.loads(r["sigma_secondary"]) if r["sigma_secondary"] else None,
            "primary_age_days": r["primary_age_days"],
            "secondary_age_days": r["secondary_age_days"],
            "data_source": r["data_source"],
        })
    # geometry only for the final pre-event checkpoint (payload stays light)
    final = None
    if rows:
        last = rows[-1]
        final = {**points[-1],
                 "geometry": json.loads(last["geometry"]) if last["geometry"] else None}
    # earliest checkpoint that would have crossed the live alert gate
    first_flagged = next(
        (p for p in points
         if (p["pc"] or 0) >= settings.pc_alert_threshold
         or p["miss_km"] <= settings.miss_alert_km),
        None,
    )
    return {
        "scenario": replay_svc.scenario_status(conn, sc),
        "running": replay_svc.is_running(),
        "data_source": "historical_replay",
        "thresholds": {
            "pc_alert": settings.pc_alert_threshold,
            "miss_alert_km": settings.miss_alert_km,
        },
        "points": points,
        "final": final,
        "first_flagged": first_flagged,
        "anomaly_scan": replay_svc.anomaly_summary(conn, sc) if rows else [],
    }


# ------------------------------------------- differential-drag campaigns ---
# Planned counterfactual trajectories, tagged data_source="campaign_plan"
# everywhere so they can never be confused with measured screening output.
# The plan is what the asset *would* do, not what it has done.

@router.get("/vehicles")
def vehicles_list() -> dict:
    """Vehicle properties, and which watchlist assets are therefore
    steerable. Assets without properties are listed with the reason, not
    silently omitted."""
    conn = get_conn()
    props = campaign_vehicles.load_vehicles()
    out = []
    for row in conn.execute("SELECT norad_id, label FROM watchlist ORDER BY norad_id"):
        v = props.get(row["norad_id"])
        out.append({
            "norad_id": row["norad_id"],
            "label": row["label"],
            "steerable": v is not None,
            "vehicle": v.to_dict() if v else None,
            "reason": None if v else campaign_vehicles.reason_not_steerable(row["norad_id"]),
        })
    return {"assets": out, "data_source": planner.DATA_SOURCE}


@router.get("/spaceweather")
def space_weather(days_back: int = Query(default=45, le=400),
                  days_ahead: int = Query(default=45, le=400)) -> dict:
    """Daily F10.7 / Ap around now, with the observed-vs-forecast tag that
    drives the campaign planner's uncertainty budget."""
    conn = get_conn()
    lo = (_now() - timedelta(days=days_back)).date().isoformat()
    hi = (_now() + timedelta(days=days_ahead)).date().isoformat()
    rows = conn.execute(
        "SELECT * FROM space_weather WHERE day BETWEEN ? AND ? ORDER BY day", (lo, hi)
    ).fetchall()
    return {
        "coverage": spaceweather.coverage(conn),
        "points": [
            {"day": r["day"], "f107": r["f107_obs"], "f107_81": r["f107_c81"],
             "ap": r["ap_avg"], "data_type": r["data_type"],
             "observed": r["data_type"] in spaceweather.OBSERVED_TYPES}
            for r in rows
        ],
    }


def _campaign_row(row) -> dict:
    d = dict(row)
    for key in ("schedule", "detail"):
        d[key] = json.loads(d[key]) if d[key] else None
    return d


@router.get("/campaigns")
def campaigns(limit: int = Query(default=50, le=500)) -> list[dict]:
    conn = get_conn()
    rows = conn.execute(
        """SELECT ca.id, ca.conjunction_id, ca.asset_norad, ca.plan_id, ca.status,
                  ca.reason, ca.planned_at, ca.decision_by, ca.lead_hours,
                  ca.displacement_km, ca.displacement_sigma_km, ca.pc_before,
                  ca.pc_after, ca.miss_before_km, ca.miss_after_km, ca.data_source,
                  cj.tca, cj.object_norad, cj.rel_speed_kms,
                  a.name AS asset_name, o.name AS object_name
           FROM campaigns ca
           JOIN conjunctions cj ON cj.id = ca.conjunction_id
           LEFT JOIN objects a ON a.norad_id = ca.asset_norad
           LEFT JOIN objects o ON o.norad_id = cj.object_norad
           ORDER BY ca.id DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


@router.get("/conjunctions/{conj_id}/campaign")
def campaign_for_conjunction(conj_id: int) -> dict:
    """Latest campaign plan for one event, or a null plan with the reason
    why none exists. Never a 404 for a real conjunction: "not steerable" and
    "no plan yet" are answers, not errors."""
    conn = get_conn()
    ev = conn.execute("SELECT id, asset_norad FROM conjunctions WHERE id=?",
                      (conj_id,)).fetchone()
    if ev is None:
        raise HTTPException(404, "conjunction not found")
    row = conn.execute(
        "SELECT * FROM campaigns WHERE conjunction_id=? ORDER BY plan_id DESC LIMIT 1",
        (conj_id,),
    ).fetchone()
    vehicle = campaign_vehicles.for_asset(ev["asset_norad"])
    return {
        "conjunction_id": conj_id,
        "data_source": planner.DATA_SOURCE,
        "steerable": vehicle is not None,
        "vehicle": vehicle.to_dict() if vehicle else None,
        "reason_not_steerable": (
            None if vehicle else campaign_vehicles.reason_not_steerable(ev["asset_norad"])
        ),
        "planning": planner.is_running(),
        "campaign": _campaign_row(row) if row else None,
    }


@router.post("/conjunctions/{conj_id}/campaign/plan")
def campaign_plan(conj_id: int) -> dict:
    conn = get_conn()
    if conn.execute("SELECT 1 FROM conjunctions WHERE id=?", (conj_id,)).fetchone() is None:
        raise HTTPException(404, "conjunction not found")
    if planner.is_running():
        raise HTTPException(409, "a campaign plan is already running")
    thread = threading.Thread(
        target=planner.run_campaign_published, args=(conj_id,), daemon=True
    )
    thread.start()
    return {"started": True, "conjunction_id": conj_id}


@router.get("/campaigns/{campaign_id}/uplink")
def campaign_uplink(campaign_id: int) -> dict:
    """The wire-format command a flight system would receive, as hex plus a
    decoded view. Regenerated from the stored plan and verified by decoding
    it back, so what is shown is provably what the bytes say."""
    conn = get_conn()
    row = conn.execute("SELECT * FROM campaigns WHERE id=?", (campaign_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "campaign not found")
    if row["status"] != "certified" or not row["schedule"]:
        raise HTTPException(
            409, f"campaign is '{row['status']}' — only a certified plan has an uplink"
        )
    plan = planner.build_uplink(_campaign_row(row), row["plan_id"])
    raw = plan.encode()
    decoded = contract.decode_uplink(raw)
    return {
        "campaign_id": campaign_id,
        "format": {
            "magic": contract.UPLINK_MAGIC.decode(),
            "version": contract.FORMAT_VERSION,
            "bytes": len(raw),
            "header_bytes": contract.UPLINK_HEADER_BYTES,
            "segment_bytes": contract.UPLINK_SEGMENT_BYTES,
            "max_segments": contract.MAX_SEGMENTS,
        },
        "hex": raw.hex(),
        "decoded": {
            "satellite_id": decoded.satellite_id,
            "plan_id": decoded.plan_id,
            "supersedes": decoded.supersedes,
            "epoch": decoded.epoch.isoformat(),
            "valid_from_s": decoded.valid_from_s,
            "valid_until_s": decoded.valid_until_s,
            "area_min_m2": decoded.area_min_m2,
            "area_max_m2": decoded.area_max_m2,
            "safe_area_m2": decoded.safe_area_m2,
            "planned_area_time_m2_s": decoded.planned_area_time_m2_s,
            "segments": [
                {"start_s": s.start_s, "duration_s": s.duration_s,
                 "area_m2": s.area_m2, "mode": s.mode}
                for s in decoded.segments
            ],
        },
        "data_source": planner.DATA_SOURCE,
    }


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
