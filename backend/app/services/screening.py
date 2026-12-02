"""Watchlist-vs-catalog conjunction screening.

Three stages, mirroring how real screening services keep this tractable:

1. **Sieve** — throw out every catalog object whose perigee/apogee band
   can't intersect the asset's band (+padding). Kills ~80-95% of pairs
   for the cost of two comparisons each.
2. **Coarse sampling** — batch-propagate surviving candidates on a shared
   time grid (SGP4 C kernel via SatrecArray) and flag local minima of the
   relative distance below a *capture radius*. The capture radius is
   sized so a true sub-threshold approach cannot hide between samples:
   capture = threshold + v_rel_max * step / 2.
3. **Refinement** — for each flagged window, re-sample both objects at
   1 s around the coarse minimum, then parabola-fit for a sub-second TCA.

Events below the reporting threshold get a probability of collision using
the learned TLE-uncertainty model (never a hardcoded covariance)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Callable

import numpy as np

from ..astro.frames import rsw_matrix
from ..astro.pc import pc_band
from ..astro.propagate import propagate_many, propagate_one, time_grid
from ..astro.tle import ParsedTLE, datetime_to_jd, parse_tle, tle_age_days
from ..core.config import settings
from ..core.db import get_conn, tx
from ..ml.uncertainty import UncertaintyModel

ProgressCb = Callable[[str], None]

MAX_TLE_AGE_DAYS = 30.0  # ignore catalog entries staler than this


def _load_watchlist_tles() -> list[tuple[dict, ParsedTLE]]:
    conn = get_conn()
    rows = conn.execute(
        """SELECT w.norad_id, w.label, w.hbr_m, t.name, t.line1, t.line2
           FROM watchlist w JOIN tle_current t ON t.norad_id = w.norad_id"""
    ).fetchall()
    out = []
    for r in rows:
        tle = parse_tle(r["line1"], r["line2"], r["name"] or r["label"] or "")
        out.append((dict(r), tle))
    return out


def _load_catalog_tles(exclude: set[int]) -> list[ParsedTLE]:
    conn = get_conn()
    rows = conn.execute("SELECT norad_id, name, line1, line2 FROM tle_current").fetchall()
    now = datetime.now(timezone.utc)
    out = []
    for r in rows:
        if r["norad_id"] in exclude:
            continue
        try:
            tle = parse_tle(r["line1"], r["line2"], r["name"] or "")
        except Exception:
            continue
        if tle_age_days(tle.epoch, now) > MAX_TLE_AGE_DAYS:
            continue
        out.append(tle)
    return out


def _band(tle: ParsedTLE, pad: float) -> tuple[float, float]:
    return tle.perigee_alt_km - pad, tle.apogee_alt_km + pad


def _hbr_for(object_type: str, override_m: float | None = None) -> float:
    if override_m:
        return override_m
    t = (object_type or "").upper()
    if t.startswith("PAY"):
        return settings.hbr_payload_m
    if "R/B" in t or t.startswith("R"):
        return settings.hbr_rocket_body_m
    return settings.hbr_debris_m


def _object_type(conn, norad_id: int) -> str:
    row = conn.execute(
        "SELECT object_type FROM objects WHERE norad_id = ?", (norad_id,)
    ).fetchone()
    return row["object_type"] if row else ""


def _refine_window(
    asset: ParsedTLE, cand: ParsedTLE, t_center: datetime
) -> tuple[datetime, float] | None:
    """Fine-sample both objects around a coarse minimum; return (tca, miss_km)."""
    half = settings.refine_window_s
    step = settings.refine_step_s
    start = t_center - timedelta(seconds=half)
    jd, fr, dts = time_grid(start, 2 * half, step)
    e1, r1, _ = propagate_one(asset.satrec, jd, fr)
    e2, r2, _ = propagate_one(cand.satrec, jd, fr)
    ok = (e1 == 0) & (e2 == 0)
    if not ok.any():
        return None
    d2 = np.sum((r2 - r1) ** 2, axis=1)
    d2[~ok] = np.inf
    i = int(np.argmin(d2))
    if not np.isfinite(d2[i]):
        return None
    # Sub-second TCA from a parabola through the three points around the min
    # -- fitted to the SQUARED distance. Under rectilinear relative motion
    # d^2(t) = miss^2 + v^2 (t - tca)^2 is exactly quadratic, so its vertex is
    # the true TCA. The distance itself is a hyperbola, V-shaped at km misses
    # and km/s closing speeds, and a parabola through |d| (what this did until
    # 2026-12-02) put TCA up to 84 ms late on a real screening -- median 10 ms
    # -- which overstated the stored miss by up to 4.2 km (p95 0.7 km), and by
    # a median 1.3 km on the passes whose true miss was under 1 km, pushing
    # them across the miss alert gate. With d^2: <0.1 ms and <1 m.
    if 0 < i < len(d2) - 1 and np.isfinite(d2[i - 1]) and np.isfinite(d2[i + 1]):
        y0, y1, y2 = d2[i - 1], d2[i], d2[i + 1]
        denom = y0 - 2 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
        offset = float(np.clip(offset, -1.0, 1.0))
        tca = dts[i] + timedelta(seconds=offset * step)
    else:
        tca = dts[i]
    # The miss is evaluated at that TCA rather than read off the parabola's
    # vertex: at ~15 km/s closing speed d^2 spans ~200 km^2 across the +/-1 s
    # samples, so orbital curvature moves the vertex VALUE by metres even
    # though its position (the TCA) stays sub-millisecond.
    jd_t, fr_t = datetime_to_jd(tca)
    ea, ra, _ = asset.satrec.sgp4(jd_t, fr_t)
    ec, rc, _ = cand.satrec.sgp4(jd_t, fr_t)
    if ea == 0 and ec == 0:
        miss = float(np.linalg.norm(np.asarray(rc) - np.asarray(ra)))
    else:
        miss = float(np.sqrt(d2[i]))
    return tca, miss


def _build_event(
    conn,
    umodel: UncertaintyModel,
    asset_row: dict,
    asset: ParsedTLE,
    cand: ParsedTLE,
    tca: datetime,
) -> dict | None:
    """Compute full geometry + Pc for a refined event."""
    jd, fr = datetime_to_jd(tca)
    e1, r1, v1 = asset.satrec.sgp4(jd, fr)
    e2, r2, v2 = cand.satrec.sgp4(jd, fr)
    if e1 != 0 or e2 != 0:
        return None
    r1, v1, r2, v2 = map(np.asarray, (r1, v1, r2, v2))

    # Docked / co-orbiting companions: not conjunctions, and the encounter-
    # plane Pc formulation doesn't apply at near-zero relative speed.
    if np.linalg.norm(v2 - v1) < settings.min_rel_speed_kms:
        return None

    band_a = umodel.sigma_band_for_tle(asset, tca)
    band_c = umodel.sigma_band_for_tle(cand, tca)
    sig_a, sig_c = band_a["nominal"], band_c["nominal"]

    hbr_a = _hbr_for("PAYLOAD", asset_row.get("hbr_m"))
    hbr_c = _hbr_for(_object_type(conn, cand.norad_id))
    hbr_km = (hbr_a + hbr_c) / 1000.0

    pc = pc_band(r1, v1, r2, v2, band_a, band_c, hbr_km)

    # Relative state in the asset's RSW frame (for the geometry view)
    m = rsw_matrix(r1, v1)
    rel_r_rsw = (m.T @ (r2 - r1)).tolist()
    rel_v_rsw = (m.T @ (v2 - v1)).tolist()

    geometry = {
        "tca": tca.isoformat(),
        "asset_r_teme": r1.tolist(),
        "asset_v_teme": v1.tolist(),
        "object_r_teme": r2.tolist(),
        "object_v_teme": v2.tolist(),
        "rel_r_rsw_km": rel_r_rsw,
        "rel_v_rsw_kms": rel_v_rsw,
        "plane_cov_km2": pc["plane_cov_km2"],
        "plane_mu_km": pc["plane_mu_km"],
        "hbr_km": hbr_km,
        "asset_tle_age_days": tle_age_days(asset.epoch, tca),
        "object_tle_age_days": tle_age_days(cand.epoch, tca),
        "uncertainty_provenance": umodel.provenance,
        # The sigmas at each end of the calibrated band, so the encounter view
        # can draw the ellipse family the Pc range came from rather than
        # redrawing the nominal one three times.
        "sigma_band": {
            end: {
                "asset": [round(float(v), 4) for v in band_a[end]],
                "object": [round(float(v), 4) for v in band_c[end]],
            }
            for end in ("lo", "nominal", "hi")
            if end in band_a and end in band_c
        },
        "plane_cov_lo_km2": pc.get("plane_cov_lo_km2"),
        "plane_cov_hi_km2": pc.get("plane_cov_hi_km2"),
        "pc_band": pc.get("pc_band", False),
    }
    return {
        "asset_norad": asset.norad_id,
        "object_norad": cand.norad_id,
        "tca": tca.replace(microsecond=0).isoformat(),
        "miss_km": pc["miss_km"],
        "rel_speed_kms": pc["rel_speed_kms"],
        "pc": pc["pc"],
        "pc_lo": pc.get("pc_lo"),
        "pc_hi": pc.get("pc_hi"),
        "sigma_asset": json.dumps([round(x, 4) for x in sig_a.tolist()]),
        "sigma_object": json.dumps([round(x, 4) for x in sig_c.tolist()]),
        "geometry": json.dumps(geometry),
        "hbr_m": hbr_km * 1000.0,
    }


def run_screening(progress: ProgressCb = lambda m: None) -> dict:
    started = datetime.now(timezone.utc)
    with tx() as conn:
        cur = conn.execute(
            "INSERT INTO screening_runs (started_at, status) VALUES (?, 'running')",
            (started.isoformat(),),
        )
        run_id = cur.lastrowid

    try:
        result = _run_screening_inner(run_id, started, progress)
        with tx() as conn:
            conn.execute(
                "UPDATE screening_runs SET finished_at=?, status='done', assets=?,"
                " catalog_size=?, candidates=?, events_found=?, detail=? WHERE id=?",
                (
                    datetime.now(timezone.utc).isoformat(),
                    result["assets"],
                    result["catalog_size"],
                    result["candidates"],
                    result["events"],
                    json.dumps(result["per_asset"]),
                    run_id,
                ),
            )
        return {"run_id": run_id, **result}
    except Exception as exc:
        with tx() as conn:
            conn.execute(
                "UPDATE screening_runs SET finished_at=?, status='failed', detail=? WHERE id=?",
                (datetime.now(timezone.utc).isoformat(), repr(exc), run_id),
            )
        raise


def _run_screening_inner(run_id: int, started: datetime, progress: ProgressCb) -> dict:
    umodel = UncertaintyModel()
    watch = _load_watchlist_tles()
    if not watch:
        return {"assets": 0, "catalog_size": 0, "candidates": 0, "events": 0, "per_asset": {}}

    catalog = _load_catalog_tles(exclude={t.norad_id for _, t in watch})
    progress(f"screening {len(watch)} assets vs {len(catalog)} catalog objects")

    horizon_s = settings.horizon_days * 86400.0
    step = settings.coarse_step_s
    capture_km = settings.screen_threshold_km + settings.max_rel_speed_kms * step / 2.0
    jd, fr, dts = time_grid(started, horizon_s, step)
    n_t = len(dts)

    # Asset tracks, one propagation each
    asset_tracks: list[np.ndarray] = []
    asset_bands: list[tuple[float, float]] = []
    for _, tle in watch:
        e, r, _ = propagate_one(tle.satrec, jd, fr)
        r = np.where(e[:, None] == 0, r, np.inf)
        asset_tracks.append(r)
        asset_bands.append(_band(tle, settings.sieve_pad_km))

    # Sieve: candidate set per asset + union for batch propagation
    per_asset_cands: list[list[int]] = [[] for _ in watch]
    union: dict[int, ParsedTLE] = {}
    for ci, cand in enumerate(catalog):
        lo_c, hi_c = _band(cand, 0.0)
        for ai, (lo_a, hi_a) in enumerate(asset_bands):
            if lo_c <= hi_a and lo_a <= hi_c:
                per_asset_cands[ai].append(ci)
                union[ci] = cand
    union_ids = sorted(union)
    progress(
        f"sieve kept {len(union_ids)} unique candidates "
        f"(capture radius {capture_km:.0f} km, {n_t} coarse steps)"
    )

    conn = get_conn()
    now_iso = datetime.now(timezone.utc).isoformat()
    events = 0
    per_asset_stats = {w[0]["norad_id"]: {"candidates": len(c), "events": 0}
                       for w, c in zip(watch, per_asset_cands)}
    # invert per-asset lists into a lookup: candidate index -> asset indices
    cand_assets: dict[int, list[int]] = {}
    for ai, cands in enumerate(per_asset_cands):
        for ci in cands:
            cand_assets.setdefault(ci, []).append(ai)

    chunk = settings.candidate_chunk
    for start_i in range(0, len(union_ids), chunk):
        ids = union_ids[start_i : start_i + chunk]
        sats = [union[ci].satrec for ci in ids]
        e, r, _ = propagate_many(sats, jd, fr)  # (m, n, 3)
        bad = e != 0
        for row, ci in enumerate(ids):
            cand = union[ci]
            r_c = r[row]
            if bad[row].all():
                continue
            for ai in cand_assets[ci]:
                d = np.linalg.norm(r_c - asset_tracks[ai], axis=1)
                d[bad[row]] = np.inf
                below = d < capture_km
                if not below.any():
                    continue
                # local minima of d among flagged samples
                interior = np.zeros_like(below)
                interior[1:-1] = below[1:-1] & (d[1:-1] <= d[:-2]) & (d[1:-1] <= d[2:])
                interior[0] = below[0] and d[0] <= d[1]
                interior[-1] = below[-1] and d[-1] <= d[-2]
                last_tca: datetime | None = None
                for i in np.flatnonzero(interior):
                    refined = _refine_window(watch[ai][1], cand, dts[int(i)])
                    if refined is None:
                        continue
                    tca, miss = refined
                    if miss > settings.screen_threshold_km:
                        continue
                    if last_tca and abs((tca - last_tca).total_seconds()) < 60:
                        continue
                    last_tca = tca
                    ev = _build_event(conn, umodel, watch[ai][0], watch[ai][1], cand, tca)
                    if ev is None:
                        continue
                    with tx() as c:
                        c.execute(
                            """INSERT OR IGNORE INTO conjunctions
                               (run_id, asset_norad, object_norad, tca, miss_km,
                                rel_speed_kms, pc, pc_lo, pc_hi,
                                sigma_asset, sigma_object,
                                geometry, hbr_m, created_at)
                               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                run_id, ev["asset_norad"], ev["object_norad"], ev["tca"],
                                ev["miss_km"], ev["rel_speed_kms"], ev["pc"],
                                ev["pc_lo"], ev["pc_hi"],
                                ev["sigma_asset"], ev["sigma_object"], ev["geometry"],
                                ev["hbr_m"], now_iso,
                            ),
                        )
                    events += 1
                    per_asset_stats[watch[ai][0]["norad_id"]]["events"] += 1
        progress(f"coarse pass {min(start_i + chunk, len(union_ids))}/{len(union_ids)} candidates")

    return {
        "assets": len(watch),
        "catalog_size": len(catalog),
        "candidates": len(union_ids),
        "events": events,
        "per_asset": per_asset_stats,
    }
