"""A pass's warning history: the pair re-screened with each TLE pair in force before it.

Each update is one row shaped like an ESA conjunction data message (ESA's field
names, metres), which is what the risk forecaster reads. Training builds its data
with this same function (training/build_ocw_histories.py)."""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from ..astro.tle import ParsedTLE, parse_tle
from ..ml.uncertainty import UncertaintyModel
from .screening import _build_event, _refine_window

LOOKBACK_DAYS = 7.0
SEARCH_HALF_S = 600.0     # a TCA that moves further has become another pass


def log_risk(pc) -> float:
    """log10 Pc with ESA's floor of -30 (their dataset stores Pc < 1e-30 as -30)."""
    return -30.0 if pc is None or pc <= 1e-30 else max(math.log10(pc), -30.0)


def stored_tles(conn, norad: int) -> list[ParsedTLE]:
    tles = []
    for r in conn.execute("SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch", (norad,)):
        try:
            tles.append(parse_tle(r["line1"], r["line2"]))
        except Exception:  # noqa: BLE001 -- one bad TLE must not cost the object
            continue
    return tles


def _in_force(tles: list[ParsedTLE], at: datetime) -> ParsedTLE | None:
    best = None
    for t in tles:
        if t.epoch > at:
            break
        best = t
    return best


def pass_history(conn, umodel: UncertaintyModel, a_hist: list[ParsedTLE], c_hist: list[ParsedTLE],
                 tca: datetime, asset_hbr_m: float | None, object_type: str,
                 until: datetime | None = None) -> list[dict]:
    """One row per TLE update of either object in the week before `tca` (and not
    after `until`), oldest first."""
    start = tca - timedelta(days=LOOKBACK_DAYS)
    end = tca if until is None else min(tca, until)
    rows = []
    for u in sorted({t.epoch for t in a_hist + c_hist if start < t.epoch <= end}):
        a, c = _in_force(a_hist, u), _in_force(c_hist, u)
        if a is None or c is None:
            continue
        found = _refine_window(a, c, tca)
        if found is None or abs((found[0] - tca).total_seconds()) > SEARCH_HALF_S:
            continue
        ev = _build_event(conn, umodel, {"hbr_m": asset_hbr_m}, a, c, found[0])
        if ev is None:
            continue
        g = json.loads(ev["geometry"])
        cov, mu = np.array(g["plane_cov_km2"]), np.array(g["plane_mu_km"])
        sa, sc = json.loads(ev["sigma_asset"]), json.loads(ev["sigma_object"])
        band = [x for x in (ev.get("pc_lo"), ev.get("pc_hi"), ev["pc"]) if x is not None]
        rel = [x * 1e3 for x in g["rel_r_rsw_km"]]
        rows.append({
            "update_epoch": u.isoformat(), "time_to_tca": (tca - u) / timedelta(days=1),
            "risk": log_risk(ev["pc"]), "max_risk_estimate": log_risk(max(band)),
            "min_risk_estimate": log_risk(min(band)),
            "miss_distance": ev["miss_km"] * 1e3, "relative_speed": ev["rel_speed_kms"] * 1e3,
            "relative_position_r": rel[0], "relative_position_t": rel[1], "relative_position_n": rel[2],
            "mahalanobis_distance": float(np.sqrt(mu @ np.linalg.solve(cov, mu))),
            "t_sigma_r": sa[0] * 1e3, "t_sigma_t": sa[1] * 1e3, "t_sigma_n": sa[2] * 1e3,
            "c_sigma_r": sc[0] * 1e3, "c_sigma_t": sc[1] * 1e3, "c_sigma_n": sc[2] * 1e3,
            "t_tle_age": g["asset_tle_age_days"], "c_tle_age": g["object_tle_age_days"],
            "t_h_per": a.perigee_alt_km, "t_h_apo": a.apogee_alt_km,
            "c_h_per": c.perigee_alt_km, "c_h_apo": c.apogee_alt_km, "c_object_type": object_type,
            "tca": ev["tca"], "t_tle_epoch": a.epoch.isoformat(), "c_tle_epoch": c.epoch.isoformat(),
        })
    return rows


def event_outlook(conn, row) -> dict:
    """A stored conjunction's Pc at each TLE update, and a forecast of its final Pc
    when a forecaster is installed that passed the check on this system's own passes
    (docs/risk-forecast.md: none has, so far). The forecast reads only warnings 2+ days
    before closest approach, as trained."""
    from ..ml.risk_forecast import load_forecaster   # optional artifact

    model = load_forecaster()
    if model is not None and not (model.art.get("transfer") or {}).get("better_than_latest"):
        model = None
    tca = datetime.fromisoformat(row["tca"])
    if tca.tzinfo is None:
        tca = tca.replace(tzinfo=timezone.utc)
    kind = conn.execute("SELECT object_type FROM objects WHERE norad_id=?", (row["object_norad"],)).fetchone()
    hbr = conn.execute("SELECT hbr_m FROM watchlist WHERE norad_id=?", (row["asset_norad"],)).fetchone()
    hist = pass_history(conn, UncertaintyModel(), stored_tles(conn, row["asset_norad"]),
                        stored_tles(conn, row["object_norad"]), tca, hbr["hbr_m"] if hbr else None,
                        (kind["object_type"] if kind else None) or "UNK")
    return {
        "history": [{"at": h["update_epoch"], "time_to_tca": h["time_to_tca"], "log_pc": h["risk"]} for h in hist],
        "forecast": model.forecast(hist) if model else None,
        "model": {k: model.art.get(k) for k in ("trained_on", "transfer", "threshold")} if model else None,
    }
