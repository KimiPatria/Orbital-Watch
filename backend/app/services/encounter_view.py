"""Payloads for the 3D encounter inspector: tracks, and the uncertainty at TCA.

Two pieces, shared by the real-conjunction route and the synthetic scenario
(`synthetic_encounter.py`) so the two cannot drift apart:

* `encounter_tracks` -- one full orbit per object plus a dense TCA +/- 3 min
  window, index-aligned on one time grid (the inspector animates both on one
  clock).
* `uncertainty_at_tca` -- what the uncertainty models say at the closest
  approach, in a form the 3D view can draw directly: each object's covariance
  (RSW and TEME, at the three calibrated band ends), its principal axes in
  RSW (so the client can orient the ellipsoid by the object's *current* RSW
  frame as it flies), the encounter-plane frame with the combined plane
  covariance, and the Pc that covariance gives. Both models are evaluated
  side by side (v2 always; PI-GAT when its artifact is usable), because the
  point of the view is to compare their shapes. The Pc is recomputed here
  with `pc_band`, the screening chain's own function, from the same TLEs the
  tracks come from.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np

from ..astro.frames import gmst_rad, rsw_matrix
from ..astro.pc import covariance_teme, pc_band
from ..astro.propagate import propagate_one, time_grid
from ..astro.tle import ParsedTLE, datetime_to_jd, parse_tle, tle_age_days

FINE_HALF_S = 180.0
FINE_STEP_S = 0.5
BAND_ENDS = ("lo", "nominal", "hi")


# ------------------------------------------------------------- the pair --

# A stored TLE age reproduces the epoch it came from to microseconds. Some
# objects have two epochs a fraction of a second apart, so the nearest one wins.
EPOCH_MATCH_S = 1.0


def _history_tle(conn, norad: int, epoch: datetime, name: str) -> ParsedTLE | None:
    lo = (epoch - timedelta(seconds=EPOCH_MATCH_S)).isoformat()
    hi = (epoch + timedelta(seconds=EPOCH_MATCH_S)).isoformat()
    rows = conn.execute(
        "SELECT epoch, line1, line2 FROM tle_history WHERE norad_id=? AND epoch BETWEEN ? AND ?",
        (norad, lo, hi)).fetchall()
    if not rows:
        return None
    r = min(rows, key=lambda x: abs(datetime.fromisoformat(x["epoch"]) - epoch))
    return parse_tle(r["line1"], r["line2"], name)


def screening_pair(conn, row) -> tuple[ParsedTLE | None, ParsedTLE | None, str]:
    """(asset, object, source) TLEs for a stored conjunction.

    The encounter must be drawn from the TLEs it was screened with. Current
    TLEs are not a substitute once the TCA has passed: they postdate it, and
    propagating one back a week moves a 2.6 km miss to 600 km. The screening
    stores each TLE's age at TCA, which identifies the epoch in `tle_history`.
    Source is "screening" when both were found there, else "current"."""
    ids = (row["asset_norad"], row["object_norad"])
    current = []
    for norad in ids:
        r = conn.execute("SELECT name, line1, line2 FROM tle_current WHERE norad_id=?",
                         (norad,)).fetchone()
        current.append(parse_tle(r["line1"], r["line2"], r["name"] or "") if r else None)

    geo = json.loads(row["geometry"]) if row["geometry"] else {}
    ages = (geo.get("asset_tle_age_days"), geo.get("object_tle_age_days"))
    if geo.get("tca") and None not in ages:
        tca = datetime.fromisoformat(geo["tca"])
        if tca.tzinfo is None:
            tca = tca.replace(tzinfo=timezone.utc)
        found = []
        for norad, age, cur in zip(ids, ages, current):
            name = cur.name if cur else ""
            if not name:
                o = conn.execute("SELECT name FROM objects WHERE norad_id=?", (norad,)).fetchone()
                name = (o["name"] if o else None) or str(norad)
            found.append(_history_tle(conn, norad, tca - timedelta(days=age), name))
        if all(found):
            return found[0], found[1], "screening"
    return current[0], current[1], "current"


def pair_tles(asset: ParsedTLE, obj: ParsedTLE) -> dict:
    """The TLE lines behind an encounter, so a client can propagate it itself."""
    return {
        role: {"norad_id": t.norad_id, "name": t.name, "tle": [t.line1, t.line2],
               "epoch": t.epoch.isoformat()}
        for role, t in (("asset", asset), ("object", obj))
    }


# ----------------------------------------------------------------- tracks --

def encounter_tracks(pair: list[tuple[str, int, ParsedTLE]], tca: datetime) -> dict:
    """Coarse (one revolution, ~240 segments) and fine (TCA +/- 3 min at
    0.5 s) TEME tracks for (role, norad, tle) pairs. At ~7.6 km/s a 60 s step
    moves an object ~450 km, far coarser than a km-scale miss, hence the
    dense window. Fine tracks are truncated at the first propagation error on
    either object so they stay index-aligned."""
    fine_start = tca - timedelta(seconds=FINE_HALF_S)
    jd_f, fr_f, dts_f = time_grid(fine_start, 2 * FINE_HALF_S, FINE_STEP_S)

    coarse_tracks, fine_raw = [], []
    for role, norad, tle in pair:
        period_min = min(1440.0 / tle.mean_motion_rev_day, 1500.0)
        span_s = period_min * 60.0
        jd_c, fr_c, dts_c = time_grid(tca - timedelta(seconds=span_s / 2), span_s, span_s / 240.0)
        e, r, _ = propagate_one(tle.satrec, jd_c, fr_c)
        coarse_tracks.append({
            "role": role, "norad_id": norad, "name": tle.name,
            "period_min": round(period_min, 2),
            "points_teme_km": [[round(float(x), 3) for x in r[i]]
                               for i in range(len(dts_c)) if e[i] == 0],
        })
        e_f, r_f, _ = propagate_one(tle.satrec, jd_f, fr_f)
        fine_raw.append((role, norad, tle.name, e_f, r_f))

    n_ok = len(dts_f)
    for _, _, _, e_f, _ in fine_raw:
        bad = np.nonzero(e_f != 0)[0]
        if bad.size:
            n_ok = min(n_ok, int(bad[0]))
    fine_tracks = [
        {"role": role, "norad_id": norad, "name": name,
         "points_teme_km": [[round(float(x), 4) for x in r_f[i]] for i in range(n_ok)]}
        for role, norad, name, _, r_f in fine_raw
    ]
    return {
        "gmst_rad_fine_t0": gmst_rad(fine_start),
        "fine": {"t0": fine_start.isoformat(), "step_s": FINE_STEP_S, "tracks": fine_tracks},
        "coarse": {"tracks": coarse_tracks},
    }


# ------------------------------------------------------------ uncertainty --

def _state(tle: ParsedTLE, t: datetime) -> tuple[np.ndarray, np.ndarray]:
    jd, fr = datetime_to_jd(t)
    e, r, v = tle.satrec.sgp4(jd, fr)
    if e != 0:
        raise ValueError(f"SGP4 error {e} for {tle.norad_id} at {t.isoformat()}")
    return np.asarray(r, float), np.asarray(v, float)


def refine_tca(asset: ParsedTLE, obj: ParsedTLE, t: datetime, max_iter: int = 10) -> datetime:
    """The exact closest approach near `t`: Newton on f(t) = rel_r . rel_v = 0
    with SGP4 states, f'(t) ~ |rel_v|^2 (the relative acceleration term is
    negligible over the step). Converges to microseconds in 2-3 steps.

    `screening._refine_window` (a parabola through the squared distance on a
    1 s grid) is already within ~0.1 ms; this polishes to microseconds, so
    the encounter plane is drawn exactly at TCA. It was written when that
    fit used the distance itself, which was biased by up to 84 ms (fixed
    2026-12-02)."""
    for _ in range(max_iter):
        r1, v1 = _state(asset, t)
        r2, v2 = _state(obj, t)
        rr, vv = r2 - r1, v2 - v1
        dt = -float(np.dot(rr, vv)) / max(float(np.dot(vv, vv)), 1e-12)
        dt = max(-30.0, min(30.0, dt))
        t = t + timedelta(seconds=dt)
        if abs(dt) < 1e-6:
            break
    return t


def _band_cov_rsw(band: dict, end: str) -> np.ndarray:
    """The band's RSW covariance at one end: PI-GAT's full `cov_<end>`, or the
    diagonal of the sigma vector (v2)."""
    cov = band.get(f"cov_{end}")
    if cov is not None:
        c = np.asarray(cov, float)
        return 0.5 * (c + c.T)
    return np.diag(np.asarray(band[end], float) ** 2)


def _principal_axes(cov: np.ndarray) -> list[dict]:
    """1-sigma principal axes, largest first: [{sigma_km, dir}], dir a unit
    vector in the covariance's own frame. Sign fixed so the largest component
    is positive (stable across calls, so the drawn ellipsoid does not flip)."""
    w, q = np.linalg.eigh(cov)
    out = []
    for i in np.argsort(w)[::-1]:
        d = q[:, i]
        if d[np.argmax(np.abs(d))] < 0:
            d = -d
        out.append({"sigma_km": float(math.sqrt(max(w[i], 0.0))), "dir": [float(x) for x in d]})
    return out


def _corr(cov: np.ndarray) -> dict:
    s = np.sqrt(np.clip(np.diag(cov), 1e-30, None))
    c = cov / np.outer(s, s)
    return {"RS": float(c[0, 1]), "RW": float(c[0, 2]), "SW": float(c[1, 2])}


def _plane_frame(r1, v1, r2, v2) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The encounter-plane basis exactly as pc_2d builds it: y along the
    relative velocity, x along the in-plane miss, z = x cross y."""
    rel_r, rel_v = r2 - r1, v2 - v1
    y = rel_v / np.linalg.norm(rel_v)
    m = rel_r - np.dot(rel_r, y) * y
    d = float(np.linalg.norm(m))
    if d > 1e-9:
        x = m / d
    else:
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(tmp, y)) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        x = tmp - np.dot(tmp, y) * y
        x /= np.linalg.norm(x)
    return x, y, np.cross(x, y), d


def _object_block(band: dict, r: np.ndarray, v: np.ndarray, tle: ParsedTLE, tca: datetime) -> dict:
    m = rsw_matrix(r, v)
    ends = {}
    for end in BAND_ENDS:
        if end not in band:
            continue
        c_rsw = _band_cov_rsw(band, end)
        c_teme = covariance_teme(c_rsw, r, v)
        ends[end] = {
            "sigma_rsw_km": [float(math.sqrt(max(c_rsw[i, i], 0.0))) for i in range(3)],
            "corr_rsw": _corr(c_rsw),
            "cov_rsw_km2": c_rsw.tolist(),
            "cov_teme_km2": c_teme.tolist(),
            "axes_rsw": _principal_axes(c_rsw),
        }
    mu = band.get("mean_rsw_km")
    return {
        "norad_id": tle.norad_id,
        "r_teme_km": r.tolist(),
        "v_teme_kms": v.tolist(),
        "rsw_to_teme": m.tolist(),          # columns R, S, W
        "tle_age_days": float(tle_age_days(tle.epoch, tca)),
        "bands": ends,
        "mean_shift_teme_km": (m @ np.asarray(mu, float)).tolist() if mu is not None else None,
        "context_mode": band.get("context_mode"),
    }


def uncertainty_at_tca(asset: ParsedTLE, obj: ParsedTLE, tca: datetime, hbr_km: float,
                       models: list[tuple[str, object | None, str | None]]) -> dict:
    """Uncertainty geometry at TCA for each (name, model or None, reason).

    The TCA passed in should be the refined one: the encounter plane is
    defined there, and at ~10 km/s closing speed a whole-second TCA can sit
    km above the true miss."""
    r1, v1 = _state(asset, tca)
    r2, v2 = _state(obj, tca)
    x, y, z, d = _plane_frame(r1, v1, r2, v2)
    out = {
        "tca": tca.isoformat(),
        "hbr_km": hbr_km,
        "miss_km": float(np.linalg.norm(r2 - r1)),
        "rel_speed_kms": float(np.linalg.norm(v2 - v1)),
        "plane": {
            "origin_teme_km": r1.tolist(),   # the asset at TCA; the HBR disk is centred here
            "x_hat": x.tolist(),             # in-plane miss direction (toward the object)
            "z_hat": z.tolist(),             # in-plane, perpendicular to the miss
            "normal": y.tolist(),            # along the relative velocity
            "miss_plane_km": d,
        },
        "models": {},
    }
    for name, model, reason in models:
        if model is None:
            out["models"][name] = {"available": False, "reason": reason}
            continue
        try:
            ba = model.sigma_band_for_tle(asset, tca)
            bb = model.sigma_band_for_tle(obj, tca)
            pc = pc_band(r1, v1, r2, v2, ba, bb, hbr_km)
        except Exception as exc:  # noqa: BLE001 -- one model failing must not hide the other
            out["models"][name] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
            continue
        prov = model.provenance
        plane = {"cov_km2": pc["plane_cov_km2"]}
        for end in ("lo", "hi"):
            if pc.get(f"plane_cov_{end}_km2") is not None:
                plane[f"cov_{end}_km2"] = pc[f"plane_cov_{end}_km2"]
        out["models"][name] = {
            "available": True,
            "calibration": prov.get("calibration"),
            "context_mode": prov.get("context_mode"),
            "pc": pc["pc"], "pc_lo": pc.get("pc_lo"), "pc_hi": pc.get("pc_hi"),
            "pc_band": pc.get("pc_band", False),
            "miss_corrected_km": pc.get("miss_corrected_km"),
            "plane": plane,
            "asset": _object_block(ba, r1, v1, asset, tca),
            "object": _object_block(bb, r2, v2, obj, tca),
        }
    return out


def pigat_model_or_reason():
    """(PigatUncertaintyModel, None) whatever the active setting, or
    (None, reason) when the artifact is absent or fails validation."""
    from ..ml import artifacts as ml_artifacts
    try:
        art = ml_artifacts.load_pigat_artifact()
    except Exception as exc:  # noqa: BLE001 -- an unreadable file is an answer here
        return None, f"pigat artifact unreadable: {type(exc).__name__}: {exc}"
    if art is None:
        return None, f"{ml_artifacts.PIGAT_ARTIFACT} not found in ml_artifacts"
    try:
        from ..ml.pigat import PigatUncertaintyModel
        return PigatUncertaintyModel(art), None
    except Exception as exc:  # noqa: BLE001
        return None, f"pigat artifact unusable: {type(exc).__name__}: {exc}"


def default_models() -> list[tuple[str, object | None, str | None]]:
    """v2 always, plus PI-GAT when its artifact is usable (whatever the
    active setting), with the reason when it is not."""
    from ..ml.uncertainty import quantile_model
    pg, reason = pigat_model_or_reason()
    return [("v2", quantile_model(), None), ("pigat", pg, reason)]
