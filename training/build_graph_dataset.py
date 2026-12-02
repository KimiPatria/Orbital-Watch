"""Build the causal catalog-graph dataset for the PI-GAT uncertainty model.

The labels are exactly v2's: the TLE pairs of build_error_dataset.py, reused by
import (iter_object_series / pairs_for / step_scores), and every row is checked
field-for-field against data/training/error_dataset.csv, so the graph model is
trained and tested on the same 67,909 samples and the same object split as v2.
What is new is the *environment* each sample sees: a per-day snapshot of the
catalog, built only from information available before the snapshot (see
docs/pigat-design.md section 1.3 and app/ml/pigat_features.py, which holds
every feature and the graph wiring so serving builds identical graphs).

Snapshot T = 00:00 UTC of the day of the pair's older TLE (epoch t0, so
T <= t0 < t_ref). Context = each object's latest TLE before T, at most 10 days
stale. Query = the pair's older TLE. Space weather from day T - 1, observed
rows only (an interpolated INT row never serves as day D), trailing 81-day
mean -- through pf.snapshot_weather, the function serving calls.

Conjunction edges (ablation only -- screening never computes the secondaries'
own conjunctions, so they cannot be served) follow screening.py: Stage 1 band
sieve (+sieve_pad_km), Stage 2 coarse SGP4 sampling at coarse_step_s over
[T, T + horizon] with screening's capture radius, then per flagged minimum a
linearised TCA estimate from the sampled states and a Newton refinement with
SGP4 (pigat_features.refine_tca); kept when refined miss < screen_threshold_km
and relative speed >= min_rel_speed_kms, closest CONJ_K per query. The
all-pairs coarse scan runs on the GPU through torch -- training-only code, so
this does not touch the backend's numpy-only runtime. The linearised estimate
is a pre-filter with a margin (CONJ_LINEAR_MARGIN_KM). Checked, not assumed:
on 300 random queries on each of 2026-07-24 (18.4k context), 07-23 (18.4k),
07-16 (8.4k) and 05-27 (286), the edge sets were identical to refining every
flagged minimum with a linearised miss below 60 km, and the largest
linearised error over ~240k valid approaches was 0.21 km. Minima whose linear step would leave
+-coarse_step_s (horizon endpoints, slow co-orbiters) are always refined.
Newton TCAs agree with a 1 ms SGP4 resample to < 3e-6 km.

Data reality worth knowing before reading any number this produces: the
archive is ~290 objects tracked daily from 2026-04-17 plus full-catalog pulls
on 2026-07-15/16, 07-24 and 07-26. So most snapshot days have a ~290-node
context, while the 07-16 and 07-24 days -- which hold ~60% of the pairs --
see 8k and 18k nodes. The builder records the per-snapshot sizes.

Output: data/training/graph_dataset.npz (regenerable, gitignored).
Usage:  python training/build_graph_dataset.py [--no-conj] [--conj-horizon-days 2]
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone

import _common
import numpy as np

from build_error_dataset import iter_object_series, pairs_for, step_scores

from app.astro.frames import rsw_matrix
from app.astro.tle import datetime_to_jd, parse_tle
from app.core.config import settings
from app.core.db import get_conn
from app.ml import pigat_features as pf
from app.ml.anomaly import ManeuverDetector
from app.ml.features import uncertainty_regime

CONJ_LINEAR_MARGIN_KM = 3.0
SAT_CHUNK = 1000          # SatrecArray batch (float64 r and v: ~70 MB per 1000 x 2881)
GPU_ELEMENT_BUDGET = 4e7  # (time x query x candidate) elements per coarse-scan block
QUERY_CHUNK = 32


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------- archive ---
def load_archive(conn):
    """Every object's parsed TLE series, epoch-ordered.

    Objects with >= 2 parseable TLEs come from build_error_dataset's own
    iterator (so pairs are identical); the rest -- single-TLE objects, which
    still belong in the context -- are parsed the same way here.
    """
    series = dict(iter_object_series(conn))
    rest = [r["norad_id"] for r in conn.execute(
        "SELECT DISTINCT norad_id FROM tle_history ORDER BY norad_id")
        if r["norad_id"] not in series]
    extra = {}
    for norad in rest:
        tles = []
        for r in conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch", (norad,)
        ):
            try:
                tles.append(parse_tle(r["line1"], r["line2"]))
            except Exception:
                continue
        if tles:
            extra[norad] = tles
    return series, extra


def build_pairs(series: dict, detector: ManeuverDetector, types: dict, offsets: dict):
    """build_error_dataset.build()'s loop, recording what the graph needs.

    The filter logic is the CSV builder's line for line; the CSV comparison
    below is what proves it.
    """
    rows = []
    for norad, tles in series.items():
        steps = step_scores(detector, tles)
        for i, j in pairs_for(tles):
            old, ref = tles[i], tles[j]
            jd, fr = datetime_to_jd(ref.epoch)
            e1, r_pred, _ = old.satrec.sgp4(jd, fr)
            e2, r_ref, v_ref = ref.satrec.sgp4(jd, fr)
            if e1 != 0 or e2 != 0:
                continue
            r_pred, r_ref, v_ref = map(np.asarray, (r_pred, r_ref, v_ref))
            err_teme = r_pred - r_ref
            if np.linalg.norm(err_teme) > 2000:
                continue
            err_rsw = rsw_matrix(r_ref, v_ref).T @ err_teme
            age = (ref.epoch - old.epoch).total_seconds() / 86400.0
            manv = max(steps[i:j], default=0.0)
            rows.append({
                "norad": norad, "type": types.get(norad, "UNK"), "manv": manv,
                "age": age, "perigee": old.perigee_alt_km, "ecc": old.ecc,
                "bstar": old.bstar, "err": err_rsw, "i": i, "j": j,
                "g_old": offsets[norad] + i,
                "epoch_old": pf.epoch_day(old.epoch), "epoch_ref": pf.epoch_day(ref.epoch),
            })
    return rows


def check_against_csv(rows: list[dict], path) -> dict:
    """Every row must match the committed CSV exactly, at the CSV's rounding."""
    with open(path, newline="", encoding="utf-8") as f:
        ref = list(csv.DictReader(f))
    if len(ref) != len(rows):
        raise SystemExit(f"row count {len(rows)} != CSV {len(ref)}")
    bad = 0
    for k, (a, b) in enumerate(zip(rows, ref)):
        ok = (
            a["norad"] == int(b["norad_id"]) and a["type"] == b["object_type"]
            and round(a["manv"], 3) == float(b["maneuver_score"])
            and round(a["age"], 5) == float(b["age_days"])
            and round(a["perigee"], 2) == float(b["perigee_alt_km"])
            and round(a["ecc"], 6) == float(b["ecc"])
            and a["bstar"] == float(b["bstar"])
            and all(round(float(a["err"][c]), 5) == float(b[col]) for c, col in
                    enumerate(("err_r_km", "err_s_km", "err_w_km")))
        )
        if not ok:
            bad += 1
            if bad <= 5:
                log(f"  CSV mismatch at row {k}: {a['norad']} vs {b['norad_id']}")
    if bad:
        raise SystemExit(f"{bad} rows differ from the CSV")
    return {"rows": len(rows), "rows_checked": len(rows), "mismatches": 0}


# ------------------------------------------------------ conj: propagate ---
def propagate_grid(sats: list, T_day: int, nt: int, step_s: float, sentinel_km: float):
    """Positions and velocities (float32, TEME) on [T, T + (nt-1) step];
    SGP4 failures become a far-away sentinel so they never flag. Queries and
    context use sentinels of opposite sign: with one shared sentinel, a
    decayed query and a decayed context object (up to 50 context objects per
    full-catalog day fail inside the horizon) sat at distance 0 and flagged a
    "minimum" at every sample. refine_tca rejected all of them (SGP4 error),
    so no edge was ever wrong, but they inflated the flagged/refined counts."""
    from sgp4.api import SatrecArray
    jd = np.full(nt, 2440587.5 + T_day)
    fr = np.arange(nt) * step_s / pf.DAY_S
    r_out = np.empty((len(sats), nt, 3), np.float32)
    v_out = np.empty((len(sats), nt, 3), np.float32)
    for a in range(0, len(sats), SAT_CHUNK):
        e, r, v = SatrecArray(sats[a:a + SAT_CHUNK]).sgp4(jd, fr)
        bad = (e != 0) | ~np.isfinite(r).all(-1)
        r[bad] = sentinel_km
        v[bad] = 0.0
        r_out[a:a + SAT_CHUNK] = r
        v_out[a:a + SAT_CHUNK] = v
    return r_out, v_out


class ConjScanner:
    """Stage 2 coarse scan on the GPU: all (query, sieved candidate, sample)
    triples, local minima of |dr| below the capture radius. Yields one query
    chunk at a time so the ~1e8 flagged minima of a full-catalog day are never
    held at once."""

    def __init__(self, device: str):
        import torch
        self.torch = torch
        self.device = torch.device(device)

    def flagged_minima(self, rq: np.ndarray, rc: np.ndarray, band: np.ndarray,
                       q_order: np.ndarray, cap_km: float):
        torch = self.torch
        dev = self.device
        nt = rq.shape[1]
        cap2 = cap_km * cap_km
        # Time-major on the device, so each time window gathers only the
        # (window x candidates) block it needs: copying a chunk's whole
        # candidate track up front fragmented the 4 GB card across snapshots
        # until WDDM paged to host memory (measured: 5.6x slower on 07-23).
        rq_t = torch.from_numpy(np.ascontiguousarray(rq.transpose(1, 0, 2))).to(dev)
        rc_t = torch.from_numpy(np.ascontiguousarray(rc.transpose(1, 0, 2))).to(dev)
        try:
            yield from self._scan(rq_t, rc_t, band, q_order, cap2, nt)
        finally:
            del rq_t, rc_t
            torch.cuda.empty_cache()

    def _scan(self, rq_t, rc_t, band, q_order, cap2, nt):
        torch = self.torch
        dev = self.device
        inf = torch.tensor(float("inf"), device=dev)
        for a in range(0, len(q_order), QUERY_CHUNK):
            qs = q_order[a:a + QUERY_CHUNK]
            m = band[qs]
            cols = np.flatnonzero(m.any(0))
            if len(cols) == 0:
                continue
            mt = torch.from_numpy(m[:, cols]).to(dev)
            qs_g = torch.from_numpy(qs).to(dev)
            cols_g = torch.from_numpy(cols).to(dev)
            w = int(max(8, min(nt, GPU_ELEMENT_BUDGET // (len(qs) * len(cols)))))
            out_q, out_c, out_t = [], [], []
            for t0 in range(0, nt, w):
                t1 = min(nt, t0 + w)
                lo, hi = max(0, t0 - 1), min(nt, t1 + 1)
                Qw = rq_t[lo:hi].index_select(1, qs_g)          # (tw, b, 3)
                Cw = rc_t[lo:hi].index_select(1, cols_g)        # (tw, n, 3)
                # |q|^2 + |c|^2 - 2 q.c in float32: ~10 km^2 absolute error,
                # irrelevant against a capture radius of ~490 km; the miss
                # estimate downstream is recomputed from the stored states.
                d2 = ((Qw * Qw).sum(-1)[:, :, None] + (Cw * Cw).sum(-1)[:, None, :]
                      - 2.0 * torch.bmm(Qw, Cw.transpose(1, 2)))
                k0 = t0 - lo
                core = d2[k0:k0 + (t1 - t0)]
                left = d2[k0 - 1:k0 - 1 + (t1 - t0)] if t0 > 0 else torch.cat(
                    [inf.expand(1, *core.shape[1:]), d2[:t1 - t0 - 1]], 0)
                right = d2[k0 + 1:k0 + 1 + (t1 - t0)] if t1 < nt else torch.cat(
                    [d2[k0 + 1:], inf.expand(1, *core.shape[1:])], 0)
                ism = (core < cap2) & (core <= left) & (core <= right) & mt[None]
                idx = ism.nonzero()
                if len(idx):
                    idx = idx.cpu().numpy()
                    out_t.append(idx[:, 0] + t0)
                    out_q.append(qs[idx[:, 1]])
                    out_c.append(cols[idx[:, 2]])
            if out_q:
                yield np.concatenate(out_q), np.concatenate(out_c), np.concatenate(out_t)


def conj_edges(scanner: ConjScanner, T_day: int, ctx_nodes, ctx_tles, q_nodes, q_tles,
               horizon_days: float, stats: dict, margin_km: float = CONJ_LINEAR_MARGIN_KM,
               refine_all_below_km: float | None = None):
    """Conjunction edges context -> query for one snapshot (unique queries).

    Per flagged minimum, a linearised TCA from the sampled states (the closest
    sample is within step/2 of TCA, where relative motion is rectilinear to
    ~0.1 km); minima whose linear step would leave +-step (horizon endpoints)
    are always refined. Per query, minima are refined in order of linearised
    miss until CONJ_K valid approaches are held and the next linearised miss
    exceeds the K-th refined one by more than `margin_km` -- exact for the
    top K as long as the linearised error stays below the margin. An approach
    is valid when its refined miss < screen_threshold_km, relative speed >=
    min_rel_speed_kms and TCA is inside [T, T + horizon]. One edge per
    (query, context object): its closest valid approach.
    `refine_all_below_km` (validation only) refines every minimum with a
    linearised miss below it and records both values.

    Returns (src ctx idx, dst query idx, conj dict for edge_features).
    """
    step = settings.coarse_step_s
    nt = int(horizon_days * pf.DAY_S // step) + 1
    thr = settings.screen_threshold_km
    cap = pf.capture_radius_km(thr, settings.max_rel_speed_kms, step)
    t_a = time.time()
    rc, vc = propagate_grid([t.satrec for t in ctx_tles], T_day, nt, step, -1e6)
    rq, vq = propagate_grid([t.satrec for t in q_tles], T_day, nt, step, 1e6)
    stats["propagate_s"] = stats.get("propagate_s", 0.0) + time.time() - t_a

    band = pf.band_sieve(q_nodes.perigee, q_nodes.apogee, ctx_nodes.perigee,
                         ctx_nodes.apogee, settings.sieve_pad_km)
    band &= q_nodes.norad[:, None] != ctx_nodes.norad[None, :]
    stats["sieve_pairs"] = stats.get("sieve_pairs", 0) + int(band.sum())
    t_b = time.time()
    keep_below = thr + margin_km if refine_all_below_km is None else refine_all_below_km
    parts = []
    for qi, ci, ti in scanner.flagged_minima(rq, rc, band, np.argsort(q_nodes.perigee), cap):
        stats["flagged"] = stats.get("flagged", 0) + len(qi)
        dr = (rc[ci, ti] - rq[qi, ti]).astype(np.float64)
        dv = (vc[ci, ti] - vq[qi, ti]).astype(np.float64)
        vv = np.maximum((dv * dv).sum(1), 1e-12)
        tau_raw = -(dr * dv).sum(1) / vv
        clipped = np.abs(tau_raw) > step
        tau = np.clip(tau_raw, -step, step)
        miss_lin = np.linalg.norm(dr + dv * tau[:, None], axis=1)
        k = (miss_lin < keep_below) | clipped
        parts.append((qi[k], ci[k], T_day + (ti[k] * step + tau[k]) / pf.DAY_S,
                      miss_lin[k], clipped[k]))
    stats["coarse_s"] = stats.get("coarse_s", 0.0) + time.time() - t_b
    if parts:
        qi, ci, tg, ml, cl = (np.concatenate([p[j] for p in parts]) for j in range(5))
    else:
        qi = ci = np.zeros(0, np.int64)
        tg = ml = np.zeros(0)
        cl = np.zeros(0, bool)
    stats["prefiltered"] = stats.get("prefiltered", 0) + len(qi)
    stats["clipped"] = stats.get("clipped", 0) + int(cl.sum())

    t_c = time.time()
    order = np.lexsort((np.where(cl, -1.0, ml), qi))   # by query; clipped first
    qi, ci, tg, ml, cl = qi[order], ci[order], tg[order], ml[order], cl[order]
    bounds = np.flatnonzero(np.r_[True, qi[1:] != qi[:-1], True]) if len(qi) else [0]
    t_end = T_day + horizon_days
    n_refined = 0
    src, dst, drs, dvs, tcas = [], [], [], [], []
    for g in range(len(bounds) - 1):
        found: dict[int, dict] = {}
        kth = float("inf")
        for k in range(bounds[g], bounds[g + 1]):
            if refine_all_below_km is None and not cl[k] and ml[k] > kth + margin_km:
                break
            c = int(ci[k])
            res = pf.refine_tca(q_tles[int(qi[k])].satrec, ctx_tles[c].satrec, float(tg[k]))
            n_refined += 1
            if res is None:
                continue
            if refine_all_below_km is not None:
                stats.setdefault("validation", []).append(
                    (float(ml[k]), res["miss_km"], res["vrel_kms"], bool(cl[k])))
            if (res["miss_km"] >= thr or res["vrel_kms"] < settings.min_rel_speed_kms
                    or not (T_day <= res["tca_day"] <= t_end)):
                continue
            if c not in found or res["miss_km"] < found[c]["miss_km"]:
                found[c] = res
            if len(found) >= pf.CONJ_K:
                kth = sorted(r["miss_km"] for r in found.values())[pf.CONJ_K - 1]
        q = int(qi[bounds[g]])
        for c, res in sorted(found.items(), key=lambda x: (x[1]["miss_km"], x[0]))[:pf.CONJ_K]:
            d_r, d_v = pf.conj_relative_rsw(res["r_q"], res["v_q"], res["r_c"], res["v_c"])
            src.append(c)
            dst.append(q)
            drs.append(d_r)
            dvs.append(d_v)
            tcas.append(res["tca_day"])
    stats["refined"] = stats.get("refined", 0) + n_refined
    stats["refine_s"] = stats.get("refine_s", 0.0) + time.time() - t_c
    stats["edges"] = stats.get("edges", 0) + len(src)
    conj = {"dr_rsw": np.array(drs).reshape(-1, 3), "dv_rsw": np.array(dvs).reshape(-1, 3),
            "tca_day": np.array(tcas, float), "horizon_days": horizon_days}
    return np.array(src, np.int64), np.array(dst, np.int64), conj


# ------------------------------------------------------------- helpers ---
def expand_edges(ei_u: np.ndarray, ea_u: np.ndarray, inv: np.ndarray, n_u: int):
    """Edges built per unique query TLE -> per pair row (row local index)."""
    if ei_u.shape[1] == 0:
        return np.zeros((2, 0), np.int64), ea_u[:0]
    order = np.argsort(ei_u[1], kind="stable")
    ei_u, ea_u = ei_u[:, order], ea_u[order]
    cnt = np.bincount(ei_u[1], minlength=n_u)
    ptr = np.r_[0, np.cumsum(cnt)]
    lens = cnt[inv]
    starts = ptr[inv]
    tot = int(lens.sum())
    pos = np.repeat(starts - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(tot)
    rows = np.repeat(np.arange(len(inv)), lens)
    return np.vstack([ei_u[0][pos], rows]), ea_u[pos]


def _pct(a, qs=(0, 50, 90, 100)):
    a = np.asarray(a)
    if len(a) == 0:
        return {}
    return {f"p{q}": float(np.percentile(a, q)) for q in qs}


# ---------------------------------------------------------------- main ---
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_common.TRAINING_DATA_DIR / "graph_dataset.npz"))
    ap.add_argument("--csv", default=str(_common.TRAINING_DATA_DIR / "error_dataset.csv"))
    ap.add_argument("--no-conj", action="store_true", help="skip conjunction edges")
    ap.add_argument("--conj-horizon-days", type=float, default=settings.horizon_days)
    ap.add_argument("--conj-every", type=int, default=1,
                    help="compute conjunction edges on every Nth snapshot only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-snapshots", type=int, default=0, help="debug: stop early")
    args = ap.parse_args()
    t_start = time.time()
    timings: dict[str, float] = {}

    conn = get_conn()
    detector = ManeuverDetector()
    types = {r["norad_id"]: (r["object_type"] or "UNK")
             for r in conn.execute("SELECT norad_id, object_type FROM objects")}

    # ---- archive and records (one per TLE) --------------------------------
    t0 = time.time()
    series, extra = load_archive(conn)
    all_series = {**series, **extra}
    norads = sorted(all_series)
    offsets, all_tles = {}, []
    for n in norads:
        offsets[n] = len(all_tles)
        all_tles.extend(all_series[n])
    log(f"archive: {len(all_tles)} TLEs, {len(norads)} objects "
        f"({len(series)} with >= 2 TLEs)")
    drag = pf.DragCache()
    records = []
    for o_i, n in enumerate(norads):
        tles = all_series[n]
        steps = step_scores(detector, tles) if len(tles) > 1 else []
        for k, tle in enumerate(tles):
            rec = pf.tle_record(tle, tles[k - 1] if k else None, types.get(n, "UNK"),
                                detector, drag)
            if k and abs(rec["manv_last"] - steps[k - 1]) > 1e-9:
                raise SystemExit(f"maneuver score mismatch {n} step {k}")
            records.append(rec)
        if o_i % 4000 == 0:
            log(f"  records {len(records)}/{len(all_tles)}")
    table = pf.NodeTable.from_records(records)
    timings["records_s"] = time.time() - t0
    log(f"records: {len(table)} in {timings['records_s']:.1f} s "
        f"(drag valid {table.drag_valid.mean():.1%})")

    # ---- pairs, checked against the CSV ----------------------------------
    t0 = time.time()
    rows = build_pairs(series, detector, types, offsets)
    csv_check = check_against_csv(rows, args.csv)
    timings["pairs_s"] = time.time() - t0
    n_rows = len(rows)
    log(f"pairs: {n_rows} rows, identical to the CSV ({timings['pairs_s']:.1f} s)")
    assert n_rows == 67909, n_rows

    r_norad = np.array([r["norad"] for r in rows], np.int64)
    r_type = np.array([pf.type_code(r["type"]) for r in rows], np.int8)
    r_manv = np.array([round(r["manv"], 3) for r in rows])   # CSV value: v2's keep rule
    r_tau = np.array([r["age"] for r in rows])
    r_y = np.array([r["err"] for r in rows])
    r_g = np.array([r["g_old"] for r in rows], np.int64)
    r_i = np.array([r["i"] for r in rows], np.int64)
    r_e0 = np.array([r["epoch_old"] for r in rows])
    r_e1 = np.array([r["epoch_ref"] for r in rows])
    # Regime from the CSV-rounded perigee, exactly what v2's bins saw.
    r_regime = np.array([pf.REGIME_NAMES.index(uncertainty_regime(round(r["perigee"], 2)))
                         for r in rows], np.int8)
    r_regime_raw = np.array([pf.REGIME_NAMES.index(uncertainty_regime(r["perigee"]))
                             for r in rows], np.int8)
    assert np.all(table.epoch_day[r_g] == r_e0)
    r_day = np.floor(r_e0).astype(np.int64)
    days = np.unique(r_day)
    if args.max_snapshots:
        days = days[:args.max_snapshots]

    # ---- space weather ---------------------------------------------------
    # The serving rule exactly (pf.snapshot_weather): D = T - 1, carried back
    # to the latest observed day when D has no usable row. In this archive
    # that happens once: D = 2026-05-09 is an INT (interpolated) row, which
    # contains the 05-10 flux, so snapshot 05-10 uses 05-08.
    sw = pf.SpaceWeatherHistory.from_db(conn)
    weather = {}
    for T in days:
        w = pf.snapshot_weather(conn, float(T), history=sw)
        if w.defaulted or w.trail_days != pf.TRAIL_WINDOW_DAYS:
            raise SystemExit(f"space weather not fully observed for D={pf.day_to_date(w.day)}")
        for d in range(w.day - pf.FIT_WINDOW_DAYS + 1, w.day + 1):
            if d not in sw.rows:
                raise SystemExit(f"fit-window weather missing for {pf.day_to_date(d)}")
        weather[int(T)] = w
    carried = {pf.day_to_date(T).isoformat(): weather[int(T)].carried_days
               for T in days if weather[int(T)].carried_days}
    log(f"space weather: all {len(days)} snapshot days observed "
        f"(D = {pf.day_to_date(days[0] - 1)} .. {pf.day_to_date(days[-1] - 1)}); "
        f"carried back: {carried or 'none'}")

    scanner = None
    if not args.no_conj:
        scanner = ConjScanner(args.device)

    # ---- snapshots -------------------------------------------------------
    buf = {k: [] for k in (
        "ctx_x", "ctx_norad", "ctx_epoch", "ctx_type", "ctx_ei", "ctx_ea",
        "q_x", "q_ei", "q_ea", "q_cj_ei", "q_cj_ea", "q_phys", "q_rowidx")}
    ptr = {k: [0] for k in ("ctx", "ctx_e", "q", "q_e", "q_cj")}
    snap_wx, per_snap = [], []
    conj_stats: dict = {}
    t_graph = t_conj = 0.0
    for s_i, T in enumerate(days):
        T = int(T)
        w = weather[T]
        t0 = time.time()
        ctx = pf.build_context(table, float(T), w)
        rowsel = np.flatnonzero(r_day == T)          # CSV order within the day
        ug, inv = np.unique(r_g[rowsel], return_inverse=True)
        qn = table.take(ug)
        qx_u, qei_u, qea_u = pf.link_queries(ctx, qn)
        qphys_u = pf.query_physics(qn, w)

        # causality, asserted on the real data
        assert np.all(ctx.nodes.epoch_day < T)
        assert np.all(T - ctx.nodes.epoch_day <= pf.CONTEXT_MAX_STALENESS_DAYS)
        assert np.all((qn.epoch_day >= T) & (qn.epoch_day < T + 1))
        assert w.day < T and (w.day not in sw.interpolated or w.carried_days > 0)
        if qei_u.shape[1]:
            assert np.all(ctx.nodes.norad[qei_u[0]] != qn.norad[qei_u[1]])
        if ctx.edge_index.shape[1]:
            assert np.all(ctx.edge_index[0] != ctx.edge_index[1])

        q_ei, q_ea = expand_edges(qei_u, qea_u, inv, len(ug))
        t_graph += time.time() - t0

        cj_ei = np.zeros((2, 0), np.int64)
        cj_ea = np.zeros((0, len(pf.EDGE_FEATURES)), np.float32)
        conj_done = scanner is not None and s_i % args.conj_every == 0 and len(ctx.nodes) > 0
        if conj_done:
            t1 = time.time()
            ctx_tles = [all_tles[g] for g in ctx.source_index]
            q_tles = [all_tles[g] for g in ug]
            cs, cd, conj = conj_edges(scanner, T, ctx.nodes, ctx_tles, qn, q_tles,
                                      args.conj_horizon_days, conj_stats)
            ea = pf.edge_features(ctx.nodes, cs, qn, cd, float(T), conj)
            assert np.all(ctx.nodes.norad[cs] != qn.norad[cd]) if len(cs) else True
            cj_ei, cj_ea = expand_edges(np.vstack([cs, cd]), ea, inv, len(ug))
            t_conj += time.time() - t1

        nc, nq = len(ctx.nodes), len(rowsel)
        buf["ctx_x"].append(ctx.x)
        buf["ctx_norad"].append(ctx.nodes.norad)
        buf["ctx_epoch"].append(ctx.nodes.epoch_day)
        buf["ctx_type"].append(ctx.nodes.type_code.astype(np.int8))
        buf["ctx_ei"].append(ctx.edge_index)
        buf["ctx_ea"].append(ctx.edge_attr)
        buf["q_x"].append(qx_u[inv])
        buf["q_phys"].append(qphys_u[inv])
        buf["q_ei"].append(q_ei)
        buf["q_ea"].append(q_ea)
        buf["q_cj_ei"].append(cj_ei)
        buf["q_cj_ea"].append(cj_ea)
        buf["q_rowidx"].append(rowsel)
        ptr["ctx"].append(ptr["ctx"][-1] + nc)
        ptr["ctx_e"].append(ptr["ctx_e"][-1] + ctx.edge_index.shape[1])
        ptr["q"].append(ptr["q"][-1] + nq)
        ptr["q_e"].append(ptr["q_e"][-1] + q_ei.shape[1])
        ptr["q_cj"].append(ptr["q_cj"][-1] + cj_ei.shape[1])
        snap_wx.append([w.day, w.f107, w.f107_trail81, w.ap, w.ap_prior, w.f107_fit,
                        w.f107_trail81_fit, w.ap_fit, w.t_now_k, w.t_fit_k, w.carried_days])
        deg = np.bincount(q_ei[1], minlength=nq) if nq else np.zeros(0)
        cdeg = np.bincount(cj_ei[1], minlength=nq) if nq else np.zeros(0)
        per_snap.append({
            "day": pf.day_to_date(T).isoformat(), "n_ctx": nc, "n_query": nq,
            "n_query_unique_tle": len(ug), "ctx_edges": int(ctx.edge_index.shape[1]),
            "q_edges": int(q_ei.shape[1]), "q_zero_shell": int((deg == 0).sum()),
            "conj_computed": bool(conj_done), "q_conj_edges": int(cj_ei.shape[1]),
            "q_with_conj": int((cdeg > 0).sum()),
        })
        log(f"[{s_i + 1}/{len(days)}] {pf.day_to_date(T)} ctx {nc} q {nq} "
            f"(uniq {len(ug)}) ctx_e {ctx.edge_index.shape[1]} q_e {q_ei.shape[1]} "
            f"zero_nbr {(deg == 0).mean() if nq else 0:.2f} conj_e {cj_ei.shape[1]} "
            f"t {time.time() - t_start:.0f}s")

    timings["graph_s"] = t_graph
    timings["conj_s"] = t_conj

    # ---- assemble --------------------------------------------------------
    cat = {k: (np.concatenate(v, axis=1 if k.endswith("_ei") else 0) if v else np.zeros(0))
           for k, v in buf.items()}
    rowidx = cat.pop("q_rowidx").astype(np.int64)
    assert len(rowidx) == len(np.unique(rowidx))
    if not args.max_snapshots:
        assert len(rowidx) == n_rows
    for name in ("ctx_x", "ctx_ea", "q_x", "q_ea", "q_cj_ea", "q_phys"):
        assert np.all(np.isfinite(cat[name])), name

    n_q = len(rowidx)
    zero = sum(p["q_zero_shell"] for p in per_snap)
    conj_snaps = [p for p in per_snap if p["conj_computed"]]
    conj_q = sum(p["n_query"] for p in conj_snaps)
    stats = {
        "rows": n_rows, "rows_kept_v2": int((r_manv < detector.threshold).sum()),
        "snapshots": len(days), "queries": n_q,
        "ctx_nodes_total": int(ptr["ctx"][-1]),
        "ctx_size": _pct([p["n_ctx"] for p in per_snap]),
        "query_size": _pct([p["n_query"] for p in per_snap]),
        "ctx_edges_total": int(ptr["ctx_e"][-1]), "q_edges_total": int(ptr["q_e"][-1]),
        "q_edges_per_query_mean": float(ptr["q_e"][-1] / max(n_q, 1)),
        "q_zero_shell_fraction": float(zero / max(n_q, 1)),
        "q_regime_rounded_vs_raw_mismatch": int((r_regime != r_regime_raw).sum()),
        "conj": {
            "computed": scanner is not None,
            "snapshots_with_conj": len(conj_snaps),
            "queries_covered": conj_q,
            "queries_with_conj_edge": sum(p["q_with_conj"] for p in conj_snaps),
            "q_conj_edges_total": int(ptr["q_cj"][-1]),
            **{k: (round(v, 2) if isinstance(v, float) else v)
               for k, v in conj_stats.items() if k != "validation"},
        },
        "csv_check": csv_check,
    }
    meta = {
        "kind": "pigat_graph_dataset", "version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "db": str(settings.db_path.name),
        "node_features": pf.NODE_FEATURES, "edge_features": pf.EDGE_FEATURES,
        "query_physics": pf.QUERY_PHYSICS, "type_names": pf.TYPE_NAMES,
        "regime_names": pf.REGIME_NAMES,
        "snap_weather_fields": ["day", "f107", "f107_trail81", "ap", "ap_prior", "f107_fit",
                                "f107_trail81_fit", "ap_fit", "T_now_K", "T_fit_K",
                                "carried_days"],
        "params": {
            "context_max_staleness_days": pf.CONTEXT_MAX_STALENESS_DAYS,
            "shell_k": pf.SHELL_K, "shell_dperigee_km": pf.SHELL_DPERIGEE_KM,
            "shell_dinc_deg": pf.SHELL_DINC_DEG, "weather_lag_days": pf.WEATHER_LAG_DAYS,
            "trail_window_days": pf.TRAIL_WINDOW_DAYS, "fit_window_days": pf.FIT_WINDOW_DAYS,
            "weather_max_carry_days": pf.WEATHER_MAX_CARRY_DAYS,
            "weather_carried_snapshots": carried,
            "maneuver_threshold": detector.threshold,
        },
        "conj_params": None if scanner is None else {
            "horizon_days": args.conj_horizon_days, "every_nth_snapshot": args.conj_every,
            "coarse_step_s": settings.coarse_step_s,
            "capture_radius_km": pf.capture_radius_km(
                settings.screen_threshold_km, settings.max_rel_speed_kms,
                settings.coarse_step_s),
            "sieve_pad_km": settings.sieve_pad_km,
            "threshold_km": settings.screen_threshold_km,
            "min_rel_speed_kms": settings.min_rel_speed_kms,
            "linear_prefilter_margin_km": CONJ_LINEAR_MARGIN_KM,
            "k": pf.CONJ_K, "refinement": "linearised TCA from sampled states, then "
            "Newton on dr.dv with SGP4 (pigat_features.refine_tca)",
            "attributes_at": "refined TCA",
            "restriction": ("none" if args.conj_every == 1
                            and args.conj_horizon_days == settings.horizon_days
                            else f"horizon {args.conj_horizon_days} d, every "
                            f"{args.conj_every}th snapshot"),
        },
        "stats": stats, "per_snapshot": per_snap,
        "timings_s": {k: round(v, 1) for k, v in timings.items()},
        "row_order": "q_* arrays are grouped by snapshot; q_row indexes the CSV row order",
    }
    timings["total_s"] = time.time() - t_start
    meta["timings_s"]["total_s"] = round(timings["total_s"], 1)

    np.savez_compressed(
        args.out,
        meta_json=np.array(json.dumps(meta)),
        snap_day=days.astype(np.int64), snap_wx=np.array(snap_wx, float),
        ctx_ptr=np.array(ptr["ctx"], np.int64), ctx_x=cat["ctx_x"],
        ctx_norad=cat["ctx_norad"].astype(np.int64), ctx_epoch=cat["ctx_epoch"],
        ctx_type=cat["ctx_type"],
        ctx_e_ptr=np.array(ptr["ctx_e"], np.int64), ctx_ei=cat["ctx_ei"].astype(np.int32),
        ctx_ea=cat["ctx_ea"],
        q_ptr=np.array(ptr["q"], np.int64), q_x=cat["q_x"], q_phys=cat["q_phys"],
        q_e_ptr=np.array(ptr["q_e"], np.int64), q_ei=cat["q_ei"].astype(np.int32),
        q_ea=cat["q_ea"],
        q_cj_ptr=np.array(ptr["q_cj"], np.int64), q_conj_ei=cat["q_cj_ei"].astype(np.int32),
        q_conj_ea=cat["q_cj_ea"],
        q_row=rowidx, q_norad=r_norad[rowidx], q_type=r_type[rowidx],
        q_regime=r_regime[rowidx], q_manv=r_manv[rowidx], q_tau=r_tau[rowidx],
        q_y=r_y[rowidx], q_epoch_old=r_e0[rowidx], q_epoch_ref=r_e1[rowidx],
        q_old_index=r_i[rowidx],
    )
    import os
    size_mb = os.path.getsize(args.out) / 1e6
    log(f"wrote {args.out} ({size_mb:.1f} MB) in {timings['total_s']:.0f} s")
    log(json.dumps({k: v for k, v in stats.items() if k != "csv_check"}, indent=1))


if __name__ == "__main__":
    main()
