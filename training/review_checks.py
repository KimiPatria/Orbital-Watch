"""Post-review checks of the PI-GAT benchmark, on the val and cal splits only.

Part 1 (val): day-clustered re-check of the comparisons.

Why this exists (review findings method-F1/F2, claims-F2): every CI in the
one-shot test benchmark (eval_pigat.py, data/training/pigat_runs/eval.json)
resamples *objects*. Errors of different objects on the same snapshot day are
correlated, and the rows sit on few days, so those intervals are too narrow.
eval.json keeps aggregates only, so a day-clustered test CI would need a
second test forward pass -- which the protocol (docs/pigat-design.md 6.2)
forbids. This script does the re-check where it is allowed: on val, with
object, snapshot-day and two-way (object x day) cluster bootstraps.

Caveat that runs in PI-GAT's disfavour: v2's fit split is fit+val, so on val
v2 (A1) is scored in-sample while PI-GAT is not. A PI-GAT advantage over v2
here is therefore conservative.

Part 2 (cal; review finding method-F3): does the cross-object residual
correlation of Section 6.9 happen *at the same time*? For each same-snapshot
pair (co-shell, random same-regime, conjunction) the partner's residual is
swapped for that partner object's own residual from a snapshot at least 3 days
away. If the correlation survives the swap, it is static similarity of similar
orbits, not simultaneous error. Production model A4_s1, uncorrected sd
normalisation, rank (uniform-score) correlation as in eval_pigat.

No test row is forwarded, scored or indexed: the caches are built from the val
and cal masks and both are asserted disjoint from the test mask.

    backend/.venv/Scripts/python.exe training/review_checks.py [--device cuda:0] [--reps 1000]

Writes data/training/pigat_runs/review_checks.json (committed) and prints a
summary.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

import _common  # noqa: F401  (puts backend/ on sys.path)
import torch

import eval_pigat as ev
import graph_data as gd
import train_pigat as tp

SEL = "0.954"
SEEDS = (0, 1, 2)
SCHEMES = ("object", "snapshot", "twoway")
OUT = ev.RUN_DIR / "review_checks.json"
MIN_GAP_SNAPSHOTS = 3


def _boot_weights(io, is_, co, cs, k, scheme):
    if scheme == "object":
        return co[k][io]
    if scheme == "snapshot":
        return cs[k][is_]
    return co[k][io] * cs[k][is_]


def _wmed(v, w):
    o = np.argsort(v, kind="stable")
    return ev.weighted_median_sorted(v[o], w[o].astype(np.int64))


MIN_CLUSTERS_FOR_CI = 5     # fewer snapshot days than this: no day-clustered CI


def _ci(samples, point, ref):
    """Percentile CI; `excludes_ref` says whether it excludes `ref` (0 for a
    difference, 1 for a ratio, the nominal level for a coverage)."""
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
    return {"point": float(point), "lo": lo, "hi": hi, "ref": ref,
            "excludes_ref": bool(lo > ref or hi < ref), "reps_finite": int(len(s))}


def time_control(ds, masks, ra, o) -> dict:
    """Part 2 (see module doc): same-snapshot vs partner-from-another-snapshot
    rank correlation on cal, for each pair kind."""
    from app.ml import pigat_nn as pn
    n_rows = ds.n_rows
    z = np.full((n_rows, 3), np.nan)
    sd = np.sqrt(np.diagonal(pn.uncorrected_covariance(o["Sigma"], o["mu"]), 0, 1, 2))
    z[o["rows"]] = o["y"] / sd
    row_si = np.full(n_rows, -1)
    row_si[o["rows"]] = o["si"]
    pairs = ev.pair_sets(ds, masks["cal"], np.random.default_rng(7))
    obj_rows = defaultdict(list)
    for r_, n_ in zip(o["rows"], o["norad"]):
        obj_rows[int(n_)].append(int(r_))
    rng = np.random.default_rng(3)
    u = np.full((n_rows, 3), np.nan)
    for c in range(3):
        ok = np.isfinite(z[:, c])
        u[ok, c] = ev.uniform_scores(z[ok, c])

    def rc(a, b, c):
        x = np.concatenate([u[a, c], u[b, c]])
        y = np.concatenate([u[b, c], u[a, c]])
        return float(np.corrcoef(x, y)[0, 1])

    out = {}
    for kind in ("co_shell", "random_same_snapshot_regime", "conjunction"):
        p = np.asarray(pairs[kind])
        a_s, b_s = [], []
        for ri, rj, s_ in p:
            cand = [r for r in obj_rows[int(ra["norad"][rj])] if abs(row_si[r] - s_) >= MIN_GAP_SNAPSHOTS]
            if cand:
                a_s.append(ri)
                b_s.append(cand[rng.integers(0, len(cand))])
        a_s, b_s = np.array(a_s, int), np.array(b_s, int)
        _, cnt = np.unique(p[:, 2], return_counts=True)
        d = {"n_pairs": int(len(p)), "n_swapped": int(len(a_s)),
             "n_snapshots": int(len(cnt)), "top_snapshot_share": float(cnt.max() / cnt.sum()),
             "n_distinct_object_pairs": len({tuple(sorted((int(ra["norad"][i]), int(ra["norad"][j]))))
                                             for i, j, _ in p})}
        for c, name in enumerate("RSW"):
            d[name] = {"same_snapshot": rc(p[:, 0], p[:, 1], c),
                       "partner_other_snapshot": rc(a_s, b_s, c) if len(a_s) > 2 else None}
        out[kind] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    dev = tp.resolve_device(args.device)
    t_all = time.perf_counter()

    ds = gd.load_graph_dataset()
    ra = gd.row_arrays(ds)
    masks = gd.v2_split_masks(ra["norad"], ra["manv"])
    assert not np.any(masks["val"] & masks["test"]) and not np.any(masks["cal"] & masks["test"])
    val = ev.SplitCache(ds, masks["val"], dev, conj=True)
    cal = ev.SplitCache(ds, masks["cal"], dev, conj=True)
    meta = val.meta
    rows = meta["rows"]
    assert not np.any(masks["test"][rows]) and not np.any(masks["test"][cal.meta["rows"]])

    # ---- per-row log det and joint coverage at 0.954, every arm/seed ----
    per: dict[str, dict] = {}
    for arm in ("A2", "A4", "A5", "A6"):
        for s in SEEDS:
            name = f"{arm}_s{s}"
            art = json.loads((ev.RUN_DIR / f"{name}.json").read_text(encoding="utf-8"))
            model, _ = ev.torch_model(art, dev)
            o = ev.forward_cache(model, val, conj=tp.ARMS[arm]["conj"])
            sc = ev.set_scores(o, art["conformal"]["uncorrected"], "uncorrected")
            per[name] = {"ld": sc["lv"][SEL]["ld"], "cov": sc["lv"][SEL]["jcov"].astype(float)}
            if arm == "A4":
                oi = ev.forward_cache(model, val, isolated=True)
                sci = ev.set_scores(oi, art["conformal_isolated"]["uncorrected"], "uncorrected")
                per[f"A7_s{s}"] = {"ld": sci["lv"][SEL]["ld"], "cov": sci["lv"][SEL]["jcov"].astype(float)}
                if s == 1:
                    o_cal_prod = ev.forward_cache(model, cal, conj=False)
            del model
    gpu_peak = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1) if dev.type == "cuda" else None

    # v2 (A1) exactly as eval_pigat scores it: nominal sigmas as a diagonal
    # covariance, joint conformal refit on cal.
    v2 = json.loads(ev.V2_PATH.read_text(encoding="utf-8"))
    n_rows = ds.n_rows
    y_all = np.zeros((n_rows, 3))
    bucket_all = np.empty(n_rows, object)
    for s_ in ds:
        y_all[s_.q_row] = s_.q_y
        bucket_all[s_.q_row] = tp.ctx_bucket(s_.n_ctx)
    ra["bucket"] = bucket_all
    vb = ev.v2_block(ra, masks, v2)
    o1_cal = ev.v2_diag_outputs(vb, np.flatnonzero(masks["cal"]), y_all, None, ra)
    o1 = ev.v2_diag_outputs(vb, rows, y_all, meta, ra)
    sc1 = ev.set_scores(o1, tp.conformal_tables(o1_cal)["uncorrected"], "uncorrected")
    a1 = {"ld": sc1["lv"][SEL]["ld"], "cov": sc1["lv"][SEL]["jcov"].astype(float)}

    def seeds(arm, key):
        return [per[f"{arm}_s{s}"][key] for s in SEEDS]

    # ---- clusters ----
    nor, si, bucket = meta["norad"], meta["si"], meta["bucket"]
    uo, io = np.unique(nor, return_inverse=True)
    us, is_ = np.unique(si, return_inverse=True)
    rng = np.random.default_rng(args.seed)
    B = args.reps
    co = np.stack([np.bincount(rng.integers(0, len(uo), len(uo)), minlength=len(uo)) for _ in range(B)])
    cs = np.stack([np.bincount(rng.integers(0, len(us), len(us)), minlength=len(us)) for _ in range(B)])

    def boot(stat, mask=None, ref=0.0):
        """stat(w) -> float, w = per-row weights (bootstrap draw counts).
        Day-clustered schemes are skipped (None) when the rows span fewer than
        MIN_CLUSTERS_FOR_CI snapshot days: a percentile CI over 2 clusters
        describes the resampler, not the data."""
        m = np.ones(len(nor), bool) if mask is None else mask
        point = stat(m.astype(float))
        n_days = len(np.unique(si[m]))
        out = {}
        for scheme in SCHEMES:
            if scheme != "object" and n_days < MIN_CLUSTERS_FOR_CI:
                out[scheme] = None
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                vals = [stat(_boot_weights(io, is_, co, cs, k, scheme) * m) for k in range(B)]
            out[scheme] = _ci(vals, point, ref)
        return out

    def pooled_median_diff(a, b, mask=None):
        """eval.json's statistic: seed-mean of pooled medians, A minus B."""
        la = seeds(a, "ld")
        lb = [a1["ld"]] if b == "A1" else seeds(b, "ld")
        return boot(lambda w: float(np.mean([_wmed(x, w) for x in la])
                                    - np.mean([_wmed(x, w) for x in lb])), mask)

    def paired_median_diff(a, b, mask=None):
        """Row-stable alternative (review F1): median over rows of the paired
        difference of seed-mean log dets."""
        d = np.mean(seeds(a, "ld"), 0) - (a1["ld"] if b == "A1" else np.mean(seeds(b, "ld"), 0))
        return boot(lambda w: _wmed(d, w), mask)

    def coverage(a, mask=None):
        c = a1["cov"] if a == "A1" else np.mean(seeds(a, "cov"), 0)
        return boot(lambda w: float((w * c).sum() / w.sum()), mask, ref=float(SEL))

    def coverage_diff(a, b):
        d = np.mean(seeds(a, "cov"), 0) - a1["cov"]
        return boot(lambda w: float((w * d).sum() / w.sum()))

    dl_v2 = np.mean(seeds("A4", "ld"), 0) - a1["ld"]
    res = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split": "val",
        "level": float(SEL),
        "reps": B,
        "bootstrap_seed": args.seed,
        "device": str(dev),
        "gpu_peak_mb": gpu_peak,
        "note": ("val only (no test row read). v2 (A1) is in-sample on val (its fit split is "
                 "fit+val), so PI-GAT-vs-v2 gaps here are conservative. Clustering: object = "
                 "resample NORAD ids; snapshot = resample snapshot days; twoway = product of "
                 "independent object and day draw counts per row."),
        "n": {"rows": int(len(nor)), "objects": int(len(uo)), "snapshots": int(len(us)),
              "by_bucket": {bk: {"rows": int((bucket == bk).sum()),
                                 "snapshots": int(len(np.unique(si[bucket == bk])))}
                            for bk in tp.BUCKETS}},
        "pigat_vs_v2": {
            "median_paired_volume_ratio": boot(
                lambda w: float(math.exp(0.5 * _wmed(dl_v2, w))), ref=1.0),
            "frac_rows_smaller_than_v2": boot(
                lambda w: float((w * (dl_v2 < 0)).sum() / w.sum()), ref=0.5),
            "pooled_median_logdet_diff": pooled_median_diff("A4", "A1"),
            "joint_coverage_A4": coverage("A4"),
            "joint_coverage_v2": coverage("A1"),
            "joint_coverage_diff_A4_minus_v2": coverage_diff("A4", "A1"),
        },
        "ablations_pooled_median_logdet_diff": {
            f"A4-{b}": pooled_median_diff("A4", b) for b in ("A2", "A5", "A6", "A7")},
        "ablations_paired_median_logdet_diff": {
            f"A4-{b}": paired_median_diff("A4", b) for b in ("A2", "A5", "A6", "A7")},
        "by_bucket_pooled_median_logdet_diff": {
            bk: {f"A4-{b}": pooled_median_diff("A4", b, bucket == bk) for b in ("A2", "A7", "A1")}
            for bk in tp.BUCKETS if (bucket == bk).sum() >= 50},
        "by_bucket_coverage_A4": {
            bk: coverage("A4", bucket == bk) for bk in tp.BUCKETS if (bucket == bk).sum() >= 50},
        "cal_time_control": time_control(ds, masks, ra, o_cal_prod),
        "wall_s": None,
    }
    res["wall_s"] = round(time.perf_counter() - t_all, 1)
    OUT.write_text(json.dumps(ev.jsonable(res), indent=1), encoding="utf-8", newline="\n")

    # ---- summary ----
    def line(label, d):
        return f"{label:44s} " + "  ".join(
            (f"{s[:4]} {d[s]['point']:+.4f} [{d[s]['lo']:+.4f}, {d[s]['hi']:+.4f}]"
             f"{'*' if d[s]['excludes_ref'] else ' '}") if d[s] else f"{s[:4]} {'(too few days)':>27s} "
            for s in SCHEMES)
    print(f"val: {res['n']['rows']} rows, {res['n']['objects']} objects, {res['n']['snapshots']} snapshots; "
          f"gpu peak {gpu_peak} MB; {res['wall_s']} s.  * = CI excludes the reference "
          "(0 for differences, 1 for the ratio, 0.5 for the fraction, 0.954 for coverage)")
    pv = res["pigat_vs_v2"]
    for k, v in pv.items():
        print(line(f"A4 vs v2 {k}", v))
    for k, v in res["ablations_pooled_median_logdet_diff"].items():
        print(line(f"pooled median logdet {k}", v))
    for k, v in res["ablations_paired_median_logdet_diff"].items():
        print(line(f"paired median logdet {k}", v))
    for bk, d in res["by_bucket_pooled_median_logdet_diff"].items():
        n = res["n"]["by_bucket"][bk]
        for k, v in d.items():
            print(line(f"[{bk} {n['rows']}r/{n['snapshots']}d] {k}", v))
    for bk, v in res["by_bucket_coverage_A4"].items():
        print(line(f"[{bk}] A4 joint coverage", v))
    for kind, d in res["cal_time_control"].items():
        print(f"cal {kind:28s} n {d['n_pairs']:6d} ({d['n_snapshots']} snapshots, top one "
              f"{d['top_snapshot_share']:.0%}) | " + " | ".join(
                  f"{c}: same {d[c]['same_snapshot']:+.3f} other {d[c]['partner_other_snapshot']:+.3f}"
                  for c in "RSW") + f"  (swapped n {d['n_swapped']})")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
