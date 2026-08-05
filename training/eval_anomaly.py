"""Evaluate the maneuver detector against a population that cannot maneuver.

The detector had no evaluation at all: its threshold came from an assumed
contamination rate and nothing ever measured a false positive. This script
supplies the missing half, using debris and rocket bodies as weak negatives
(see _labels.py for the construction and its caveats).

It reports three things:

  1. The operating-point sweep — false-positive rate on objects that cannot
     maneuver, flag rate on payloads, and the PU-corrected prevalence.
  2. A score-function comparison: the v1 max-z score against the v2 robust
     Mahalanobis score, at equal false-positive rate. This is the measurement
     the choice between them rests on.
  3. Face validity: which objects the detector actually flags. A detector
     whose top hits are not the constellations that station-keep constantly
     is wrong regardless of what its numbers say.

Usage:  python training/eval_anomaly.py [--artifact path] [--top 15]
"""
from __future__ import annotations

import argparse
import json

import _common
import _labels
import numpy as np

from app.astro.tle import parse_tle
from app.core.db import get_conn
from app.ml.features import (
    ANOMALY_FEATURES,
    anomaly_pair_features,
    corr_inverse,
    mahalanobis_score,
)
from train_anomaly import REGIME_BINS, robust_corr, robust_stats


def collect() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(features, perigee, object type, object name) over all pairs."""
    conn = get_conn()
    meta = {
        r["norad_id"]: ((r["object_type"] or "UNK"), (r["name"] or f"NORAD {r['norad_id']}"))
        for r in conn.execute("SELECT norad_id, object_type, name FROM objects")
    }
    ids = [r["norad_id"] for r in conn.execute(
        "SELECT norad_id FROM tle_history GROUP BY norad_id HAVING COUNT(*) >= 3"
    )]
    rows, per, typ, nm = [], [], [], []
    for norad in ids:
        recs = conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch",
            (norad,),
        ).fetchall()
        tles = []
        for r in recs:
            try:
                tles.append(parse_tle(r["line1"], r["line2"]))
            except Exception:
                continue
        t, name = meta.get(norad, ("UNK", f"NORAD {norad}"))
        for prev, cur in zip(tles, tles[1:]):
            f = anomaly_pair_features(prev, cur)
            if f is None:
                continue
            rows.append([f[k] for k in ANOMALY_FEATURES])
            per.append(f["perigee_alt_km"])
            typ.append(t)
            nm.append(name)
    return np.array(rows), np.array(per), np.array(typ), np.array(nm)


def score_all(x: np.ndarray, perigee: np.ndarray, how: str) -> np.ndarray:
    """Score every pair under either scoring rule, with stats refit per regime
    exactly as training does."""
    out = np.zeros(len(x))
    lo = -np.inf
    for _, ceiling in REGIME_BINS:
        mask = (perigee > lo) & (perigee <= ceiling)
        lo = ceiling
        if not mask.any():
            continue
        src = x[mask] if mask.sum() >= 30 else x
        center, scale = robust_stats(src)
        z = (x[mask] - center) / scale
        if how == "mahalanobis":
            out[mask] = mahalanobis_score(z, corr_inverse(robust_corr(src, center, scale)))
        else:
            out[mask] = np.abs(z).max(axis=1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default=str(_common.ARTIFACT_DIR / "anomaly_model.json"))
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()

    x, perigee, otype, names = collect()
    neg, pos_pool = _labels.label_masks(otype)
    print(f"{len(x)} consecutive-TLE pairs")
    print(f"  cannot maneuver (DEB, R/B): {neg.sum()}")
    print(f"  payloads (unlabeled mixture): {pos_pool.sum()}")
    if neg.sum() < 200:
        raise SystemExit("too few weak negatives to evaluate anything")

    # ---- 1 & 2: sweep, per scoring rule -----------------------------------
    scored = {}
    for how in ("max_z", "mahalanobis"):
        s = score_all(x, perigee, how)
        scored[how] = s
        print(f"\n=== score: {how} ===")
        print(f"  {'target FPR':>11} {'threshold':>10} {'FPR(no-prop)':>13} "
              f"{'flag% payload':>14} {'prevalence':>11} {'precision':>10}")
        for row in _labels.sweep(s, neg, pos_pool):
            prec = row["precision_estimate"]
            print(f"  {row['target_fpr']:>11.1%} {row['threshold']:>10.2f} "
                  f"{row['fpr_never_maneuvers']:>13.2%} {row['flag_rate_payloads']:>14.2%} "
                  f"{row['prevalence_estimate']:>11.2%} "
                  f"{(prec if prec is not None else float('nan')):>10.1%}")

    print("\n=== scoring-rule comparison at equal false-positive rate ===")
    print("  (higher payload flag rate at the same FPR = more real maneuvers found)")
    for target in (0.02, 0.01, 0.005):
        line = f"  FPR={target:.1%}:"
        for how in ("max_z", "mahalanobis"):
            s = scored[how]
            thr = _labels.threshold_at_fpr(s[neg], target)
            p = _labels.operating_point(s, neg, pos_pool, thr)
            line += f"   {how} -> {p['flag_rate_payloads']:.2%} flagged"
        print(line)

    # ---- the shipped artifact's own operating point ------------------------
    try:
        with open(args.artifact, encoding="utf-8") as f:
            art = json.load(f)
    except FileNotFoundError:
        print(f"\n(no artifact at {args.artifact} - skipping shipped-threshold check)")
        return
    how = "mahalanobis" if any(r.get("corr") for r in art["regimes"]) else "max_z"
    s = scored[how]
    thr = float(art["threshold"])
    p = _labels.operating_point(s, neg, pos_pool, thr)
    print(f"\n=== shipped artifact ({art.get('_artifact_file', args.artifact)}) ===")
    print(f"  version {art.get('version', 1)}, scoring {how}, threshold {thr}")
    print(f"  FPR on objects that cannot maneuver : {p['fpr_never_maneuvers']:.3%}")
    print(f"  flag rate on payloads               : {p['flag_rate_payloads']:.3%}")
    print(f"  PU-corrected prevalence             : {p['prevalence_estimate']:.3%}")

    # ---- 3: face validity --------------------------------------------------
    flagged = (s >= thr) & pos_pool
    if flagged.any():
        uniq, counts = np.unique(names[flagged], return_counts=True)
        order = np.argsort(-counts)[: args.top]
        print(f"\n  most-flagged payloads (should be the constellations that "
              f"station-keep):")
        for i in order:
            print(f"    {counts[i]:5d}  {uniq[i]}")
    else:
        print("\n  nothing flagged - the threshold is inert")


if __name__ == "__main__":
    main()
