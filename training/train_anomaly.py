"""Train the maneuver/anomaly detector and export a frozen artifact.

Model: robust per-regime statistics over per-day element rates between
consecutive TLEs. For each orbit regime (binned by perigee altitude) and
each feature, learn center (median) and scale (1.4826 * MAD). Element rates
do not move independently — a genuine in-plane burn changes mean motion and
eccentricity together — so the decision score is the robust Mahalanobis
distance over the z vector, using a per-regime correlation matrix estimated
from winsorised data.

The threshold is *measured*, not assumed. Debris and rocket bodies have no
propulsion, so their flag rate is a false-positive rate; the operating point
is the threshold that holds it at --target-fpr. See training/_labels.py for
why that is worth the trouble, and eval_anomaly.py for the full report.

This replaces a v1 scheme that set the threshold at a quantile of the training
score distribution for an assumed contamination rate. Applied to a heavy-tailed
score that produced a threshold of 419, which flagged 0.000% of debris and
0.76% of payloads — a detector that had never been checked against anything.

Usage:  python training/train_anomaly.py [--target-fpr 0.01]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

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

REGIME_BINS = [
    ("leo_low", 400.0),
    ("leo", 2000.0),
    ("meo", 20000.0),
    ("geo_high", 1e9),
]

# A feature that is near-constant in training would otherwise divide by ~0.
SCALE_FLOORS = np.array([1e-6, 1e-8, 1e-5, 1e-5, 1e-3])

# Below this many labeled negatives a regime cannot support its own measured
# threshold, and the global one is used instead. Stated in the artifact rather
# than hidden, because it means the threshold in that regime is extrapolated.
MIN_NEG_FOR_REGIME = 200


def collect_samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (features matrix, perigee altitudes, object types) over all
    consecutive-TLE pairs in the history."""
    conn = get_conn()
    types = _labels.object_types(conn)
    ids = [r["norad_id"] for r in conn.execute(
        "SELECT norad_id FROM tle_history GROUP BY norad_id HAVING COUNT(*) >= 3"
    )]
    rows, perigees, otypes = [], [], []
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
        t = types.get(norad, "UNK")
        for prev, cur in zip(tles, tles[1:]):
            feats = anomaly_pair_features(prev, cur)
            if feats is None:
                continue
            rows.append([feats[name] for name in ANOMALY_FEATURES])
            perigees.append(feats["perigee_alt_km"])
            otypes.append(t)
    return np.array(rows), np.array(perigees), np.array(otypes)


def robust_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(x, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(x - center), axis=0), SCALE_FLOORS)
    return center, scale


def robust_corr(x: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Correlation of the robust z vector, winsorised at 3 so a handful of
    real burns cannot define the 'quiet' correlation structure."""
    z = np.clip((x - center) / scale, -3.0, 3.0)
    c = np.corrcoef(z, rowvar=False)
    c = np.nan_to_num(np.atleast_2d(c), nan=0.0)
    np.fill_diagonal(c, 1.0)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-fpr", type=float, default=0.01,
                    help="allowed flag rate on objects that cannot maneuver")
    ap.add_argument("--min-samples", type=int, default=300)
    ap.add_argument("--out", default=str(_common.ARTIFACT_DIR / "anomaly_model.json"))
    args = ap.parse_args()

    x, perigee, otype = collect_samples()
    if len(x) < args.min_samples:
        raise SystemExit(
            f"only {len(x)} pairs - need >= {args.min_samples}. Accumulate more "
            "TLE history first (pipeline runs or training/collect_history.py)."
        )
    neg, pos_pool = _labels.label_masks(otype)
    print(f"{len(x)} consecutive-TLE pairs  "
          f"({neg.sum()} cannot-maneuver, {pos_pool.sum()} payload, "
          f"{len(x) - neg.sum() - pos_pool.sum()} unknown-type)")
    if neg.sum() < MIN_NEG_FOR_REGIME:
        raise SystemExit(
            f"only {neg.sum()} debris/rocket-body pairs - too few to measure a "
            "false-positive rate. Accumulate more TLE history."
        )

    regimes, scores = [], np.zeros(len(x))
    lo = -np.inf
    for name, ceiling in REGIME_BINS:
        mask = (perigee > lo) & (perigee <= ceiling)
        lo = ceiling
        if mask.sum() < 30:
            print(f"  {name}: {mask.sum()} pairs - too few, reusing global stats")
            src = x
        else:
            src = x[mask]
        center, scale = robust_stats(src)
        corr = robust_corr(src, center, scale)
        if mask.any():
            z = (x[mask] - center) / scale
            scores[mask] = mahalanobis_score(z, corr_inverse(corr))
        regimes.append({
            "name": name,
            "perigee_max_km": ceiling if ceiling < 1e9 else 1000000000,
            "center": [round(float(v), 10) for v in center],
            "scale": [float(f"{v:.6g}") for v in scale],
            "corr": [[round(float(v), 6) for v in row] for row in corr],
            "n_train": int(mask.sum()),
            "n_never_maneuvers": int((mask & neg).sum()),
        })
        print(f"  {name}: {mask.sum()} pairs ({int((mask & neg).sum())} cannot-maneuver)")

    # ---- threshold from a measured false-positive rate ---------------------
    threshold = _labels.threshold_at_fpr(scores[neg], args.target_fpr)
    point = _labels.operating_point(scores, neg, pos_pool, threshold)
    sweep = _labels.sweep(scores, neg, pos_pool)
    print(f"\nthreshold={threshold:.3f} at target FPR {args.target_fpr:.1%}")
    print(f"  measured FPR on debris/rocket bodies : {point['fpr_never_maneuvers']:.3%}")
    print(f"  flag rate on payloads                : {point['flag_rate_payloads']:.3%}")
    print(f"  PU-corrected maneuver prevalence     : {point['prevalence_estimate']:.3%}")
    print(f"  estimated precision of payload flags : {point['precision_estimate']:.1%}")

    # Which regimes have enough negatives for that threshold to mean anything
    # there. Regimes without debris inherit a threshold measured elsewhere.
    unvalidated = [r["name"] for r in regimes if r["n_never_maneuvers"] < MIN_NEG_FOR_REGIME]
    if unvalidated:
        print(f"  NOTE: no measured FPR in {', '.join(unvalidated)} "
              "- threshold there is extrapolated from the populated regimes")

    artifact = {
        "kind": "maneuver_anomaly",
        "version": 2,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "tle_history",
        "n_samples": int(len(x)),
        "notes": "Robust per-regime element-rate statistics; score = robust "
                 "Mahalanobis distance over the z vector. Threshold set from a "
                 "measured false-positive rate on debris and rocket bodies, "
                 "which cannot maneuver.",
        "features": ANOMALY_FEATURES,
        "regimes": regimes,
        "threshold": round(threshold, 3),
        "calibration": "measured_fpr_weak_negatives",
        "target_fpr": args.target_fpr,
        "regimes_without_measured_fpr": unvalidated,
        "metrics": {
            "operating_point": point,
            "sweep": sweep,
            "roc": _labels.roc_points(scores, neg, pos_pool),
            "n_never_maneuvers": int(neg.sum()),
            "n_payloads": int(pos_pool.sum()),
            "score_quantiles": {
                "p50": round(float(np.quantile(scores, 0.5)), 3),
                "p90": round(float(np.quantile(scores, 0.9)), 3),
                "p99": round(float(np.quantile(scores, 0.99)), 3),
            },
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"artifact written: {args.out}")


if __name__ == "__main__":
    main()
