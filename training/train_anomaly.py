"""Train the maneuver/anomaly detector and export a frozen artifact.

Model: robust per-regime statistics over per-day element rates between
consecutive TLEs. For each orbit regime (binned by perigee altitude) and
each feature, learn center (median) and scale (1.4826 * MAD). Score at
inference = max robust z across features; the decision threshold is set
from the training score distribution at a target contamination rate.

Most objects never maneuver, so the bulk of pairs defines "quiet" — a
classic unsupervised change-point setup. Everything learned here is data
(medians, scales, threshold); the runtime applies it as a frozen forward
pass.

Usage:  python training/train_anomaly.py [--contamination 0.005]
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import _common
import numpy as np

from app.astro.tle import parse_tle
from app.core.db import get_conn
from app.ml.features import ANOMALY_FEATURES, anomaly_pair_features

REGIME_BINS = [
    ("leo_low", 400.0),
    ("leo", 2000.0),
    ("meo", 20000.0),
    ("geo_high", 1e9),
]


def collect_samples() -> tuple[np.ndarray, np.ndarray]:
    """Returns (features matrix, perigee altitudes) over all history pairs."""
    conn = get_conn()
    ids = [r["norad_id"] for r in conn.execute(
        "SELECT norad_id FROM tle_history GROUP BY norad_id HAVING COUNT(*) >= 3"
    )]
    rows, perigees = [], []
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
        for prev, cur in zip(tles, tles[1:]):
            feats = anomaly_pair_features(prev, cur)
            if feats is None:
                continue
            rows.append([feats[name] for name in ANOMALY_FEATURES])
            perigees.append(feats["perigee_alt_km"])
    return np.array(rows), np.array(perigees)


def robust_stats(x: np.ndarray) -> tuple[list[float], list[float]]:
    center = np.median(x, axis=0)
    mad = np.median(np.abs(x - center), axis=0)
    scale = 1.4826 * mad
    # Floor scales so a feature that is constant in training can't produce
    # infinite z-scores on live data.
    floors = np.array([1e-6, 1e-8, 1e-5, 1e-5, 1e-3])
    scale = np.maximum(scale, floors)
    return center.tolist(), scale.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contamination", type=float, default=0.005,
                    help="expected fraction of pairs that are real events")
    ap.add_argument("--min-samples", type=int, default=300)
    ap.add_argument("--out", default=str(_common.ARTIFACT_DIR / "anomaly_model.json"))
    args = ap.parse_args()

    x, perigee = collect_samples()
    if len(x) < args.min_samples:
        raise SystemExit(
            f"only {len(x)} pairs — need >= {args.min_samples}. Accumulate more "
            "TLE history first (pipeline runs or training/collect_history.py)."
        )
    print(f"{len(x)} consecutive-TLE pairs")

    regimes, all_scores = [], []
    lo = -np.inf
    for name, ceiling in REGIME_BINS:
        mask = (perigee > lo) & (perigee <= ceiling)
        lo = ceiling
        if mask.sum() < 30:
            print(f"  {name}: {mask.sum()} pairs — too few, reusing global stats")
            center, scale = robust_stats(x) if len(x) else ([0] * 5, [1] * 5)
        else:
            center, scale = robust_stats(x[mask])
        regimes.append({
            "name": name,
            "perigee_max_km": ceiling if ceiling < 1e9 else 1000000000,
            "center": [round(v, 10) for v in center],
            "scale": [float(f"{v:.6g}") for v in scale],
            "n_train": int(mask.sum()),
        })
        if mask.any():
            z = np.abs((x[mask] - np.array(center)) / np.array(scale))
            all_scores.append(z.max(axis=1))
        print(f"  {name}: {mask.sum()} pairs")

    scores = np.concatenate(all_scores)
    threshold = float(np.quantile(scores, 1.0 - args.contamination))
    threshold = max(threshold, 4.0)  # never flag inside the robust-normal bulk
    flag_rate = float(np.mean(scores >= threshold))
    print(f"threshold={threshold:.2f}  (train flag rate {flag_rate:.4%})")

    artifact = {
        "kind": "maneuver_anomaly",
        "version": 1,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "tle_history",
        "n_samples": int(len(x)),
        "notes": "Robust per-regime element-rate statistics; score = max robust z. "
                 f"Threshold at the {1 - args.contamination:.3%} quantile of train scores.",
        "features": ANOMALY_FEATURES,
        "regimes": regimes,
        "threshold": round(threshold, 3),
        "metrics": {
            "train_flag_rate": round(flag_rate, 6),
            "contamination_target": args.contamination,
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
