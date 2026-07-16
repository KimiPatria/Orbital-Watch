"""Fit the TLE uncertainty-growth model and export a frozen artifact.

Model: per RSW component, log sigma = coef . features(age, orbit).
Fit by OLS on log|err| with the half-normal intercept correction:
if err ~ N(0, sigma^2) then E[log|err|] = log sigma - (gamma + log 2)/2,
so adding 0.63518... to the fitted intercept recovers log sigma. This
keeps inference a bare dot product (numpy-only, no sklearn at runtime).

Validation is a per-object holdout split (objects, not rows — rows from
one object are heavily correlated) and reports sigma coverage: for a
Gaussian error, |err| <= 1 sigma should hold ~68.3% of the time.

Usage:  python training/train_uncertainty.py [--dataset path] [--min-samples 500]
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone

import _common
import numpy as np

from app.ml.features import UNCERTAINTY_FEATURES, uncertainty_features

HALF_NORMAL_CORRECTION = 0.6351814227307392  # (euler_gamma + ln 2) / 2
COMPONENTS = ("R", "S", "W")
ERR_COLS = {"R": "err_r_km", "S": "err_s_km", "W": "err_w_km"}


def load_dataset(path: str) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    feats, errs, ids = [], {c: [] for c in COMPONENTS}, []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            feats.append(uncertainty_features(
                float(row["age_days"]), float(row["perigee_alt_km"]),
                float(row["ecc"]), float(row["bstar"]),
            ))
            for c in COMPONENTS:
                errs[c].append(abs(float(row[ERR_COLS[c]])))
            ids.append(int(row["norad_id"]))
    return np.array(feats), {c: np.array(v) for c, v in errs.items()}, np.array(ids)


def trim_outliers(x: np.ndarray, err: dict, keep_q: float = 0.999) -> np.ndarray:
    """Mask that drops the extreme tail — maneuvers and bogus TLE pairs
    contaminate the error signal and one bad pair can drag the fit."""
    mask = np.ones(len(x), dtype=bool)
    for c in COMPONENTS:
        mask &= err[c] <= np.quantile(err[c], keep_q)
    return mask


def fit_component(x: np.ndarray, abs_err: np.ndarray) -> np.ndarray:
    y = np.log(np.clip(abs_err, 1e-4, None))
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    coef[UNCERTAINTY_FEATURES.index("intercept")] += HALF_NORMAL_CORRECTION
    return coef


def coverage(x: np.ndarray, abs_err: np.ndarray, coef: np.ndarray, k: float) -> float:
    sigma = np.exp(x @ coef)
    return float(np.mean(abs_err <= k * sigma))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(_common.TRAINING_DATA_DIR / "error_dataset.csv"))
    ap.add_argument("--min-samples", type=int, default=500)
    ap.add_argument("--out", default=str(_common.ARTIFACT_DIR / "uncertainty_model.json"))
    args = ap.parse_args()

    x, err, ids = load_dataset(args.dataset)
    if len(x) < args.min_samples:
        raise SystemExit(
            f"only {len(x)} samples — need >= {args.min_samples}. Accumulate more "
            "TLE history (run the pipeline daily, or training/collect_history.py)."
        )
    keep = trim_outliers(x, err)
    x, ids = x[keep], ids[keep]
    err = {c: v[keep] for c, v in err.items()}

    # Holdout split by object so correlated rows don't leak
    rng = np.random.default_rng(42)
    unique = np.unique(ids)
    holdout_ids = set(rng.choice(unique, size=max(1, len(unique) // 5), replace=False).tolist())
    test = np.isin(ids, list(holdout_ids))
    train = ~test
    print(f"{len(x)} samples, {len(unique)} objects "
          f"({train.sum()} train / {test.sum()} holdout rows)")

    coefs, metrics = {}, {}
    for c in COMPONENTS:
        coef = fit_component(x[train], err[c][train])
        coefs[c] = [round(float(v), 6) for v in coef]
        metrics[c] = {
            "holdout_coverage_1sigma": round(coverage(x[test], err[c][test], coef, 1.0), 4),
            "holdout_coverage_2sigma": round(coverage(x[test], err[c][test], coef, 2.0), 4),
            "target_1sigma": 0.683,
            "target_2sigma": 0.954,
        }
        print(f"  {c}: coef={coefs[c]}  coverage@1s={metrics[c]['holdout_coverage_1sigma']}"
              f"  @2s={metrics[c]['holdout_coverage_2sigma']}")

    # Floors/caps from the data itself: floor at the 5th pct of near-epoch
    # error (reference-TLE noise), cap at the 99.9th pct overall.
    near = x[:, UNCERTAINTY_FEATURES.index("log1p_age_days")] < np.log1p(0.5)
    floor = [round(float(np.quantile(err[c][near], 0.05)), 4) if near.any() else 0.05
             for c in COMPONENTS]
    cap = [round(float(np.quantile(err[c], 0.999)) * 3, 2) for c in COMPONENTS]

    artifact = {
        "kind": "uncertainty_growth",
        "version": 1,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "tle_history",
        "n_samples": int(len(x)),
        "n_objects": int(len(unique)),
        "notes": "Log-linear sigma growth fit on TLE-vs-next-TLE prediction errors. "
                 "OLS on log|err| with half-normal intercept correction.",
        "features": UNCERTAINTY_FEATURES,
        "coef": coefs,
        "sigma_floor_km": [max(f, 0.02) for f in floor],
        "sigma_cap_km": cap,
        "residual_scatter": {c: 0.8 for c in COMPONENTS},
        "metrics": metrics,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"artifact written: {args.out}")
    print("The live pipeline will prefer this over the prior on next start.")


if __name__ == "__main__":
    main()
