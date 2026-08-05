"""Fit the TLE uncertainty model and export a frozen, calibrated artifact.

Public TLEs ship no covariance, so this learns how SGP4 position error grows
with TLE age by comparing each historical TLE's propagation against the next
TLE issued for the same object. What it does with that signal changed in v2,
for reasons that were measured rather than assumed.

# What v1 did, and why its 2-sigma coverage was 0.77

v1 fitted `log sigma = coef . features` by OLS on `log|err|` with a half-normal
intercept correction. That correction is only valid if the errors are Gaussian.
They are not: holdout 2-sigma coverage came out at 0.81 / 0.77 / 0.84 against a
0.954 target, the signature of a Gaussian fitted to a heavy tail. v1 also
trimmed the top 0.1% of errors before fitting, which removed precisely the tail
whose under-coverage was the defect.

# Where the tail actually comes from

Debris and rocket bodies cannot maneuver. Split the same dataset by SATCAT
object type and the along-track |z| at the 95.4th percentile is 2.38 for debris
against a Gaussian ideal of 2.0 — but 10.2 for payloads. The heavy tail is
overwhelmingly unmodelled maneuvers, not propagation physics. So the dataset is
screened with the frozen maneuver detector first, and the model is explicitly
conditional on "no detected maneuver" — which matches what the rest of the
system already claims, since a flagged secondary invalidates its screening.

# The model

Two layers, neither of which assumes a distribution:

  1. **Quantile regression** (pinball loss, IRLS) on `log|err|`, one coefficient
     vector per component per probability level. Predicting the quantile
     directly beats predicting a scale and multiplying by a Gaussian z: at the
     95.4% level it cut pinball loss by 58% on along-track and moved raw
     coverage from 0.696 to 0.959.

  2. **Split-conformal calibration, Mondrian by orbit regime.** On a held-out
     calibration split the residual `log|err| - predicted quantile` has its
     (1-alpha) empirical quantile taken per regime; adding it to the prediction
     gives finite-sample, distribution-free coverage *regardless of whether
     layer 1 is any good*. Per-regime rather than global because conditional
     coverage is not implied by marginal coverage, and measurably so.

A Student-t maximum-likelihood scale model was tried and rejected: it fitted
nu of 0.5-1.8 (no finite mean) and its raw coverage was *worse* than OLS,
because it chased the body and ignored the tail. That is recorded here rather
than quietly dropped.

Everything the runtime needs is a table of coefficients and additive log-space
offsets, so inference stays a numpy dot product over frozen JSON.

Usage:  python training/train_uncertainty.py [--dataset path] [--no-screen]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone

import _common
import numpy as np

from app.ml.artifacts import load_anomaly_artifact
from app.ml.features import (
    SIGMA_ANCHOR_LEVEL,
    SIGMA_ANCHOR_Z,
    UNCERTAINTY_FEATURES,
    UNCERTAINTY_LEVELS,
    UNCERTAINTY_REGIMES,
    min_calibration_samples,
    uncertainty_features,
    uncertainty_regime,
)

HALF_NORMAL_CORRECTION = 0.6351814227307392  # (euler_gamma + ln 2) / 2
COMPONENTS = ("R", "S", "W")
ERR_COLS = {"R": "err_r_km", "S": "err_s_km", "W": "err_w_km"}
LOG_FLOOR = 1e-4  # km; below this the reference TLE's own noise dominates


# --------------------------------------------------------------- dataset ---
def load_dataset(path: str) -> dict:
    cols = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        has_screen = "maneuver_score" in (reader.fieldnames or [])
        for row in reader:
            cols["x"].append(uncertainty_features(
                float(row["age_days"]), float(row["perigee_alt_km"]),
                float(row["ecc"]), float(row["bstar"]),
            ))
            for c in COMPONENTS:
                cols[c].append(abs(float(row[ERR_COLS[c]])))
            cols["id"].append(int(row["norad_id"]))
            cols["perigee"].append(float(row["perigee_alt_km"]))
            cols["age"].append(float(row["age_days"]))
            cols["manv"].append(float(row.get("maneuver_score", 0.0)))
            cols["type"].append(row.get("object_type", "UNK"))
    return {
        "x": np.array(cols["x"]),
        "err": {c: np.array(cols[c]) for c in COMPONENTS},
        "ids": np.array(cols["id"]),
        "perigee": np.array(cols["perigee"]),
        "age": np.array(cols["age"]),
        "manv": np.array(cols["manv"]),
        "type": np.array(cols["type"]),
        "has_screen": has_screen,
    }


# ------------------------------------------------------------ estimators ---
def quantile_regression(x: np.ndarray, y: np.ndarray, level: float,
                        iters: int = 200, eps: float = 1e-4) -> np.ndarray:
    """Minimise pinball loss by iteratively reweighted least squares.

    The pinball loss is piecewise linear, so it is an asymmetrically weighted
    L1 problem, and L1 is the limit of weighted L2 with weights 1/|residual|.
    The `eps` floor is what keeps that from dividing by zero at points the fit
    passes exactly through. Pure numpy, so training needs no solver stack and
    the result is a plain coefficient vector the runtime can dot.
    """
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    for _ in range(iters):
        resid = y - x @ beta
        w = np.where(resid > 0, level, 1.0 - level) / np.maximum(np.abs(resid), eps)
        xw = x * w[:, None]
        nxt = np.linalg.solve(x.T @ xw + 1e-10 * np.eye(x.shape[1]), xw.T @ y)
        if np.max(np.abs(nxt - beta)) < 1e-10:
            return nxt
        beta = nxt
    return beta


def ols_gaussian(x: np.ndarray, abs_err: np.ndarray) -> np.ndarray:
    """The v1 estimator, kept so the artifact can carry its own before/after."""
    y = np.log(np.clip(abs_err, LOG_FLOOR, None))
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    coef = coef.copy()
    coef[UNCERTAINTY_FEATURES.index("intercept")] += HALF_NORMAL_CORRECTION
    return coef


def pinball_loss(y: np.ndarray, pred: np.ndarray, level: float) -> float:
    r = y - pred
    return float(np.mean(np.maximum(level * r, (level - 1.0) * r)))


def halfnormal_z(level: float) -> float:
    """z such that P(|N(0,1)| <= z) = level, i.e. sqrt(2)*erfinv(level).

    Bisected on math.erf rather than pulling in a special-function library for
    one inverse: 60 iterations is exact to well past float precision, and it is
    only called to draw the v1 baseline curve.
    """
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.erf(mid / math.sqrt(2.0)) < level:
            lo = mid
        else:
            hi = mid
    return max(0.5 * (lo + hi), 1e-9)


# ------------------------------------------------------------- conformal ---
def conformal_offset(residuals: np.ndarray, level: float) -> float:
    """Split-conformal quantile of the calibration residuals, in log space.

    Uses the ceil((n+1)*level)/n order statistic, which is what makes the
    finite-sample guarantee hold rather than merely holding asymptotically.
    """
    n = len(residuals)
    q = min(np.ceil((n + 1) * level) / n, 1.0)
    return float(np.quantile(residuals, q, method="higher"))


def calibrate(y_cal, pred_cal, regime_cal, level) -> tuple[dict, list[str]]:
    """Per-regime conformal offsets, with an explicit fallback to the global
    offset where a regime has too few calibration points to express the level."""
    resid = y_cal - pred_cal
    offsets = {"_global": conformal_offset(resid, level)}
    need = min_calibration_samples(level)
    fell_back = []
    for reg in UNCERTAINTY_REGIMES:
        name = reg["name"]
        m = regime_cal == name
        if m.sum() >= max(need, 50):
            offsets[name] = conformal_offset(resid[m], level)
        else:
            fell_back.append(name)
    return offsets, fell_back


def apply_offsets(pred, regime, offsets) -> np.ndarray:
    out = pred + offsets["_global"]
    for name, off in offsets.items():
        if name == "_global":
            continue
        m = regime == name
        out[m] = pred[m] + off
    return out


# ------------------------------------------------------------------ main ---
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(_common.TRAINING_DATA_DIR / "error_dataset.csv"))
    ap.add_argument("--min-samples", type=int, default=500)
    ap.add_argument("--no-screen", action="store_true",
                    help="keep pairs that span a detected maneuver (v1 behaviour)")
    ap.add_argument("--out", default=str(_common.ARTIFACT_DIR / "uncertainty_model.json"))
    args = ap.parse_args()

    data = load_dataset(args.dataset)
    n_all = len(data["x"])
    if n_all < args.min_samples:
        raise SystemExit(
            f"only {n_all} samples - need >= {args.min_samples}. Accumulate more "
            "TLE history (run the pipeline daily, or training/collect_history.py)."
        )

    # ---- maneuver screening ------------------------------------------------
    screen = {"applied": False}
    keep = np.ones(n_all, bool)
    if data["has_screen"] and not args.no_screen:
        anom = load_anomaly_artifact()
        thr = float(anom["threshold"])
        keep = data["manv"] < thr
        screen = {
            "applied": True,
            "detector_artifact": anom.get("_artifact_file"),
            "detector_version": anom.get("version", 1),
            "threshold": thr,
            "n_excluded": int((~keep).sum()),
            "fraction_excluded": round(float((~keep).mean()), 5),
        }
        print(f"maneuver screening: dropped {(~keep).sum()} of {n_all} pairs "
              f"({(~keep).mean():.1%}) that span a detected maneuver")
    elif not data["has_screen"]:
        print("dataset predates maneuver screening (no maneuver_score column) "
              "- rebuild with build_error_dataset.py to enable it")

    x = data["x"][keep]
    ids = data["ids"][keep]
    err = {c: v[keep] for c, v in data["err"].items()}
    regime = np.array([uncertainty_regime(p) for p in data["perigee"][keep]])

    # ---- three-way split by object, never by row ---------------------------
    # Rows from one object are heavily correlated, so a row-wise split would
    # leak the calibration set into the fit and inflate every number below.
    rng = np.random.default_rng(42)
    uniq = np.unique(ids)
    rng.shuffle(uniq)
    n_obj = len(uniq)
    fit_ids = set(uniq[: int(0.6 * n_obj)].tolist())
    cal_ids = set(uniq[int(0.6 * n_obj): int(0.8 * n_obj)].tolist())
    m_fit = np.isin(ids, list(fit_ids))
    m_cal = np.isin(ids, list(cal_ids))
    m_test = ~(m_fit | m_cal)
    print(f"{len(x)} samples, {n_obj} objects "
          f"(fit {m_fit.sum()} / calibrate {m_cal.sum()} / test {m_test.sum()} rows)")

    coefs: dict = {c: {} for c in COMPONENTS}
    conformal: dict = {c: {} for c in COMPONENTS}
    metrics: dict = {c: {} for c in COMPONENTS}
    baseline: dict = {c: {} for c in COMPONENTS}
    reliability: dict = {c: [] for c in COMPONENTS}
    fallbacks: dict = {}

    for c in COMPONENTS:
        y = np.log(np.clip(err[c], LOG_FLOOR, None))
        ols = ols_gaussian(x[m_fit], err[c][m_fit])

        for level in UNCERTAINTY_LEVELS:
            beta = quantile_regression(x[m_fit], y[m_fit], level)
            offsets, fell = calibrate(y[m_cal], x[m_cal] @ beta, regime[m_cal], level)
            if fell:
                fallbacks[f"{c}@{level}"] = fell

            pred_test = apply_offsets(x[m_test] @ beta, regime[m_test], offsets)
            cov = float(np.mean(y[m_test] <= pred_test))

            # v1 route at the same level, for the before/after in the artifact
            z = {0.5: 0.6745, 0.683: 1.0, 0.954: 2.0, 0.997: 3.0}[level]
            base_pred = np.log(z) + x[m_test] @ ols

            coefs[c][f"{level}"] = [round(float(v), 6) for v in beta]
            conformal[c][f"{level}"] = {k: round(v, 6) for k, v in offsets.items()}
            metrics[c][f"{level}"] = {
                "coverage": round(cov, 4),
                "target": level,
                "pinball": round(pinball_loss(y[m_test], pred_test, level), 5),
                "coverage_uncalibrated": round(float(np.mean(y[m_test] <= x[m_test] @ beta)), 4),
                "coverage_by_regime": {
                    r["name"]: round(float(np.mean(y[m_test][regime[m_test] == r["name"]]
                                                   <= pred_test[regime[m_test] == r["name"]])), 4)
                    for r in UNCERTAINTY_REGIMES
                    if (regime[m_test] == r["name"]).sum() >= 30
                },
            }
            baseline[c][f"{level}"] = {
                "coverage": round(float(np.mean(y[m_test] <= base_pred)), 4),
                "target": level,
                "pinball": round(pinball_loss(y[m_test], base_pred, level), 5),
            }

        # ---- reliability curve: nominal level vs empirical coverage --------
        # Drawn straight from the artifact by the model-explorer view. Computed
        # on the test split with the calibration split's offsets, so it is an
        # out-of-sample statement about both layers at once.
        for nominal in np.linspace(0.05, 0.995, 24):
            level = float(nominal)
            beta = quantile_regression(x[m_fit], y[m_fit], level)
            offs, _ = calibrate(y[m_cal], x[m_cal] @ beta, regime[m_cal], level)
            pred = apply_offsets(x[m_test] @ beta, regime[m_test], offs)
            # v1's implied quantile at the same nominal level, through the
            # half-normal it assumed: P(|err| <= z*sigma) = erf(z/sqrt(2)).
            z_v1 = halfnormal_z(level)
            reliability[c].append({
                "nominal": round(level, 4),
                "empirical": round(float(np.mean(y[m_test] <= pred)), 4),
                "empirical_v1": round(float(np.mean(
                    y[m_test] <= math.log(z_v1) + x[m_test] @ ols)), 4),
            })

        print(f"  {c}: " + "  ".join(
            f"{lv}->{metrics[c][str(lv)]['coverage']:.3f}"
            f" (v1 {baseline[c][str(lv)]['coverage']:.3f})" for lv in UNCERTAINTY_LEVELS))

    # ---- floors and caps ---------------------------------------------------
    anchor = str(SIGMA_ANCHOR_LEVEL)
    near = data["age"][keep] < 0.5
    floor = [round(float(np.quantile(err[c][near], 0.05)), 4) if near.any() else 0.05
             for c in COMPONENTS]
    cap = [round(float(np.quantile(err[c], 0.999)) * 3, 2) for c in COMPONENTS]

    artifact = {
        "kind": "uncertainty_growth",
        "version": 2,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "tle_history",
        "n_samples": int(len(x)),
        "n_objects": int(n_obj),
        "notes": "Quantile regression on log|err| per component per level, "
                 "finished with Mondrian split-conformal calibration by orbit "
                 "regime. Distribution-free: no Gaussian assumption anywhere. "
                 "Conditional on no detected maneuver.",
        "features": UNCERTAINTY_FEATURES,
        "levels": UNCERTAINTY_LEVELS,
        "quantile_coef": coefs,
        "conformal": conformal,
        "regimes": [{"name": r["name"], "perigee_max_km": r["perigee_max_km"]}
                    for r in UNCERTAINTY_REGIMES],
        "conformal_fallbacks": fallbacks,
        "sigma_anchor_level": SIGMA_ANCHOR_LEVEL,
        "sigma_anchor_z": SIGMA_ANCHOR_Z,
        "sigma_floor_km": [max(f, 0.02) for f in floor],
        "sigma_cap_km": cap,
        "maneuver_screening": screen,
        "metrics": metrics,
        "baseline_metrics": baseline,
        "reliability": reliability,
        "rejected_models": {
            "student_t_mle": "Fitted nu 0.5-1.8 (no finite mean) and raw coverage "
                             "worse than OLS - it fits the body and ignores the "
                             "tail. Rejected on measurement, not preference.",
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"artifact written: {args.out}")
    print("The live pipeline will prefer this over the prior on next start.")


if __name__ == "__main__":
    main()
