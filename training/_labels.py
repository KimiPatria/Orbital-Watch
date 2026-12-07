"""Weak labels for evaluating the per-step maneuver detector.

Operators publish burn logs for only a handful of satellites (the sequence
detector is trained on 15 of them: docs/maneuver.md), none of them in this
catalogue's deep history. There is, however, a population that *cannot*
maneuver: debris fragments and spent rocket bodies have no propulsion. Every
flag on one of those is a false positive, and the SATCAT already tells us
which objects they are (`objects.object_type`, ingested by services/ingest.py).

That gives a labeled-negative set and an unlabeled mixture, which is the
classic positive-unlabeled setting. Two quantities follow:

    FPR       = P(flag | cannot maneuver)              measured directly
    flag_U    = P(flag | payload)                      measured directly
    prevalence= (flag_U - FPR) / (1 - FPR)             maneuvering fraction
    precision = (flag_U - FPR) / flag_U                of the payload flags

The prevalence correction assumes the detector fires on a quiet payload at the
same rate it fires on debris. That is the load-bearing assumption and it is not
free: debris orbits are not payload orbits, so the estimate is an indication,
not a measurement. It is still enormously better than assuming a contamination
rate outright, which is what set the v1 threshold to 419 and made the detector
inert.
"""
from __future__ import annotations

import numpy as np

# Object types with no propulsion. SATCAT values: PAY / R/B / DEB / UNK.
# UNK is excluded rather than assumed either way.
NEVER_MANEUVERS = ("DEB", "R/B")
CAN_MANEUVER = ("PAY",)

# Operating points swept for the ROC-style table in the artifact.
FPR_TARGETS = (0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def object_types(conn) -> dict[int, str]:
    """NORAD id -> SATCAT object type, for the whole catalog."""
    return {
        r["norad_id"]: (r["object_type"] or "UNK")
        for r in conn.execute("SELECT norad_id, object_type FROM objects")
    }


def label_masks(types: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(cannot-maneuver mask, can-maneuver mask) over a per-sample type array."""
    return np.isin(types, NEVER_MANEUVERS), np.isin(types, CAN_MANEUVER)


def threshold_at_fpr(neg_scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold whose false-positive rate on the never-maneuvers
    population is at most `target_fpr`."""
    if len(neg_scores) == 0:
        raise ValueError("no negative-labeled samples — cannot calibrate a threshold")
    return float(np.quantile(neg_scores, 1.0 - target_fpr, method="higher"))


def operating_point(scores: np.ndarray, neg: np.ndarray, pos_pool: np.ndarray,
                    threshold: float) -> dict:
    """Measured rates and the PU-corrected prevalence at one threshold."""
    fpr = float(np.mean(scores[neg] >= threshold)) if neg.any() else float("nan")
    flag_u = float(np.mean(scores[pos_pool] >= threshold)) if pos_pool.any() else float("nan")
    prevalence = (flag_u - fpr) / max(1.0 - fpr, 1e-9)
    precision = (flag_u - fpr) / flag_u if flag_u > 0 else float("nan")
    return {
        "threshold": round(threshold, 4),
        "fpr_never_maneuvers": round(fpr, 5),
        "flag_rate_payloads": round(flag_u, 5),
        "prevalence_estimate": round(max(prevalence, 0.0), 5),
        "precision_estimate": round(max(precision, 0.0), 5) if flag_u > 0 else None,
    }


def sweep(scores: np.ndarray, neg: np.ndarray, pos_pool: np.ndarray,
          targets: tuple[float, ...] = FPR_TARGETS) -> list[dict]:
    """Operating-point table across target false-positive rates."""
    out = []
    for t in targets:
        thr = threshold_at_fpr(scores[neg], t)
        row = operating_point(scores, neg, pos_pool, thr)
        row["target_fpr"] = t
        out.append(row)
    return out


def roc_points(scores: np.ndarray, neg: np.ndarray, pos_pool: np.ndarray,
               n: int = 60) -> list[dict]:
    """Curve of (FPR on never-maneuvers, flag rate on payloads) for the UI.

    Not a true ROC — the y axis is a flag rate over a mixture, not a recall
    against known positives. Labeled as such wherever it is drawn.
    """
    lo, hi = np.log10(max(np.quantile(scores, 0.50), 1e-3)), np.log10(max(scores.max(), 1.0))
    pts = []
    for thr in np.logspace(lo, hi, n):
        fpr = float(np.mean(scores[neg] >= thr))
        flag_u = float(np.mean(scores[pos_pool] >= thr))
        pts.append({
            "threshold": round(float(thr), 4),
            "fpr": round(fpr, 5),
            "flag_rate": round(flag_u, 5),
        })
    return pts
