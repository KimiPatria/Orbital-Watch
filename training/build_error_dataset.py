"""Build the TLE prediction-error dataset for the uncertainty model.

The trick that makes training possible without any covariance data:
for two successive TLEs of the same object, propagate the *older* TLE to
the newer TLE's epoch and compare against the newer TLE's own state.
The newer TLE is the best public estimate of where the object actually
was, so the difference is a usable sample of SGP4-from-stale-TLE error —
at scale, across the whole catalog.

Known bias, stated openly: the reference TLE has its own epoch error
(~hundreds of metres), so samples at very small age measure reference
noise, not growth. The model's sigma floor absorbs this.

Each row also carries the SATCAT object type and a **maneuver score** — the
largest detector score over the consecutive-TLE steps the pair spans. A pair
that brackets a burn does not measure propagation error at all; it measures
the burn. Debris, which cannot maneuver, has an along-track |z| at the 95.4th
percentile of 2.38 against a Gaussian ideal of 2.0, while payloads sit at
10.2 — nearly all of the heavy tail the uncertainty model was fitting is
maneuvers, not propagation physics.

The score is recorded, not acted on: this file stays a faithful record of what
was measured, and train_uncertainty.py owns the policy about what to exclude.

Output: data/training/error_dataset.csv
"""
from __future__ import annotations

import argparse
import csv

import _common
import numpy as np

from app.astro.frames import rsw_matrix
from app.astro.tle import datetime_to_jd, parse_tle
from app.core.db import get_conn
from app.ml.anomaly import ManeuverDetector

MAX_AGE_DAYS = 12.0
MIN_AGE_DAYS = 0.05
MAX_PAIRS_PER_OBJECT = 60


def iter_object_series(conn):
    ids = [r["norad_id"] for r in conn.execute(
        "SELECT norad_id FROM tle_history GROUP BY norad_id HAVING COUNT(*) >= 2"
    )]
    for norad in ids:
        rows = conn.execute(
            "SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch",
            (norad,),
        ).fetchall()
        tles = []
        for r in rows:
            try:
                tles.append(parse_tle(r["line1"], r["line2"]))
            except Exception:
                continue
        if len(tles) >= 2:
            yield norad, tles


def step_scores(detector: ManeuverDetector, tles: list) -> list[float]:
    """Detector score for each consecutive step in the series.

    Scored once per step rather than per pair: a strided pair (i, j) spans
    several steps, and it is contaminated if *any* of them contains a burn.
    """
    out = []
    for prev, cur in zip(tles, tles[1:]):
        r = detector.score_pair(prev, cur)
        out.append(float(r["score"]) if r else 0.0)
    return out


def pairs_for(tles: list) -> list[tuple[int, int]]:
    """Consecutive pairs plus strided longer-gap pairs, capped per object."""
    n = len(tles)
    pairs = [(i, i + 1) for i in range(n - 1)]
    for stride in (3, 6, 12):
        pairs += [(i, i + stride) for i in range(0, n - stride, stride)]
    out = []
    for i, j in pairs:
        age = (tles[j].epoch - tles[i].epoch).total_seconds() / 86400.0
        if MIN_AGE_DAYS <= age <= MAX_AGE_DAYS:
            out.append((i, j))
    return out[:MAX_PAIRS_PER_OBJECT]


def build(out_path) -> tuple[int, int]:
    conn = get_conn()
    detector = ManeuverDetector()
    types = {
        r["norad_id"]: (r["object_type"] or "UNK")
        for r in conn.execute("SELECT norad_id, object_type FROM objects")
    }
    n_rows = n_flagged = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "norad_id", "object_type", "maneuver_score",
            "age_days", "perigee_alt_km", "ecc", "bstar",
            "err_r_km", "err_s_km", "err_w_km",
        ])
        for norad, tles in iter_object_series(conn):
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
                if np.linalg.norm(err_teme) > 2000:  # bogus pair (relaunch, bad TLE)
                    continue
                m = rsw_matrix(r_ref, v_ref)
                err_rsw = m.T @ err_teme
                age = (ref.epoch - old.epoch).total_seconds() / 86400.0
                manv = max(steps[i:j], default=0.0)
                n_flagged += manv >= detector.threshold
                w.writerow([
                    norad, types.get(norad, "UNK"), round(manv, 3),
                    round(age, 5),
                    round(old.perigee_alt_km, 2), round(old.ecc, 6), old.bstar,
                    round(float(err_rsw[0]), 5),
                    round(float(err_rsw[1]), 5),
                    round(float(err_rsw[2]), 5),
                ])
                n_rows += 1
    return n_rows, n_flagged


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(_common.TRAINING_DATA_DIR / "error_dataset.csv"))
    args = ap.parse_args()
    n, flagged = build(args.out)
    print(f"wrote {n} samples to {args.out}")
    print(f"  {flagged} ({flagged / max(n, 1):.1%}) span a detected maneuver "
          "- recorded, not dropped; train_uncertainty.py decides")
