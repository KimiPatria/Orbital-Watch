"""Paired comparison of two drag-study runs over the same encounters
(docs/drag-policy.md, follow-up: does PI-GAT's uncertainty certify more?).

Usage:  python training/drag_study_compare.py study_quantile_proxy.json study_pigat_proxy.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import numpy as np
from scipy.stats import binomtest

import _common

OUT = _common.TRAINING_DATA_DIR / "drag_runs"
PC_GATE = 1e-4


def along(row: dict, key: str) -> float:
    return float(json.loads(row[key])[1]) if isinstance(row[key], str) else float(row[key][1])


def best(grid: list[dict]) -> dict | None:
    """The schedule the planner would pick: certified, lowest worst-case Pc."""
    ok = [g for g in grid if g["certified"]]
    return min(ok, key=lambda g: g["pc_worst"]) if ok else None


def main(a_name: str, b_name: str) -> None:
    A = json.loads((OUT / a_name).read_text())
    B = json.loads((OUT / b_name).read_text())
    assert len(A) == len(B), "runs cover different encounters"
    for x, y in zip(A, B):
        assert x["spec"] == y["spec"] and x.get("proxy") == y.get("proxy"), "runs are not paired"
    ca = np.array([best(x["grid"]) is not None for x in A])
    cb = np.array([best(y["grid"]) is not None for y in B])
    a_only, b_only = int((ca & ~cb).sum()), int((cb & ~ca).sum())
    p = binomtest(b_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    print(f"{len(A)} paired encounters. Certified: A ({a_name}) {ca.sum()}, B ({b_name}) {cb.sum()}")
    print(f"  both {int((ca & cb).sum())}, A only {a_only}, B only {b_only}, neither {int((~ca & ~cb).sum())};"
          f" exact McNemar p = {p:.3g}")
    for asset in sorted({x["asset"] for x in A}):
        m = np.array([x["asset"] == asset for x in A])
        print(f"  {asset}: {m.sum()} encounters, A {ca[m].sum()}, B {cb[m].sum()}"
              f" (A only {int((ca & ~cb & m).sum())}, B only {int((cb & ~ca & m).sum())})")
        for name, R in (("A", A), ("B", B)):
            sa = [along(r, "sigma_asset") for r, k in zip(R, m) if k and "sigma_asset" in r]
            so = [along(r, "sigma_object") for r, k in zip(R, m) if k and "sigma_object" in r]
            sc = [r["sigma_along_km"] for r, k in zip(R, m) if k and "sigma_along_km" in r]
            print(f"    {name} median along-track 1-sigma at TCA: asset {np.median(sa):.1f} km,"
                  f" secondary (proxy) {np.median(so):.1f} km, combined {np.median(sc):.1f} km")

    def why(row):
        return Counter(g["fail"] for g in row["grid"]).most_common(1)[0][0] if row["grid"] else "no valid schedule"
    print("  why the other refused, where they disagree:")
    print(f"    A refused, B certified: {dict(Counter(why(x) for x, k in zip(A, cb & ~ca) if k))}")
    print(f"    B refused, A certified: {dict(Counter(why(y) for y, k in zip(B, ca & ~cb) if k))}")

    # The plan only B certifies, scored by A for the same schedule (same grid index).
    worse = []
    for x, y, k in zip(A, B, cb & ~ca):
        if not k:
            continue
        pick = best(y["grid"])
        twin = next((g for g in x["grid"] if g.get("i") == pick.get("i")), None)
        if twin is not None:
            worse.append(twin["pc_worst"])
    if worse:
        w = np.array(worse)
        print(f"  B's plans that A refuses, scored by A: worst-case Pc median {np.median(w):.2g},"
              f" above the {PC_GATE:g} gate for {int((w >= PC_GATE).sum())} of {len(w)}")
    ctx = Counter(y.get("context_mode") for y in B)
    print(f"  B context modes: {dict(ctx)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
