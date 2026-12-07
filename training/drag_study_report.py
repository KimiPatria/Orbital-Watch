"""Summarise training/drag_study.py (decisions in docs/drag-policy.md)."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

import _common

OUT = _common.TRAINING_DATA_DIR / "drag_runs"


def main() -> None:
    rows = json.loads((OUT / "study.json").read_text())
    off, mismatch, n_grid = [], 0, 0
    cert = Counter()
    better, fails = [], Counter()
    for r in rows:
        scan = sorted(r["scan"], key=lambda x: x["d_km"])
        if len(scan) < 2:
            continue
        d = np.array([x["d_km"] for x in scan])
        lp = np.log10(np.maximum([x["pc_worst"] for x in scan], 1e-300))
        ok = np.array([x["certified"] for x in scan])
        for g in r["grid"]:
            if not d[0] <= g["d_km"] <= d[-1]:
                continue
            n_grid += 1
            here = np.interp(g["d_km"], d, lp)
            if max(np.log10(max(g["pc_worst"], 1e-300)), here) > -30:   # both ~0 would agree trivially
                off.append(abs(np.log10(max(g["pc_worst"], 1e-300)) - here))
            near = int(np.argmin(np.abs(d - g["d_km"])))
            # a verdict can only be compared away from the scan's own steps between verdicts
            if (ok[max(near - 1, 0):near + 2] == ok[near]).all() and g["certified"] != ok[near]:
                mismatch += 1
        g_ok = any(x["certified"] for x in r["grid"])
        s_ok = bool(ok.any())
        cert[(g_ok, s_ok)] += 1
        if g_ok and s_ok:
            gb = min(x["pc_worst"] for x in r["grid"] if x["certified"])
            sb = min(x["pc_worst"] for x in scan if x["certified"])
            better.append(np.log10(max(gb, 1e-300)) - np.log10(max(sb, 1e-300)))
        if not s_ok:
            fails[Counter(x["fail"] for x in scan).most_common(1)[0][0]] += 1
    off = np.array(off)
    n = len(rows)
    print(f"{n} flagged encounters, {n_grid} grid schedules compared with the scan")
    print(f"1. one-dimensional: of {len(off)} with a non-negligible Pc, {np.mean(off <= 0.1):.1%} within 0.1 dex of the scan at the same displacement"
          f" (median {np.median(off):.3f}, p99 {np.percentile(off, 99):.3f});"
          f" verdicts differ for {mismatch} of {n_grid}")
    print(f"2. certified: grid {sum(v for k, v in cert.items() if k[0])}, scan {sum(v for k, v in cert.items() if k[1])}"
          f" (grid only {cert[(True, False)]}, scan only {cert[(False, True)]}, neither {cert[(False, False)]})")
    if better:
        b = np.array(better)
        print(f"   where both certify, the grid's best worst-case Pc is higher by median {np.median(b):.2f} dex"
              f" (p90 {np.percentile(b, 90):.2f})")
    print(f"   why the scan could not certify: {dict(fails)}")
    for asset in sorted({r['asset'] for r in rows}):
        sub = [r for r in rows if r["asset"] == asset]
        print(f"   {asset}: {len(sub)} encounters, grid certifies {sum(any(x['certified'] for x in r['grid']) for r in sub)},"
              f" scan {sum(any(x['certified'] for x in r['scan']) for r in sub)}")


if __name__ == "__main__":
    main()
