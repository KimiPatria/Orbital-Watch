"""Swarm orbit rows + CelesTrak space weather -> features and target (docs/density.md)."""
from __future__ import annotations

import csv
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np

import _common
from app.ml.density_features import FEATURES, feature_rows

RUNS = _common.TRAINING_DATA_DIR / "density_runs"
SW_CSV = _common.TRAINING_DATA_DIR.parent / "cache" / "spaceweather" / "SW-All.csv"
CACHE = RUNS / "dataset.npz"

TRAIN_END = date(2022, 12, 31)
VAL_END = date(2023, 12, 31)          # test: everything after
STORM_AP = 30.0


def _f(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def space_weather() -> dict[date, dict]:
    """Daily F10.7 (observed), centred 81-day mean and Ap, as the app ingests them."""
    out = {}
    with SW_CSV.open() as fh:
        for r in csv.DictReader(fh):
            if r.get("F10.7_DATA_TYPE", "").strip() not in ("OBS", "INT"):
                continue
            f107 = _f(r["F10.7_OBS"])
            if not math.isfinite(f107):
                f107 = _f(r["F10.7_ADJ"])
            out[date.fromisoformat(r["DATE"])] = {
                "f107": f107, "f107_c81": _f(r["F10.7_OBS_CENTER81"]) or f107, "ap": _f(r["AP_AVG"]),
            }
    return out


def build() -> dict:
    sw = space_weather()
    seen, cols = set(), {k: [] for k in ("sat", "t", "alt", "lst", "rho")}
    with (RUNS / "swarm_orbits.csv").open() as fh:
        for r in csv.DictReader(fh):
            key = (r["sat"], r["t_start"])
            if key in seen:                       # a resumed fetch can repeat a file's rows
                continue
            seen.add(key)
            if not 1e-16 < float(r["rho"]) < 1e-9:
                continue                          # ESA's fill value (9.99e32) on a sample flagged nominal
            cols["sat"].append(r["sat"])
            cols["t"].append(float(r["t_mid"]))
            cols["alt"].append(float(r["alt_km"]))
            cols["lst"].append(float(r["lst_asc_h"]))
            cols["rho"].append(float(r["rho"]))
    t = np.array(cols["t"])
    days = [datetime.fromtimestamp(x, timezone.utc).date() for x in t]
    keep, w = [], {k: [] for k in ("f107", "f107_prev", "f107_c81", "ap", "ap_prev", "ap_prev2")}
    for i, d in enumerate(days):
        need = [sw.get(d - timedelta(days=k)) for k in (0, 1, 2)]
        if any(n is None for n in need) or not all(math.isfinite(v) for n in need for v in n.values()):
            continue
        keep.append(i)
        w["f107"].append(need[0]["f107"]); w["f107_prev"].append(need[1]["f107"])
        w["f107_c81"].append(need[0]["f107_c81"])
        w["ap"].append(need[0]["ap"]); w["ap_prev"].append(need[1]["ap"]); w["ap_prev2"].append(need[2]["ap"])
    keep = np.array(keep)
    doy = np.array([(datetime.fromtimestamp(x, timezone.utc) - datetime(datetime.fromtimestamp(x, timezone.utc).year, 1, 1,
                    tzinfo=timezone.utc)).total_seconds() / 86400.0 for x in t[keep]])
    X = feature_rows(np.array(cols["alt"])[keep], doy, np.array(cols["lst"])[keep], *(np.array(w[k]) for k in w))
    rho = np.array(cols["rho"])[keep]
    y = np.log(rho) - X[:, FEATURES.index("log_rho_app")]
    day_ord = np.array([days[i].toordinal() for i in keep])
    return {"X": X, "y": y, "sat": np.array(cols["sat"])[keep], "t": t[keep], "day": day_ord,
            "ap": np.array(w["ap"]), "dropped": len(t) - len(keep)}


def load(rebuild: bool = False) -> dict:
    src = RUNS / "swarm_orbits.csv"
    if CACHE.exists() and not rebuild and CACHE.stat().st_mtime > src.stat().st_mtime:
        z = np.load(CACHE, allow_pickle=False)
        return {k: z[k] for k in z.files}
    d = build()
    np.savez_compressed(CACHE, **d)
    return d


def split(d: dict) -> dict[str, np.ndarray]:
    day = d["day"]
    return {"train": day <= TRAIN_END.toordinal(),
            "val": (day > TRAIN_END.toordinal()) & (day <= VAL_END.toordinal()),
            "test": day > VAL_END.toordinal()}
