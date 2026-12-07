"""Events for the risk forecaster: ESA's CDM series and this system's own
(protocol: docs/risk-forecast.md)."""
from __future__ import annotations

import csv
import math
from collections import defaultdict

import numpy as np

import _common
from fetch_cdm_dataset import DEST

from app.ml.risk_features import FLOOR, HIGH_RISK, portable_rows

ESA_DIR = DEST / "Collision Avoidance Challenge - Dataset" / "kelvins_competition_data"
OCW_FILE = _common.TRAINING_DATA_DIR / "ocw_cdm_histories.csv"
LEAD_DAYS = 2.0           # inputs are warnings at least this long before closest approach
FINAL_DAYS = 1.0          # the final warning must be this close to it

# Every numeric ESA field: the full feature set reads them all.
_SKIP = {"event_id", "mission_id", "c_object_type", "risk", "true_risk", "time_to_tca"}
_LOG = ("sigma", "span", "obs", "rms", "area_over_mass", "sedr", "det", "miss_distance",
        "mahalanobis", "rcs", "time_lastob", "od_span")


def _events(path) -> dict[str, list[dict]]:
    ev: dict[str, list[dict]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ev[r["event_id"]].append(r)
    for v in ev.values():
        v.sort(key=lambda r: -float(r["time_to_tca"]))
    return ev


def full_rows(cdms: list[dict], keys: list[str]) -> np.ndarray:
    """Portable features plus every numeric field, log-scaled where it spans decades."""
    extra = np.full((len(cdms), len(keys)), np.nan)
    for i, c in enumerate(cdms):
        for j, k in enumerate(keys):
            v = c.get(k)
            if v in (None, ""):
                continue
            x = float(v)
            extra[i, j] = math.copysign(math.log10(1 + abs(x)), x) if any(s in k for s in _LOG) else x
    return np.concatenate([portable_rows(cdms), extra], axis=1)


def _sample(eid, inputs, final_risk, mission, keys) -> dict:
    return {"id": eid, "mission": mission, "cdms": inputs, "y": max(final_risk, FLOOR),
            "portable": portable_rows(inputs), "full": full_rows(inputs, keys) if keys else None}


def load_esa(split: str) -> tuple[list[dict], list[str]]:
    """Usable events of ESA's 'train' or official 'test' split, and the full-feature keys."""
    train = _events(ESA_DIR / "train_data.csv")
    keys = [k for k in next(iter(train.values()))[0] if k not in _SKIP]
    out = []
    if split == "train":
        for eid, v in train.items():
            early = [c for c in v if float(c["time_to_tca"]) >= LEAD_DAYS]
            if early and float(v[-1]["time_to_tca"]) <= FINAL_DAYS:
                out.append(_sample(eid, early, float(v[-1]["risk"]), v[0]["mission_id"], keys))
    else:
        truth = {eid: float(v[0]["true_risk"]) for eid, v in _events(ESA_DIR / "test_data_private.csv").items()}
        for eid, v in _events(ESA_DIR / "test_data.csv").items():
            early = [c for c in v if float(c["time_to_tca"]) >= LEAD_DAYS]
            if early:
                out.append(_sample(eid, early, truth[eid], v[0]["mission_id"], keys))
    return out, keys


def esa_series_for_pretraining() -> list[np.ndarray]:
    """Portable rows of every ESA training event, whole: for next-warning pretraining."""
    return [portable_rows(v) for v in _events(ESA_DIR / "train_data.csv").values() if len(v) >= 2]


def load_ocw() -> list[dict]:
    """This system's test events: final update within a day, inputs 2+ days before.
    'pair' groups events of the same two objects for the bootstrap."""
    out = []
    for eid, v in _events(OCW_FILE).items():
        early = [c for c in v if float(c["time_to_tca"]) >= LEAD_DAYS]
        if early and float(v[-1]["time_to_tca"]) <= FINAL_DAYS:
            s = _sample(eid, early, float(v[-1]["risk"]), None, None)
            s["pair"] = f'{v[0]["asset_norad"]}-{v[0]["object_norad"]}'
            out.append(s)
    return out


def high(y) -> np.ndarray:
    return np.asarray(y) >= HIGH_RISK


def official_score(pred: np.ndarray, y: np.ndarray) -> dict:
    """ESA's L = MSE_HR / F2, with predictions below -6 clipped to -6.001."""
    pred = np.where(pred < HIGH_RISK, HIGH_RISK - 0.001, pred)
    hr, ph = high(y), high(pred)
    tp, fp, fn = (hr & ph).sum(), (~hr & ph).sum(), (hr & ~ph).sum()
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f2 = 5 * p * r / max(4 * p + r, 1e-12)
    mse = float(np.mean((pred[hr] - y[hr]) ** 2)) if hr.any() else float("nan")
    return {"L": mse / f2 if f2 > 0 else float("inf"), "mse_hr": mse, "f2": float(f2),
            "precision": float(p), "recall": float(r)}
