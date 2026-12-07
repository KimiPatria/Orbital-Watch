"""Labelled burns, unlabelled histories, and the event-level score used for all
maneuver detectors (docs/maneuver.md holds the protocol in words).

Burn times come from the operators' raw logs. The benchmark's processed YAML is
wrong in two ways: it adds the 1-based day-of-year to 1 January (every LEO burn a
day late, confirmed against the orbits), and it reads the Fengyun logs' China
Standard Time as UTC (8 h late, by the logs' own label).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import numpy as np

import _labels
from fetch_maneuver_benchmark import DEST, LOGS

from app.astro.tle import parse_tle, parse_tle_text
from app.core.db import get_conn
from app.ml.maneuver_features import series_steps, thin
from app.ml.maneuver_seq import MERGE_DAYS, alarms

# Split by satellite, fixed before any model was trained. The test satellites
# are read once, by `train_maneuver.py test`.
TEST = ["CryoSat-2", "Haiyang-2A", "Fengyun-2F", "Fengyun-2H"]
FOLDS = [["Jason-1", "Fengyun-2D"], ["Jason-2", "Sentinel-6A"],
         ["Jason-3", "SARAL", "Fengyun-2E"], ["TOPEX", "Fengyun-4A"],
         ["Sentinel-3A", "Sentinel-3B"]]
DEV = [s for f in FOLDS for s in f]

# Scoring constants (days).
ADMIT_DAYS = 2.0     # training: a burn may show in any step ending this soon after it
EARLY_DAYS = 1.0     # an alarm may be this early (a TLE's fit can postdate its epoch)
LATE_DAYS = 3.0      # ...or this late


def _burns(sat: str) -> tuple[np.ndarray, np.ndarray]:
    """(Unix days, delta-v m/s or NaN) of every logged burn, sorted."""
    t, dv = [], []
    for ln in (DEST / LOGS[sat]).read_text().splitlines():
        if LOGS[sat].endswith(".fy"):
            m = re.search(r'"(\d{4}-\d\d-\d\dT[\d:]+) CST"', ln)
            if m:
                at = datetime.fromisoformat(m[1]).replace(tzinfo=timezone.utc) - timedelta(hours=8)
                t.append(at.timestamp() / 86400.0)
                dv.append(np.nan)
            continue
        c = ln.split()
        if len(c) < 5:
            continue
        at = datetime(int(c[1]), 1, 1, int(c[3]), int(c[4]), tzinfo=timezone.utc) + timedelta(days=int(c[2]) - 1)
        t.append(at.timestamp() / 86400.0)
        # 15 columns per burn from column 11; 6..8 of them are delta-v
        parts = [np.linalg.norm([float(x) for x in c[i + 6:i + 9]]) for i in range(11, len(c) - 14, 15)]
        dv.append(sum(parts) if parts else np.nan)
    o = np.argsort(t)
    return np.array(t)[o], np.array(dv)[o]


def load_benchmark(sats: list[str]) -> dict[str, dict]:
    out = {}
    for s in sats:
        tles = sorted(parse_tle_text((DEST / f"{s}.tle").read_text()), key=lambda x: x.epoch)
        d = series_steps(thin(tles))
        d["tles"] = thin(tles)
        d["burns"], d["dv"] = _burns(s)
        # score (and train) only where the log is known to be complete
        d["span"] = (d["burns"][0] - 1.0, d["burns"][-1] + LATE_DAYS)
        d["group"] = step_groups(d)
        out[s] = d
    return out


def step_groups(d: dict) -> np.ndarray:
    """Per step: -2 outside the log's coverage, -1 no burn, else a burn-group id.
    A group is every step in which its burn(s) may first show."""
    g = np.full(len(d["t1"]), -1)
    g[(d["t1"] < d["span"][0]) | (d["t0"] > d["span"][1])] = -2
    gid = 0
    for b in d["burns"]:
        k = np.flatnonzero((d["t1"] >= b) & (d["t1"] <= b + ADMIT_DAYS))
        if len(k) == 0:
            continue
        old = g[k][g[k] >= 0]
        g[k] = old[0] if len(old) else gid
        gid += 0 if len(old) else 1
    return g


def events(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Burns merged into events [m,2] (start, end), and each one's delta-v.
    An event no TLE step could show (data gap) is dropped."""
    ev, dv = [], []
    for b, v in zip(d["burns"], d["dv"]):
        if ev and b - ev[-1][1] <= MERGE_DAYS:
            ev[-1][1] = b
            dv[-1] += v
        else:
            ev.append([b, b])
            dv.append(v)
    keep = [bool(np.any((d["t1"] >= a) & (d["t1"] <= z + LATE_DAYS))) for a, z in ev]
    return np.array(ev)[keep], np.array(dv)[keep]


def match(data: dict[str, dict], scores: dict[str, np.ndarray]) -> dict:
    """Pool every satellite's alarms under one threshold and match them to burns.
    Returns alarms (score, hit, block) strongest first, plus event blocks."""
    rows, ev_block, ev_hit, ev_dv, years = [], [], [], [], 0.0
    for si, (s, d) in enumerate(data.items()):
        ev, dv = events(d)
        hit = np.full(len(ev), np.nan)
        inside = (d["t1"] >= d["span"][0]) & (d["t1"] <= d["span"][1])
        sc = np.where(inside, scores[s], np.nan)
        years += np.ptp(d["t1"][inside]) / 365.25
        for k in alarms(d["t1"], sc):
            near = np.flatnonzero((d["t1"][k] >= ev[:, 0] - EARLY_DAYS) & (d["t1"][k] <= ev[:, 1] + LATE_DAYS))
            new = near[np.isnan(hit[near])]
            block = si * 1000 + int(d["t1"][k] // 182.6)
            if len(new):
                hit[new[0]] = sc[k]
                rows.append((sc[k], 1, si * 1000 + int(ev[new[0], 0] // 182.6), si))
            elif len(near) == 0:
                rows.append((sc[k], 0, block, si))
        ev_hit += list(hit)
        ev_dv += list(dv)
        ev_block += [(si * 1000 + int(e // 182.6), si) for e in ev[:, 0]]
    rows.sort(key=lambda r: -r[0])
    a = np.array(rows)
    return {"score": a[:, 0], "hit": a[:, 1], "block": a[:, 2].astype(int), "sat": a[:, 3].astype(int),
            "ev_block": np.array([b for b, _ in ev_block]), "ev_sat": np.array([x for _, x in ev_block]),
            "ev_score": np.array(ev_hit), "ev_dv": np.array(ev_dv), "years": years}


def average_precision(m: dict, w_alarm=None, w_event=None) -> float:
    w = np.ones(len(m["hit"])) if w_alarm is None else w_alarm
    total = len(m["ev_block"]) if w_event is None else w_event.sum()
    tp, fp = np.cumsum(w * m["hit"]), np.cumsum(w * (1 - m["hit"]))
    prec = tp / np.maximum(tp + fp, 1e-12)
    return float(np.sum(prec * w * m["hit"]) / max(total, 1e-12))


def operating_point(m: dict, threshold: float) -> dict:
    on = m["score"] >= threshold
    tp, fp = m["hit"][on].sum(), (1 - m["hit"][on]).sum()
    n = len(m["ev_block"])
    return {"threshold": float(threshold), "events": n, "detected": int(tp), "false_alarms": int(fp),
            "recall": float(tp / n), "precision": float(tp / max(tp + fp, 1)),
            "false_alarms_per_sat_year": float(fp / m["years"])}


def best_f1_threshold(m: dict) -> float:
    tp, fp = np.cumsum(m["hit"]), np.cumsum(1 - m["hit"])
    f1 = 2 * tp / (tp + fp + len(m["ev_block"]))
    return float(m["score"][int(np.argmax(f1))])


def bootstrap_ap(ms: list[dict], n: int = 2000, seed: int = 0) -> np.ndarray:
    """AP of several detectors on the same resampled satellite-half-years [n, len(ms)]."""
    blocks = np.unique(np.concatenate([m["ev_block"] for m in ms] + [m["block"] for m in ms]))
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(ms)))
    for i in range(n):
        w = np.bincount(rng.integers(0, len(blocks), len(blocks)), minlength=len(blocks)).astype(float)
        for j, m in enumerate(ms):
            out[i, j] = average_precision(m, w[np.searchsorted(blocks, m["block"])],
                                          w[np.searchsorted(blocks, m["ev_block"])])
    return out


def load_catalogue(min_tles: int = 30) -> dict[int, dict]:
    """Unlabelled steps of every deep-history object in the local database, with
    its SATCAT type. Debris cannot burn, so it doubles as a false-alarm check."""
    conn = get_conn()
    types = _labels.object_types(conn)
    out = {}
    for (norad,) in [tuple(r) for r in conn.execute(
            "SELECT norad_id FROM tle_history GROUP BY norad_id HAVING COUNT(*) >= ?", (min_tles,))]:
        tles = []
        for r in conn.execute("SELECT line1, line2 FROM tle_history WHERE norad_id=? ORDER BY epoch", (norad,)):
            try:
                tles.append(parse_tle(r["line1"], r["line2"]))
            except Exception:  # noqa: BLE001 -- one bad TLE must not cost the object
                continue
        d = series_steps(thin(tles))
        if len(d["dt"]) >= 10:
            d["type"] = types.get(norad, "UNK")
            d["tles"] = thin(tles)
            out[norad] = d
    return out


def inject_burn(res: np.ndarray, dt: np.ndarray, orb: np.ndarray, k: int, rng) -> None:
    """Add a simulated burn to the residuals of a quiet window, in place, during
    step k. First-order orbit mechanics: a tangential burn changes the semi-major
    axis, so the object drifts along-track until the next TLE absorbs it. A TLE is
    fitted to days of tracking, so part of the change only shows one step later."""
    a = 7000.0 * np.exp(orb[k, 0])
    v, n = np.sqrt(398600.4418 / a), np.sqrt(398600.4418 / a**3)          # km/s, rad/s
    dv = 10 ** rng.uniform(-3.0, 0.5) * 1e-3                               # 1 mm/s .. 3 m/s
    kind = rng.random()
    tang, norm = (0.0, dv) if kind < 0.2 else (dv * rng.choice([-1, 1]), dv * 0.05 * rng.random())
    da, de, dh = 2 * a * tang / v, 2 * a * abs(tang) / v, a * norm / v
    first = 1.0 if rng.random() < 0.4 else rng.random()
    for j, part, tau in ((k, first, rng.random() * dt[k]), (k + 1, 1 - first, None)):
        if j >= len(res) or part == 0.0:
            continue
        tau = dt[j] if tau is None else tau
        ph = rng.uniform(0, 2 * np.pi, 4)
        res[j, 0] += part * da
        for col, x, p in ((1, de, ph[0]), (2, dh, ph[1])):                 # magnitudes add as vectors
            res[j, col] = np.sqrt(max(res[j, col] ** 2 + (part * x) ** 2 + 2 * res[j, col] * part * x * np.cos(p), 0))
        res[j, 3] += part * de * np.cos(ph[2])
        res[j, 4] += part * (-1.5 * n * da * tau * 86400.0 + 2 * de * np.sin(ph[2]))
        res[j, 5] += part * dh * np.sin(ph[3])
