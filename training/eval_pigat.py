"""Pre-registered PI-GAT test benchmark (docs/pigat-design.md section 6;
output schema in 6.2).

Everything this file evaluates was frozen before it ran: the arms and seeds
(`data/training/pigat_runs/<arm>_s<seed>.json`), every conformal table (fitted
on `cal` by train_pigat.py), the production choice (A4_s1, chosen on `val`
by the pre-registered rule of 6.1) and the v2 artifact. Nothing here trains,
tunes or re-selects anything. The guards:

* **Hash guard.** Before any test row is read, the sha256 of the production
  artifact, every run JSON, summary.json and the v2 artifact is recorded (and
  written into the output); it is re-checked after the benchmark and at the
  end, and the run aborts if any file changed.
* **The test split is read once.** One process loads the graph dataset, builds
  one device cache of test queries and forwards every arm over it; v2's test
  rows come from the same single read of error_dataset.csv. The split is
  re-derived independently from the CSV (v2's own recipe) and must equal the
  graph-dataset masks row for row.
* **Serving parity on test.** The production arm is scored twice: torch on
  GPU 0 (the path every arm uses) and the backend's numpy `PigatNet` (what the
  API serves). Both sets of numbers are reported.
* `--split val` is a development dry run: the same code on the validation
  split, writing to `--out-dir` only (never to the repo outputs).

Stages:
    bench       arms A0..A7 on test: coverage (marginal/joint, by regime,
                type, context size), sharpness, NLL, mean correction,
                correlations, dT, reliability curves, object-clustered
                bootstrap CIs, cross-object residual correlation
    downstream  FLOCK 4G-15 / STARLINK campaign under v2 and PI-GAT, and the
                Iridium 33 / Cosmos 2251 replay recomputed in memory (DB copy
                in the scratch dir; replay tables are never written)
    all         both; then eval.json, eval.txt and the explorer payload
                backend/ml_artifacts/pigat_report.json

Usage (repo root):
    backend/.venv/Scripts/python.exe training/eval_pigat.py all --scratch <dir>
GPU rule: torch forwards run on cuda:0 (exit if CUDA is unavailable).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

import _common
import graph_data as gd
import pigat_model as pm
import smoke_pigat as sp
import train_pigat as tp
import train_uncertainty as tu
from app.ml import pigat_features as pf
from app.ml import pigat_nn as pn
from app.ml.features import SIGMA_ANCHOR_LEVEL, UNCERTAINTY_LEVELS, uncertainty_regime

RUN_DIR = _common.TRAINING_DATA_DIR / "pigat_runs"
PROD_PATH = _common.ARTIFACT_DIR / "pigat_model.json"
V2_PATH = _common.ARTIFACT_DIR / "uncertainty_model.json"
REPORT_PATH = _common.ARTIFACT_DIR / "pigat_report.json"
CSV_PATH = _common.TRAINING_DATA_DIR / "error_dataset.csv"
LEVELS = [float(x) for x in UNCERTAINTY_LEVELS]
LEVEL_KEYS = [str(x) for x in LEVELS]
SEL = "0.954"
ANCHOR = str(SIGMA_ANCHOR_LEVEL)
REGIMES = list(pf.REGIME_NAMES)
TYPES = ("PAY", "DEB")
BUCKETS = tp.BUCKETS
SETS = ("uncorrected", "corrected")
NEURAL_ARMS = ("A2", "A3", "A4", "A5", "A6")
SEEDS = (0, 1, 2)
PROD_NAME = "A4_s1"
GRID = [round(float(x), 4) for x in np.linspace(0.05, 0.995, 24)]   # v2's reliability grid
CHI = {lk: pn.chi2_3_quantile(L) for L, lk in zip(LEVELS, LEVEL_KEYS)}
LOG2PI = math.log(2.0 * math.pi)
ARM_DESC = {"A0": "SGP4, mu = 0 (RMSE only)",
            "A1": "v2 quantile + conformal (marginal); its nominal sigmas as a diagonal "
                  "Sigma + Mondrian joint conformal on cal (joint / volume)",
            **tp.ARM_DESC}
COMPARISONS = [("A4-A1", "A4", "A1"), ("A4-A3", "A4", "A3"), ("A4-A2", "A4", "A2"),
               ("A4-A6", "A4", "A6"), ("A4-A5", "A4", "A5"), ("A4-A7", "A4", "A7"),
               ("A4_s1-A1", PROD_NAME, "A1")]

# FLOCK 4G-15 / STARLINK worked example (backend/tests/test_campaign.py, README)
ASSET_NORAD, SECONDARY_NORAD = 62678, 57077
ASSET_TLE = ("1 62678U 25009BX  26207.48166227  .00011780  00000+0  40613-3 0  9991",
             "2 62678  97.4010 289.1928 0005630 160.4847 199.6610 15.30140473142552")
SECONDARY_TLE = ("1 57077U 23088AF  26207.55410424 -.00000852  00000+0 -21433-4 0  9992",
                 "2 57077  43.0044  32.2569 0001172 256.8794 103.1927 15.27577643171898")
EVENT_TCA = datetime(2026, 7, 29, 16, 16, 39, tzinfo=timezone.utc)
PLAN_NOW = datetime(2026, 7, 27, 12, 0, 0, tzinfo=timezone.utc)
README_DISPLACEMENT_KM = 39.37
README_V2_SIGMA_KM = 63.4
REPLAY_ID = "iridium33-cosmos2251"

_LOG_PATH: Path | None = None


def log(msg: str) -> None:
    line = f"{datetime.now().strftime('%H:%M:%S')} {msg}".encode("ascii", "replace").decode("ascii")
    print(line, flush=True)
    if _LOG_PATH is not None:
        with open(_LOG_PATH, "a", encoding="ascii", errors="replace") as fh:
            fh.write(line + "\n")


def jsonable(x):
    """numpy -> plain JSON (NaN/inf -> None)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else None
    return x


# ================================================================ guards ==
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def guarded_paths(run_dir: Path = RUN_DIR) -> list[Path]:
    """The frozen inputs: production artifact, every per-run JSON (arms and
    sweep), summary.json and the v2 artifact."""
    runs = sorted(set(run_dir.glob("*_s*.json")) | set(run_dir.glob("sweep_c*.json")))
    return [PROD_PATH, *runs, run_dir / "summary.json", V2_PATH]


class HashGuard:
    """sha256 of every frozen input, recorded before the test split is read
    and re-checked on demand; any change aborts the evaluation."""

    def __init__(self, paths: list[Path], root: Path | None = None):
        self.root = root or _common.REPO_ROOT
        self.paths = [Path(p) for p in paths]
        missing = [str(p) for p in self.paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"frozen inputs missing: {missing}")
        self.recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.ref = self._hashes()
        self.checks: list[dict] = []

    def _key(self, p: Path) -> str:
        try:
            return p.resolve().relative_to(self.root.resolve()).as_posix()
        except ValueError:
            return str(p)

    def _hashes(self) -> dict:
        return {self._key(p): sha256_file(p) for p in self.paths}

    def verify(self, when: str) -> None:
        now = self._hashes()
        changed = sorted(k for k in self.ref if now.get(k) != self.ref[k])
        self.checks.append({"when": when, "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                            "unchanged": not changed})
        if changed:
            raise RuntimeError(f"frozen inputs changed during the evaluation ({when}): {changed}")

    def to_dict(self) -> dict:
        return {"recorded_at": self.recorded_at, "sha256": dict(self.ref), "checks": list(self.checks)}


# ========================================================= statistics ====
def weighted_median_sorted(vs: np.ndarray, ws: np.ndarray) -> float:
    """Median of the multiset where sorted value vs[i] appears ws[i] (integer)
    times; equals np.median on the expanded sample (mean of the two middle
    order statistics when the total is even)."""
    cw = np.cumsum(ws)
    total = int(cw[-1])
    if total <= 0:
        return float("nan")
    k1, k2 = (total - 1) // 2, total // 2
    i1 = int(np.searchsorted(cw, k1, side="right"))
    i2 = int(np.searchsorted(cw, k2, side="right"))
    return 0.5 * (float(vs[i1]) + float(vs[i2]))


def cluster_counts(clusters: np.ndarray, reps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Cluster bootstrap: resample the unique clusters with replacement.
    Returns (inv, counts) with inv[i] = cluster index of row i and
    counts[b, k] = times cluster k was drawn in replicate b."""
    uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
    k = len(uniq)
    rng = np.random.default_rng(seed)
    counts = np.zeros((reps, k), np.float64)
    for b in range(reps):
        counts[b] = np.bincount(rng.integers(0, k, k), minlength=k)
    return inv.reshape(-1), counts


def boot_means(values: np.ndarray, inv: np.ndarray, counts: np.ndarray,
               mask: np.ndarray | None = None) -> np.ndarray:
    """Per-replicate weighted mean of `values` (rows weighted by their
    cluster's draw count), optionally over a row subset."""
    v = np.asarray(values, float)
    m = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
    k = counts.shape[1]
    s = np.bincount(inv[m], weights=v[m], minlength=k)
    n = np.bincount(inv[m], minlength=k).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (counts @ s) / (counts @ n)


def boot_medians(values: np.ndarray, inv: np.ndarray, counts: np.ndarray) -> np.ndarray:
    v = np.asarray(values, float)
    order = np.argsort(v, kind="stable")
    vs, io = v[order], inv[order]
    return np.array([weighted_median_sorted(vs, counts[b, io].astype(np.int64))
                     for b in range(counts.shape[0])])


def ci(samples: np.ndarray, point: float | None = None) -> dict:
    s = np.asarray(samples, float)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        return {"point": point, "lo": None, "hi": None, "reps": 0}
    out = {"point": point, "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5)),
           "boot_mean": float(s.mean()), "boot_sd": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
           "reps": int(len(s))}
    out["frac_gt_0"] = float((s > 0).mean())
    return out


def nll_summary(e: np.ndarray, S: np.ndarray) -> dict:
    """Gaussian NLL per row; mean is a tail statistic (6.1 audit), so the
    median and the 1%-trimmed mean are reported alongside it."""
    m2 = pn.mahalanobis(e, S) ** 2
    nll = 0.5 * m2 + 0.5 * np.linalg.slogdet(S)[1] + 1.5 * LOG2PI
    srt = np.sort(nll)
    cut = int(math.floor(0.99 * len(srt)))
    top10 = srt[-10:].sum() / srt.sum() if srt.sum() != 0 else float("nan")
    return {"mean": float(nll.mean()), "median": float(np.median(nll)),
            "trimmed_mean_1pct": float(srt[:cut].mean()), "top10_share_of_sum": float(top10)}


def gaussian_level_z(level: float) -> float:
    return tu.halfnormal_z(level)       # P(|N(0,1)| <= z) = level


# ============================================================ forwards ===
def torch_model(art: dict, device) -> tuple[pm.PigatModel, float]:
    """Torch model with the artifact's (rounded, served) weights; returns it
    on `device` in eval mode plus its worst golden-vector deviation."""
    cfg = pm.PigatConfig.from_dict(art["config"])
    model = pm.PigatModel(cfg)
    ref = model.state_dict()
    state = {k: np.asarray(art["weights"][k], np.float64).reshape(tuple(ref[k].shape)) for k in ref}
    if set(art["weights"]) != set(ref):
        raise ValueError("artifact weights do not match the model's parameters")
    m64 = pm.float64_copy(model, state)
    outs = pm.torch_outputs(m64, {k: np.asarray(v) for k, v in art["golden"]["inputs"].items()})
    worst = 0.0
    for k, v in art["golden"]["outputs"].items():
        r = np.asarray(v, float)
        worst = max(worst, float((np.abs(outs[k] - r) / np.maximum(np.abs(r), 1e-12)).max(initial=0.0)))
    model.load_state_dict({k: torch.as_tensor(v, dtype=torch.float32) for k, v in state.items()})
    return model.to(device).eval(), worst


class SplitCache:
    """One split's queries, per snapshot, on the device (built once)."""

    def __init__(self, ds: gd.GraphDataset, row_mask: np.ndarray, device, conj: bool):
        self.device = device
        self.items = []
        meta = {k: [] for k in ("rows", "norad", "regime", "type", "tau", "y", "si", "local",
                                "bucket", "n_ctx", "epoch_old", "epoch_ref")}
        for si, s in enumerate(ds):
            qm = row_mask[s.q_row]
            if not qm.any():
                continue
            g = sp.snapshot_tensors(s, device, conj=False, query_mask=qm)
            it = {"si": si, "ctx": (g["ctx_x"], g["ctx_ei"], g["ctx_ea"]), "q_x": g["q_x"],
                  "q_ei": g["q_ei"], "q_ea": g["q_ea"], "tau": g["q_tau"]}
            if conj:
                gc = sp.snapshot_tensors(s, device, conj=True, query_mask=qm)
                it["qc_ei"], it["qc_ea"] = gc["q_ei"], gc["q_ea"]
                del gc
            self.items.append(it)
            sel = np.flatnonzero(qm)
            meta["rows"].append(s.q_row[sel])
            meta["norad"].append(np.asarray(s.q_norad[sel], np.int64))
            meta["regime"].append(np.asarray(s.q_regime[sel]))
            meta["type"].append(np.asarray(s.q_type[sel]))
            meta["tau"].append(np.asarray(s.q_tau[sel], np.float64))
            meta["y"].append(np.asarray(s.q_y[sel], np.float64))
            meta["si"].append(np.full(len(sel), si))
            meta["local"].append(sel)
            meta["bucket"].append(np.full(len(sel), tp.ctx_bucket(s.n_ctx), dtype=object))
            meta["n_ctx"].append(np.full(len(sel), s.n_ctx))
            meta["epoch_old"].append(np.asarray(s.q_epoch_old[sel], np.float64))
            meta["epoch_ref"].append(np.asarray(s.q_epoch_ref[sel], np.float64))
        self.meta = {k: np.concatenate(v) for k, v in meta.items()}
        self.n = len(self.meta["rows"])


@torch.no_grad()
def forward_cache(model: pm.PigatModel, cache: SplitCache, conj: bool = False,
                  isolated: bool = False) -> dict:
    """Eval-mode outputs over a cache: float32 GPU forward, raw head cast to
    float64 and pushed through the serving covariance construction (exactly
    as train_pigat.forward_split)."""
    model.eval()
    dev = cache.device
    raws, dts, gfs = [], [], []
    for it in cache.items:
        if isolated:
            fn, fe = it["q_x"].shape[1], it["q_ea"].shape[1]
            ctx = (torch.zeros((0, fn), device=dev), torch.zeros((2, 0), dtype=torch.int64, device=dev),
                   torch.zeros((0, fe), device=dev))
            ei = torch.zeros((2, 0), dtype=torch.int64, device=dev)
            ea = torch.zeros((0, fe), device=dev)
        else:
            ctx = it["ctx"]
            ei, ea = (it["qc_ei"], it["qc_ea"]) if conj else (it["q_ei"], it["q_ea"])
        h_q = model.encode(ctx[0], ctx[1], ctx[2], it["q_x"], ei, ea)
        raws.append(model.head_raw(h_q, it["tau"]).double().cpu().numpy())
        dT, g_free = model.drag_latents(h_q)
        dts.append(dT.double().cpu().numpy())
        gfs.append(g_free.double().cpu().numpy())
    raw = np.concatenate(raws)
    out = pn.covariance_from_raw(raw, model.cfg.to_dict())
    out.update({"raw": raw, "dT": np.concatenate(dts), "g_free": np.concatenate(gfs)})
    out.update(cache.meta)
    return out


def numpy_forward(art: dict, ds: gd.GraphDataset, row_mask: np.ndarray, meta: dict) -> dict:
    """The serving forward (backend numpy PigatNet, float64) over the same
    rows in the same order as `SplitCache` (production parity on test)."""
    net = pn.PigatNet(art, pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS)
    raws = []
    for s in ds:
        qm = row_mask[s.q_row]
        if not qm.any():
            continue
        sel = np.flatnonzero(qm)
        remap = np.full(s.n_query, -1, np.int64)
        remap[sel] = np.arange(len(sel))
        keep = remap[s.q_ei[1]] >= 0
        q_ei = np.stack([s.q_ei[0, keep], remap[s.q_ei[1, keep]]])
        h_c = net.encode_context(s.ctx_x, s.ctx_ei, s.ctx_ea)
        h_q = net.encode_queries(h_c, s.q_x[sel], q_ei, s.q_ea[keep])
        raws.append(net.head_raw(h_q, np.asarray(s.q_tau[sel], float)))
    raw = np.concatenate(raws)
    out = pn.covariance_from_raw(raw, net.cfg)
    out["raw"] = raw
    out.update(meta)
    return out


# ============================================================= metrics ===
def lookup(tab: dict, key: str, regimes: np.ndarray, lk: str) -> np.ndarray:
    return tp._lookup(tab, key, regimes, lk)


def set_scores(o: dict, tab: dict, name: str) -> dict:
    """Per-row scores of one residual set under its cal-fitted tables."""
    e, S = tp.residual_sets(o)[name]
    reg = o["regime"]
    d = pn.mahalanobis(e, S)
    ms = pn.marginal_scores(e, S)
    logdet = np.linalg.slogdet(S)[1]
    sd = np.sqrt(np.diagonal(S, 0, 1, 2))
    out = {"e": e, "S": S, "d": d, "ms": ms, "logdet": logdet, "sd": sd, "lv": {}}
    for lk in LEVEL_KEYS:
        qj = lookup(tab, "joint", reg, lk)
        qm = lookup(tab, "marginal", reg, lk)
        out["lv"][lk] = {"qj": qj, "jcov": d <= qj, "mcov": ms <= qm,
                         "ld": logdet + 3.0 * np.log(qj ** 2 / CHI[lk]), "hw": sd * qm}
    return out


def group_block(sc: dict, mask: np.ndarray, norad: np.ndarray) -> dict:
    m = np.asarray(mask, bool)
    if not m.any():
        return {"n": 0}
    return {"n": int(m.sum()), "n_objects": int(len(np.unique(norad[m]))),
            "joint_coverage": {lk: float(sc["lv"][lk]["jcov"][m].mean()) for lk in LEVEL_KEYS},
            "marginal_coverage": {lk: [float(v) for v in sc["lv"][lk]["mcov"][m].mean(0)]
                                  for lk in LEVEL_KEYS},
            "median_logdet_0954": float(np.median(sc["lv"][SEL]["ld"][m])),
            "median_halfwidth_0954_km": [float(v) for v in np.median(sc["lv"][SEL]["hw"][m], 0)]}


def groups_of(o: dict) -> dict:
    return {"by_regime": {r: o["regime"] == r for r in REGIMES},
            "by_type": {t: o["type"] == t for t in TYPES},
            "by_bucket": {b: o["bucket"] == b for b in BUCKETS}}


def corr_from_cov(S: np.ndarray) -> np.ndarray:
    sd = np.sqrt(np.diagonal(S, 0, 1, 2))
    return S / (sd[:, :, None] * sd[:, None, :])


def arm_metrics(o: dict, tables: dict) -> tuple[dict, dict]:
    """Every per-arm metric of design section 6 on one forward; returns
    (metrics, per-row arrays used by the bootstrap / reliability)."""
    res = {"n": int(len(o["regime"])), "n_objects": int(len(np.unique(o["norad"])))}
    rows = {}
    grp = groups_of(o)
    for name in SETS:
        sc = set_scores(o, tables[name], name)
        blk = {"joint_coverage": {lk: float(sc["lv"][lk]["jcov"].mean()) for lk in LEVEL_KEYS},
               "marginal_coverage": {lk: [float(v) for v in sc["lv"][lk]["mcov"].mean(0)]
                                     for lk in LEVEL_KEYS},
               "median_logdet": {lk: float(np.median(sc["lv"][lk]["ld"])) for lk in LEVEL_KEYS},
               "median_halfwidth_km": {lk: [float(v) for v in np.median(sc["lv"][lk]["hw"], 0)]
                                       for lk in LEVEL_KEYS},
               "median_logvol_0954": float(np.median(
                   math.log(4.0 * math.pi / 3.0) + 0.5 * sc["lv"][SEL]["ld"]
                   + 1.5 * math.log(CHI[SEL])))}
        for gname, gm in grp.items():
            blk[gname] = {k: group_block(sc, m, o["norad"]) for k, m in gm.items() if m.any()}
        qa = sc["lv"][ANCHOR]["qj"]
        blk["nll_anchor"] = nll_summary(sc["e"], sc["S"] * (qa ** 2 / CHI[ANCHOR])[:, None, None])
        res[name] = blk
        rows[name] = sc
    if "mu" in o:
        y, mu = o["y"], o["mu"]
        res["nll_raw"] = nll_summary(y - mu, o["Sigma"])
        res["mean_correction"] = {
            "rmse_sgp4_km": [float(v) for v in np.sqrt(np.mean(y ** 2, 0))],
            "rmse_corrected_km": [float(v) for v in np.sqrt(np.mean((y - mu) ** 2, 0))],
            "medabs_sgp4_km": [float(v) for v in np.median(np.abs(y), 0)],
            "medabs_corrected_km": [float(v) for v in np.median(np.abs(y - mu), 0)]}
    if "C" in o:
        C = o["C"]
        Cu = corr_from_cov(pn.uncorrected_covariance(o["Sigma"], o["mu"]))
        cr = {}
        for r in ["_global"] + REGIMES:
            m = np.ones(len(C), bool) if r == "_global" else o["regime"] == r
            if m.any():
                cr[r] = {"n": int(m.sum()),
                         **{p: float(np.median(C[m, i, j])) for p, (i, j) in
                            (("RS", (0, 1)), ("RW", (0, 2)), ("SW", (1, 2)))},
                         **{f"{p}_abs_p90": float(np.percentile(np.abs(C[m, i, j]), 90)) for p, (i, j) in
                            (("RS", (0, 1)), ("RW", (0, 2)), ("SW", (1, 2)))},
                         **{f"{p}_uncorrected": float(np.median(Cu[m, i, j])) for p, (i, j) in
                            (("RS", (0, 1)), ("RW", (0, 2)), ("SW", (1, 2)))}}
        res["correlation_median"] = cr
    if "dT" in o:
        res["dT_K"] = {t: tp._q(o["dT"][o["type"] == t]) for t in TYPES}
        res["g_free_kmday2"] = {t: tp._q(o["g_free"][o["type"] == t]) for t in TYPES}
        res["dT_abs_max_K"] = float(np.max(np.abs(o["dT"])))
    return res, rows


def table_check(stored: dict, refit: dict) -> float:
    """Worst relative difference between two 5.1 conformal blocks."""
    worst = 0.0
    for name in SETS:
        for key in ("joint", "marginal"):
            for r, lv in stored[name][key].items():
                for lk, v in lv.items():
                    a, b = np.asarray(v, float), np.asarray(refit[name][key][r][lk], float)
                    worst = max(worst, float((np.abs(a - b) / np.maximum(np.abs(a), 1e-12)).max()))
    return worst


# ================================================================== v2 ===
def v2_block(ds_rows: dict, masks: dict, v2: dict) -> dict:
    """v2 (A1) inputs from the single read of error_dataset.csv: features by
    train_uncertainty.load_dataset, v2's own object split re-derived from the
    CSV (must equal the graph masks), and per-row log quantiles from the
    artifact's (served) coefficients and conformal offsets."""
    data = tu.load_dataset(str(CSV_PATH))
    n = len(data["ids"])
    thr = float(v2["maneuver_screening"]["threshold"])
    keep = data["manv"] < thr
    ids = data["ids"]
    rng = np.random.default_rng(42)
    uniq = np.unique(ids[keep])
    rng.shuffle(uniq)
    k = len(uniq)
    fit_ids, cal_ids = set(uniq[: int(0.6 * k)].tolist()), set(uniq[int(0.6 * k): int(0.8 * k)].tolist())
    test_ids = uniq[int(0.8 * k):]
    m_fit = keep & np.isin(ids, list(fit_ids))
    m_cal = keep & np.isin(ids, list(cal_ids))
    m_test = keep & np.isin(ids, test_ids)               # test taken positively
    if not (np.array_equal(m_test, masks["test"]) and np.array_equal(m_cal, masks["cal"])
            and np.array_equal(m_fit, masks["fit"] | masks["val"])):
        raise RuntimeError("v2 split re-derived from the CSV disagrees with the graph-dataset masks")
    if not np.array_equal(ids, ds_rows["norad"]):
        raise RuntimeError("CSV row order differs from the graph dataset row order")
    regime = np.array([uncertainty_regime(p) for p in data["perigee"]])
    x = data["x"]
    logabs = np.stack([np.log(np.clip(data["err"][c], tu.LOG_FLOOR, None)) for c in tu.COMPONENTS], 1)
    pred = {}
    for lk in LEVEL_KEYS:
        cols = []
        for c in tu.COMPONENTS:
            beta = np.asarray(v2["quantile_coef"][c][lk], float)
            offs = v2["conformal"][c][lk]
            off = np.array([offs.get(r, offs["_global"]) for r in regime])
            cols.append(x @ beta + off)
        pred[lk] = np.stack(cols, 1)
    return {"data": data, "x": x, "regime": regime, "logabs": logabs, "pred": pred,
            "fit": m_fit, "cal": m_cal, "test": m_test, "keep": keep, "threshold": thr,
            "floor": np.asarray(v2["sigma_floor_km"], float), "cap": np.asarray(v2["sigma_cap_km"], float)}


def v2_reproduce(vb: dict, v2: dict, t: np.ndarray) -> dict:
    """Sanity check: the artifact's own test metrics, recomputed. (a) with the
    artifact's rounded coefficients (what is served); (b) refitting
    train_uncertainty's quantile regression + calibrate on v2's fit / cal
    split, which is the computation that produced the stored numbers."""
    la, reg = vb["logabs"], vb["regime"]
    out = {"served_coefficients": {}, "refit": {}}
    worst_a, worst_b = 0.0, 0.0
    for ci_, c in enumerate(tu.COMPONENTS):
        y = la[:, ci_]
        for lk in LEVEL_KEYS:
            L = float(lk)
            stored = v2["metrics"][c][lk]
            cov_a = float(np.mean(y[t] <= vb["pred"][lk][t, ci_]))
            beta = tu.quantile_regression(vb["x"][vb["fit"]], y[vb["fit"]], L)
            offs, _ = tu.calibrate(y[vb["cal"]], vb["x"][vb["cal"]] @ beta, reg[vb["cal"]], L)
            pr = tu.apply_offsets(vb["x"][t] @ beta, reg[t], offs)
            cov_b = float(np.mean(y[t] <= pr))
            by_reg_b = {r: round(float(np.mean(y[t][reg[t] == r] <= pr[reg[t] == r])), 4)
                        for r in REGIMES if (reg[t] == r).sum() >= 30}
            out["served_coefficients"][f"{c}@{lk}"] = {"coverage": cov_a, "stored": stored["coverage"]}
            out["refit"][f"{c}@{lk}"] = {"coverage": round(cov_b, 4), "stored": stored["coverage"],
                                         "by_regime_equal": by_reg_b == stored["coverage_by_regime"]}
            worst_a = max(worst_a, abs(cov_a - stored["coverage"]))
            worst_b = max(worst_b, abs(round(cov_b, 4) - stored["coverage"]))
            if by_reg_b != stored["coverage_by_regime"]:
                worst_b = max(worst_b, max(abs(by_reg_b[r] - stored["coverage_by_regime"].get(r, -9))
                                           for r in by_reg_b))
    out["worst_abs_diff_served"] = worst_a
    out["worst_abs_diff_refit"] = worst_b
    out["reproduced"] = worst_b < 5e-5
    return out


def v2_reliability(vb: dict, v2: dict, t: np.ndarray) -> dict:
    """v2's marginal reliability on the grid exactly as train_uncertainty
    computes it (quantile regression refit per nominal level), checked
    against the curve stored in the artifact."""
    la, reg = vb["logabs"], vb["regime"]
    curves, worst = {}, 0.0
    for ci_, c in enumerate(tu.COMPONENTS):
        y = la[:, ci_]
        emp = []
        for L in GRID:
            beta = tu.quantile_regression(vb["x"][vb["fit"]], y[vb["fit"]], L)
            offs, _ = tu.calibrate(y[vb["cal"]], vb["x"][vb["cal"]] @ beta, reg[vb["cal"]], L)
            pr = tu.apply_offsets(vb["x"][t] @ beta, reg[t], offs)
            emp.append(float(np.mean(y[t] <= pr)))
        curves[c] = emp
        stored = [p["empirical"] for p in v2["reliability"][c]]
        worst = max(worst, max(abs(round(a, 4) - b) for a, b in zip(emp, stored)))
    return {"marginal": curves, "worst_abs_diff_vs_artifact": worst}


def v2_native_metrics(vb: dict, rows: np.ndarray, groups: dict, norad: np.ndarray,
                      clip: bool = False) -> dict:
    """A1 marginal coverage under its own per-level quantiles (rows in cache
    order). `clip` applies the serving floor / cap (quantile_rsw_km)."""
    la = vb["logabs"][rows]
    res = {}
    cov = {}
    for lk in LEVEL_KEYS:
        pr = vb["pred"][lk][rows]
        if clip:
            pr = np.log(np.clip(np.exp(pr), vb["floor"], vb["cap"]))
        cov[lk] = la <= pr
    res["marginal_coverage"] = {lk: [float(v) for v in cov[lk].mean(0)] for lk in LEVEL_KEYS}
    res["median_quantile_km"] = {lk: [float(v) for v in np.median(np.exp(vb["pred"][lk][rows]), 0)]
                                 for lk in LEVEL_KEYS}
    for gname, gm in groups.items():
        res[gname] = {}
        for k, m in gm.items():
            if m.any():
                res[gname][k] = {"n": int(m.sum()), "n_objects": int(len(np.unique(norad[m]))),
                                 "marginal_coverage": {lk: [float(v) for v in cov[lk][m].mean(0)]
                                                       for lk in LEVEL_KEYS},
                                 "median_quantile_0954_km": [float(v) for v in np.median(
                                     np.exp(vb["pred"][SEL][rows][m]), 0)]}
    return res


def v2_diag_outputs(vb: dict, rows: np.ndarray, y_all: np.ndarray, meta: dict | None,
                    ra: dict, clip: bool = False) -> dict:
    """A1 as a covariance: diag(sigma_nominal^2), sigma = the v2 0.683
    quantile / sigma_anchor_z (1.0), mu = 0 -> same o-dict as a network arm."""
    sig = np.exp(vb["pred"][ANCHOR][rows])
    if clip:
        sig = np.clip(sig, vb["floor"], vb["cap"])
    n = len(rows)
    S = np.zeros((n, 3, 3))
    S[:, [0, 1, 2], [0, 1, 2]] = sig ** 2
    o = {"y": y_all[rows], "mu": np.zeros((n, 3)), "Sigma": S, "sigma_v2": sig}
    if meta is not None:
        o.update({k: meta[k] for k in ("rows", "norad", "regime", "type", "bucket", "si", "epoch_ref")})
    else:
        o.update({"rows": rows, "norad": ra["norad"][rows], "regime": np.asarray(ra["regime"][rows]),
                  "type": np.asarray(ra["type"][rows]), "bucket": ra["bucket"][rows]})
    return o


# ========================================================= reliability ===
def mondrian_apply(cal_scores: np.ndarray, cal_reg: np.ndarray, scores: np.ndarray,
                   reg: np.ndarray, level: float) -> np.ndarray:
    q, _ = pn.mondrian_quantiles(cal_scores, cal_reg, level, REGIMES)
    qr = np.array([q.get(r, q["_global"]) for r in reg])
    return scores <= qr


def reliability_curves(o_cal: dict, o_test: dict, set_name: str = "uncorrected") -> dict:
    """Nominal vs empirical coverage on GRID: joint and per-component
    marginal (Mondrian conformal refit on cal at each level), plus the raw
    network Gaussian (no conformal: d^2 <= chi2_3(L), |z| <= z(L))."""
    ec, Sc = tp.residual_sets(o_cal)[set_name]
    et, St = tp.residual_sets(o_test)[set_name]
    dc, dt = pn.mahalanobis(ec, Sc), pn.mahalanobis(et, St)
    mc, mt = pn.marginal_scores(ec, Sc), pn.marginal_scores(et, St)
    out = {"joint": [], "marginal": {c: [] for c in "RSW"}, "joint_raw": [], "marginal_raw": {c: [] for c in "RSW"}}
    for L in GRID:
        out["joint"].append(float(mondrian_apply(dc, o_cal["regime"], dt, o_test["regime"], L).mean()))
        out["joint_raw"].append(float(np.mean(dt ** 2 <= pn.chi2_3_quantile(L))))
        z = gaussian_level_z(L)
        for k, c in enumerate("RSW"):
            out["marginal"][c].append(float(mondrian_apply(mc[:, k], o_cal["regime"], mt[:, k],
                                                           o_test["regime"], L).mean()))
            out["marginal_raw"][c].append(float(np.mean(mt[:, k] <= z)))
    return out


# ================================================ cross-object correlation
def pair_sets(ds: gd.GraphDataset, in_set: np.ndarray, rng: np.random.Generator,
              random_ratio: int = 5) -> dict:
    """Pairs of rows of one snapshot (both in `in_set`, different objects):
    co-shell (one is a shell-kNN neighbour of the other's query node),
    conjunction-edge pairs, and random pairs drawn in the same snapshots
    (random_ratio x the co-shell count per snapshot; also a same-regime
    variant). Rows are global CSV row indices."""
    shell, conj, rand, rand_reg = set(), set(), [], []
    for si, s in enumerate(ds):
        loc = np.flatnonzero(in_set[s.q_row])
        if len(loc) < 2:
            continue
        qn = np.asarray(s.q_norad)
        order = loc[np.argsort(qn[loc], kind="stable")]
        qn_sorted = qn[order]
        in_loc = np.zeros(s.n_query, bool)
        in_loc[loc] = True
        found = {}
        for kind, ei, store in (("shell", s.q_ei, shell), ("conj", s.q_conj_ei, conj)):
            m = in_loc[ei[1]]
            src_norad, dst = np.asarray(s.ctx_norad)[ei[0][m]], ei[1][m]
            lo = np.searchsorted(qn_sorted, src_norad, "left")
            hi = np.searchsorted(qn_sorted, src_norad, "right")
            cnt = 0
            for i, a, b in zip(dst, lo, hi):
                for t in range(a, b):
                    j = order[t]
                    if qn[i] == qn[j]:
                        continue
                    ri, rj = int(s.q_row[i]), int(s.q_row[j])
                    key = (min(ri, rj), max(ri, rj), si)
                    if key not in store:
                        store.add(key)
                        cnt += 1
            found[kind] = cnt
        n_rand = random_ratio * found["shell"]
        if n_rand == 0:
            continue
        regs = np.asarray(s.q_regime)
        # uniform pairs of distinct objects in this snapshot (vectorised draw, 4x oversampled)
        i = rng.choice(loc, 4 * n_rand)
        j = rng.choice(loc, 4 * n_rand)
        ok = np.flatnonzero(qn[i] != qn[j])[:n_rand]
        rand.extend(zip(s.q_row[i[ok]].tolist(), s.q_row[j[ok]].tolist(), [si] * len(ok)))
        # same, but the partner is drawn from the first row's regime
        i = rng.choice(loc, 4 * n_rand)
        j = np.empty_like(i)
        for r in np.unique(regs[i]):
            pool = loc[regs[loc] == r]
            m = regs[i] == r
            j[m] = pool[rng.integers(0, len(pool), int(m.sum()))]
        ok = np.flatnonzero(qn[i] != qn[j])[:n_rand]
        rand_reg.extend(zip(s.q_row[i[ok]].tolist(), s.q_row[j[ok]].tolist(), [si] * len(ok)))
    as_arr = lambda p: np.asarray(sorted(p) if isinstance(p, set) else p, np.int64).reshape(-1, 3)  # noqa: E731
    return {"co_shell": as_arr(shell), "conjunction": as_arr(conj),
            "random_same_snapshot": as_arr(rand), "random_same_snapshot_regime": as_arr(rand_reg)}


def pair_sums(a: np.ndarray, b: np.ndarray, si: np.ndarray, n_snap: int) -> np.ndarray:
    """Per-snapshot sums [n, sx, sxx, sxy, sign_agree] of the symmetrised
    pair sample (x, y) = ([a; b], [b; a])."""
    out = np.zeros((n_snap, 5))
    out[:, 0] = 2 * np.bincount(si, minlength=n_snap)
    out[:, 1] = np.bincount(si, a + b, n_snap)
    out[:, 2] = np.bincount(si, a * a + b * b, n_snap)
    out[:, 3] = np.bincount(si, 2 * a * b, n_snap)
    out[:, 4] = np.bincount(si, 2.0 * (np.sign(a) == np.sign(b)), n_snap)
    return out


def corr_from_sums(t: np.ndarray) -> tuple[float, float]:
    """(pearson, sign agreement) from summed [n, sx, sxx, sxy, sign]."""
    n, sx, sxx, sxy, sg = t
    if n < 4:
        return float("nan"), float("nan")
    var = n * sxx - sx * sx
    r = (n * sxy - sx * sx) / var if var > 0 else float("nan")
    return float(r), float(sg / n)


def uniform_scores(v: np.ndarray) -> np.ndarray:
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(1, len(v) + 1)
    return r / (len(v) + 1) - 0.5


def cross_correlation(pairs: dict, z: dict, n_snap: int, reps: int, seed: int) -> dict:
    """Correlation of normalised residuals across the two rows of each pair,
    with a snapshot-cluster bootstrap (resample snapshot days) for each pair
    type and for co-shell minus random (same replicates).
    z: {norm_name: {"R": full-row array, ...}} (NaN outside the set)."""
    rng = np.random.default_rng(seed)
    snaps = np.unique(np.concatenate([p[:, 2] for p in pairs.values() if len(p)] or [np.zeros(0, int)]))
    counts = np.zeros((reps, n_snap))
    for b in range(reps):
        draw = rng.choice(snaps, len(snaps), replace=True)
        counts[b] = np.bincount(draw, minlength=n_snap)
    out = {"n_pairs": {k: int(len(p)) for k, p in pairs.items()},
           "n_pairs_by_snapshot_days": {k: int(len(np.unique(p[:, 2]))) if len(p) else 0
                                        for k, p in pairs.items()},
           "bootstrap": {"cluster": "snapshot day", "reps": reps, "n_clusters": int(len(snaps))},
           "stats": {}}
    for norm, zz in z.items():
        out["stats"][norm] = {}
        for comp in "RSW":
            v = zz[comp]
            ok = np.isfinite(v)
            u = np.full(len(v), np.nan)
            u[ok] = uniform_scores(v[ok])
            res = {}
            boot = {}
            for kind, p in pairs.items():
                if len(p) == 0:
                    res[kind] = {"n": 0}
                    continue
                entry = {"n": int(len(p))}
                for stat, arr in (("pearson", v), ("rank", u)):
                    sums = pair_sums(arr[p[:, 0]], arr[p[:, 1]], p[:, 2], n_snap)
                    r, sg = corr_from_sums(sums.sum(0))
                    bs = counts @ sums
                    br = np.array([corr_from_sums(bs[b])[0] for b in range(reps)])
                    boot[(kind, stat)] = br
                    entry[stat] = ci(br, r)
                    if stat == "pearson":
                        entry["sign_agreement"] = sg
                res[kind] = entry
            for base in ("random_same_snapshot", "random_same_snapshot_regime"):
                for stat in ("pearson", "rank"):
                    if ("co_shell", stat) in boot and (base, stat) in boot:
                        d = boot[("co_shell", stat)] - boot[(base, stat)]
                        pt = res["co_shell"][stat]["point"] - res[base][stat]["point"]
                        res[f"co_shell_minus_{base}_{stat}"] = ci(d, pt)
            out["stats"][norm][comp] = res
    return out


# =========================================================== benchmark ===
def stage_bench(args, guard: HashGuard, device) -> dict:
    t_all = time.perf_counter()
    split = args.split
    reps = int(args.reps)
    runs = {}
    for arm in NEURAL_ARMS:
        for s in SEEDS:
            name = f"{arm}_s{s}"
            runs[name] = json.loads((RUN_DIR / f"{name}.json").read_text(encoding="utf-8"))
            if not runs[name].get("run", {}).get("complete"):
                raise RuntimeError(f"{name} is not a finished run")
    prod = json.loads(PROD_PATH.read_text(encoding="utf-8"))
    v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
    if (prod["arm"], prod["seed"]) != ("A4", 1) or prod["weights"] != runs[PROD_NAME]["weights"]:
        raise RuntimeError("production artifact is not A4_s1's weights")
    for k in ("conformal", "conformal_isolated"):
        if prod[k] != runs[PROD_NAME][k]:
            raise RuntimeError(f"production {k} differs from A4_s1's")

    # ---- the single read of the evaluation split ----
    t0 = time.perf_counter()
    ds = gd.load_graph_dataset()
    ra = gd.row_arrays(ds)
    masks = gd.v2_split_masks(ra["norad"], ra["manv"])
    test_ids = tp.independent_test_norads(CSV_PATH, float(masks["threshold"]))
    if not np.array_equal(np.unique(ra["norad"][masks["test"]]), test_ids):
        raise RuntimeError("graph test mask disagrees with the test objects derived from the CSV")
    n_rows = ds.n_rows
    bucket_all = np.empty(n_rows, object)
    y_all = np.zeros((n_rows, 3))
    si_all = np.zeros(n_rows, np.int64)
    for si, s in enumerate(ds):
        bucket_all[s.q_row] = tp.ctx_bucket(s.n_ctx)
        y_all[s.q_row] = s.q_y
        si_all[s.q_row] = si
    ra["bucket"] = bucket_all
    eval_mask = masks[split]
    vb = v2_block(ra, masks, v2)
    log(f"[bench] split {split}: {int(eval_mask.sum())} rows, "
        f"{len(np.unique(ra['norad'][eval_mask]))} objects; cal {int(masks['cal'].sum())} rows")
    cache = SplitCache(ds, eval_mask, device, conj=True)
    cal_cache = SplitCache(ds, masks["cal"], device, conj=True)
    log(f"[bench] device caches built in {time.perf_counter() - t0:.1f} s "
        f"(gpu {torch.cuda.memory_allocated(device) / 2**20:.0f} MB)")
    meta = cache.meta
    rows = meta["rows"]
    if not np.array_equal(np.sort(rows), np.flatnonzero(eval_mask)):
        raise RuntimeError("cache rows differ from the split mask")
    if not np.array_equal(vb["regime"][rows], meta["regime"].astype(str)):
        raise RuntimeError("v2 regime bins differ from the graph dataset's on the evaluated rows")

    # ---- neural arms ----
    out = {"split": split, "arms": {}, "per_seed": {}, "checks": {}}
    per_row = {}             # name -> {"cov": jcov@0.954 (uncorrected), "ld": logdet@0.954}
    cal_out = {}             # A4 seeds' cal forwards, for reliability / correlation
    test_out = {}
    golden, refit = {}, {}
    for arm in NEURAL_ARMS:
        for s in SEEDS:
            name = f"{arm}_s{s}"
            art = runs[name]
            model, gworst = torch_model(art, device)
            golden[name] = gworst
            conj = tp.ARMS[arm]["conj"]
            o_cal = forward_cache(model, cal_cache, conj=conj)
            refit[name] = {"conformal": table_check(art["conformal"], tp.conformal_tables(o_cal))}
            o = forward_cache(model, cache, conj=conj)
            m, pr = arm_metrics(o, art["conformal"])
            out["per_seed"][name] = m
            per_row[name] = {"cov": pr["uncorrected"]["lv"][SEL]["jcov"],
                             "ld": pr["uncorrected"]["lv"][SEL]["ld"]}
            if arm == "A4":
                o_cal_iso = forward_cache(model, cal_cache, isolated=True)
                refit[name]["conformal_isolated"] = table_check(art["conformal_isolated"],
                                                                tp.conformal_tables(o_cal_iso))
                oi = forward_cache(model, cache, isolated=True)
                mi, pri = arm_metrics(oi, art["conformal_isolated"])
                iso = f"A7_s{s}"
                out["per_seed"][iso] = mi
                per_row[iso] = {"cov": pri["uncorrected"]["lv"][SEL]["jcov"],
                                "ld": pri["uncorrected"]["lv"][SEL]["ld"]}
                cal_out[name], test_out[name] = o_cal, o
                test_out[iso], cal_out[iso] = oi, o_cal_iso
            u = m["uncorrected"]
            log(f"[bench] {name}: golden {gworst:.1e}, cal table refit {refit[name]['conformal']:.1e} | "
                f"joint cov@0.954 {u['joint_coverage'][SEL]:.4f} med logdet {u['median_logdet'][SEL]:.4f} "
                f"nll@anchor med {u['nll_anchor']['median']:.3f}")
            del model
    out["checks"]["golden_worst_rel"] = golden
    out["checks"]["cal_table_refit_worst_rel"] = refit
    out["checks"]["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)

    # ---- production through the serving numpy forward (parity) ----
    t1 = time.perf_counter()
    o_np = numpy_forward(prod, ds, eval_mask, meta)
    o_t = test_out[PROD_NAME]
    m_np, pr_np = arm_metrics(o_np, prod["conformal"])
    sd_np = np.sqrt(np.diagonal(o_np["Sigma"], 0, 1, 2))
    par = {"max_abs_mu_diff_over_sd": float(np.max(np.abs(o_np["mu"] - o_t["mu"]) / sd_np)),
           "max_rel_mu": float(np.max(np.abs(o_np["mu"] - o_t["mu"]) / np.maximum(np.abs(o_np["mu"]), 1e-9))),
           "max_rel_Sigma_diag": float(np.max(np.abs(np.diagonal(o_np["Sigma"] - o_t["Sigma"], 0, 1, 2))
                                              / np.diagonal(o_np["Sigma"], 0, 1, 2))),
           "joint_cov_0954_numpy": m_np["uncorrected"]["joint_coverage"][SEL],
           "joint_cov_0954_torch": out["per_seed"][PROD_NAME]["uncorrected"]["joint_coverage"][SEL],
           "rows_joint_0954_decision_differs": int(np.sum(
               pr_np["uncorrected"]["lv"][SEL]["jcov"] != per_row[PROD_NAME]["cov"])),
           "median_logdet_0954_numpy": m_np["uncorrected"]["median_logdet"][SEL],
           "median_logdet_0954_torch": out["per_seed"][PROD_NAME]["uncorrected"]["median_logdet"][SEL],
           "wall_s": round(time.perf_counter() - t1, 1)}
    out["serving_parity"] = par
    out["production_numpy_metrics"] = m_np
    log(f"[bench] numpy serving parity: max |dmu|/sd {par['max_abs_mu_diff_over_sd']:.2e}, Sigma diag "
        f"{par['max_rel_Sigma_diag']:.2e}, 0.954 decisions differing {par['rows_joint_0954_decision_differs']}")

    # ---- A0 / A1 ----
    y = meta["y"]
    out["arms"]["A0"] = {"desc": ARM_DESC["A0"], "n": int(len(y)),
                         "rmse_km": [float(v) for v in np.sqrt(np.mean(y ** 2, 0))],
                         "medabs_km": [float(v) for v in np.median(np.abs(y), 0)]}
    grp = groups_of(meta)
    a1 = {"desc": ARM_DESC["A1"], "native_marginal": v2_native_metrics(vb, rows, grp, meta["norad"]),
          "native_marginal_served_clip": v2_native_metrics(vb, rows, grp, meta["norad"], clip=True)["marginal_coverage"]}
    cal_rows = np.flatnonzero(masks["cal"])
    o1_cal = v2_diag_outputs(vb, cal_rows, y_all, None, ra)
    tab1 = tp.conformal_tables(o1_cal)
    o1 = v2_diag_outputs(vb, rows, y_all, meta, ra)
    m1, pr1 = arm_metrics(o1, tab1)
    a1["diag_joint"] = m1
    a1["diag_joint_tables"] = tab1
    o1c = v2_diag_outputs(vb, rows, y_all, meta, ra, clip=True)
    m1c, _ = arm_metrics(o1c, tp.conformal_tables(v2_diag_outputs(vb, cal_rows, y_all, None, ra, clip=True)))
    a1["diag_joint_served_clip"] = {"joint_coverage": m1c["uncorrected"]["joint_coverage"],
                                    "median_logdet": m1c["uncorrected"]["median_logdet"]}
    per_row["A1"] = {"cov": pr1["uncorrected"]["lv"][SEL]["jcov"], "ld": pr1["uncorrected"]["lv"][SEL]["ld"]}
    # the artifact's metrics are test-split numbers; on a dry run the comparison is expected to fail
    a1["reproduction"] = v2_reproduce(vb, v2, eval_mask)
    log(f"[bench] v2 reproduction ({split}): worst |diff| refit {a1['reproduction']['worst_abs_diff_refit']:.2e}, "
        f"served coefficients {a1['reproduction']['worst_abs_diff_served']:.2e}, "
        f"reproduced {a1['reproduction']['reproduced']}")
    out["arms"]["A1"] = a1

    # ---- served (floor / cap) robustness for production ----
    sc = set_scores(o_t, prod["conformal"]["uncorrected"], "uncorrected")
    S_cal = sc["S"] * (sc["lv"][SEL]["qj"] ** 2 / CHI[SEL])[:, None, None]
    S_clip = pn.clip_sigma(S_cal, vb["floor"], vb["cap"])
    d_clip = pn.mahalanobis(o_t["y"], S_clip)
    out["production_served_floor_cap"] = {
        "joint_coverage_0954": float(np.mean(d_clip <= math.sqrt(CHI[SEL]))),
        "median_logdet_0954": float(np.median(np.linalg.slogdet(S_clip)[1])),
        "rows_clipped": int(np.sum(np.any(np.abs(np.sqrt(np.diagonal(S_clip, 0, 1, 2))
                                                  - np.sqrt(np.diagonal(S_cal, 0, 1, 2))) > 0, 1)))}

    # ---- arms table: mean +- std over seeds ----
    for arm in list(NEURAL_ARMS) + ["A7"]:
        ms = [out["per_seed"][f"{arm}_s{s}"] for s in SEEDS]
        out["arms"][arm] = {"desc": ARM_DESC[arm], "n_seeds": len(ms), "agg": tp.aggregate(ms)}
    # volume ratio vs A1 (paired per row: sqrt(det) ratio)
    vr = {}
    for name, pr_ in per_row.items():
        if name == "A1":
            continue
        dl = pr_["ld"] - per_row["A1"]["ld"]
        vr[name] = {"median_paired_volume_ratio": float(np.median(np.exp(0.5 * dl))),
                    "ratio_of_median_volumes": float(math.exp(0.5 * (np.median(pr_["ld"])
                                                                     - np.median(per_row["A1"]["ld"])))),
                    "frac_rows_smaller_than_A1": float(np.mean(dl < 0))}
    out["volume_vs_A1"] = vr

    # ---- reliability (v2 vs PI-GAT) ----
    t2 = time.perf_counter()
    rel = {"grid": GRID, "pigat": {}, "v2": {}}
    rel["v2"]["marginal_native"] = v2_reliability(vb, v2, eval_mask)
    rel["v2"]["diag_joint"] = reliability_curves(o1_cal, o1)
    for name in (f"A4_s{s}" for s in SEEDS):
        rel["pigat"][name] = reliability_curves(cal_out[name], test_out[name])
    rel["pigat"]["A7_s1"] = reliability_curves(cal_out["A7_s1"], test_out["A7_s1"])
    out["reliability"] = rel
    log(f"[bench] reliability curves in {time.perf_counter() - t2:.1f} s")

    # ---- object-clustered bootstrap ----
    t3 = time.perf_counter()
    inv, counts = cluster_counts(meta["norad"], reps, seed=20261130)
    bstat = {}
    for name, pr_ in per_row.items():
        bstat[name] = {"cov": boot_means(pr_["cov"].astype(float), inv, counts),
                       "ld": boot_medians(pr_["ld"], inv, counts),
                       "cov_point": float(pr_["cov"].mean()), "ld_point": float(np.median(pr_["ld"]))}

    def arm_stat(key: str, stat: str):
        if key in bstat:
            return bstat[key][stat], bstat[key][f"{stat}_point"]
        names = [f"{key}_s{s}" for s in SEEDS]
        return (np.mean([bstat[n][stat] for n in names], 0),
                float(np.mean([bstat[n][f"{stat}_point"] for n in names])))

    boot = {"cluster": "test object (NORAD id)", "reps": reps, "n_clusters": int(counts.shape[1]),
            "rng_seed": 20261130, "per_arm": {}, "differences": {}}
    for key in ["A1"] + list(NEURAL_ARMS) + ["A7", PROD_NAME]:
        c, cp = arm_stat(key, "cov")
        l_, lp = arm_stat(key, "ld")
        boot["per_arm"][key] = {"joint_coverage_0954": ci(c, cp), "median_logdet_0954": ci(l_, lp)}
    for label, a, b in COMPARISONS:
        ca, cpa = arm_stat(a, "cov")
        cb, cpb = arm_stat(b, "cov")
        la_, lpa = arm_stat(a, "ld")
        lb, lpb = arm_stat(b, "ld")
        boot["differences"][label] = {"joint_coverage_0954": ci(ca - cb, cpa - cpb),
                                      "median_logdet_0954": ci(la_ - lb, lpa - lpb)}
    # coverage by group with object-clustered CIs (production, A4 mean, A1, A7_s1)
    gci = {}
    for gname, gm in grp.items():
        gci[gname] = {}
        for k, mask in gm.items():
            if not mask.any():
                continue
            e = {"n": int(mask.sum()), "n_objects": int(len(np.unique(meta["norad"][mask])))}
            for key in (PROD_NAME, "A4", "A1", "A7_s1"):
                if key == "A4":
                    vals = np.mean([boot_means(per_row[f"A4_s{s}"]["cov"].astype(float), inv, counts, mask)
                                    for s in SEEDS], 0)
                    pt = float(np.mean([per_row[f"A4_s{s}"]["cov"][mask].mean() for s in SEEDS]))
                else:
                    vals = boot_means(per_row[key]["cov"].astype(float), inv, counts, mask)
                    pt = float(per_row[key]["cov"][mask].mean())
                e[key] = ci(vals, pt)
            gci[gname][k] = e
    boot["joint_coverage_0954_by_group"] = gci
    out["bootstrap"] = boot
    log(f"[bench] bootstrap ({reps} reps) in {time.perf_counter() - t3:.1f} s")

    # ---- cross-object residual correlation ----
    t4 = time.perf_counter()
    o_prod_cal = cal_out[PROD_NAME]
    zsets = {}
    sets_rows = {split: eval_mask, "cal": masks["cal"], f"{split}+cal": eval_mask | masks["cal"]}
    znorm = {k: np.full((n_rows, 3), np.nan)
             for k in ("pigat_uncorrected_sd", "pigat_corrected_sd", "v2_nominal_sigma")}
    for o_ in (o_t, o_prod_cal):
        sd = np.sqrt(np.diagonal(pn.uncorrected_covariance(o_["Sigma"], o_["mu"]), 0, 1, 2))
        znorm["pigat_uncorrected_sd"][o_["rows"]] = o_["y"] / sd
        znorm["pigat_corrected_sd"][o_["rows"]] = (o_["y"] - o_["mu"]) / np.sqrt(np.diagonal(o_["Sigma"], 0, 1, 2))
    for rr in (rows, cal_rows):
        znorm["v2_nominal_sigma"][rr] = y_all[rr] / np.exp(vb["pred"][ANCHOR][rr])
    rng = np.random.default_rng(7)
    xc = {}
    for label, smask in sets_rows.items():
        pairs = pair_sets(ds, smask, rng)
        z = {k: {c: np.where(smask, v[:, i], np.nan) for i, c in enumerate("RSW")} for k, v in znorm.items()}
        xc[label] = cross_correlation(pairs, z, len(ds), reps=max(1000, reps // 2), seed=11)
        # pairs whose two reference epochs are within 0.5 d (errors measured at nearly the same time)
        near = {k: p[np.abs(meta_epoch_ref(ds, p[:, 0]) - meta_epoch_ref(ds, p[:, 1])) <= 0.5] if len(p) else p
                for k, p in pairs.items()}
        xc[label]["ref_epochs_within_0p5d"] = cross_correlation(near, z, len(ds), reps=max(1000, reps // 2),
                                                                seed=12)
        n_ = xc[label]["n_pairs"]
        log(f"[bench] cross-correlation {label}: pairs {n_}")
    out["cross_correlation"] = xc
    log(f"[bench] cross-object correlation in {time.perf_counter() - t4:.1f} s")

    # ---- worked example: one evaluated row (selection rule recorded) ----
    C = o_t["C"]
    lm = meta["regime"] == "leo_mid"
    target = np.percentile(np.abs(C[lm, 0, 1]), 90)
    cand = np.flatnonzero(lm)
    pick = int(cand[np.argmin(np.abs(np.abs(C[cand, 0, 1]) - target))])
    qa = sc["lv"][ANCHOR]["qj"][pick]
    s_cal = sc["S"][pick] * qa ** 2 / CHI[ANCHOR]
    sig_v2 = np.exp(vb["pred"][ANCHOR][rows[pick]])
    out["example_row"] = {
        "rule": "leo_mid evaluated row of A4_s1 whose |corr_RS| is closest to the leo_mid 90th percentile",
        "norad_id": int(meta["norad"][pick]), "object_type": str(meta["type"][pick]),
        "regime": "leo_mid", "tau_days": float(meta["tau"][pick]), "bucket": str(meta["bucket"][pick]),
        "pigat_cov_nominal_rsw_km2": s_cal, "pigat_corr": corr_from_cov(s_cal[None])[0],
        "pigat_mu_km": o_t["mu"][pick], "v2_sigma_nominal_km": sig_v2,
        "v2_cov_nominal_rsw_km2": np.diag(sig_v2 ** 2), "y_km": meta["y"][pick]}

    guard.verify("after the benchmark")
    out["wall_s"] = round(time.perf_counter() - t_all, 1)
    out["split_info"] = {"rows": int(eval_mask.sum()), "objects": int(len(np.unique(ra["norad"][eval_mask]))),
                         "cal_rows": int(masks["cal"].sum()), "snapshots_with_rows": len(cache.items),
                         "test_reads": "one process, one device cache, one CSV read"}
    out["checks"]["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
    return out


_EPOCH_REF: np.ndarray | None = None


def meta_epoch_ref(ds: gd.GraphDataset, rows: np.ndarray) -> np.ndarray:
    global _EPOCH_REF
    if _EPOCH_REF is None:
        e = np.zeros(ds.n_rows)
        for s in ds:
            e[s.q_row] = s.q_epoch_ref
        _EPOCH_REF = e
    return _EPOCH_REF[rows]


# ========================================================== downstream ===
def copy_db(dst: Path) -> Path:
    """Consistent copy of data/ocw.sqlite3 via the sqlite backup API, the
    source opened read-only (nothing is written to it)."""
    src = sqlite3.connect(f"file:{_common.REPO_ROOT / 'data' / 'ocw.sqlite3'}?mode=ro", uri=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    out = sqlite3.connect(dst)
    src.backup(out)
    out.close()
    src.close()
    return dst


def _use(db_path: Path, model: str, context: bool = True):
    from app.core.config import settings
    from app.ml import pigat
    settings.db_path = db_path
    settings.uncertainty_model = model
    settings.pigat_context = context
    pigat.clear_caches()


def _seed_event(conn) -> int:
    """The captured real encounter (backend/tests/test_campaign._seed_event)."""
    from app.astro.tle import parse_tle
    with conn:
        conn.execute("INSERT OR REPLACE INTO watchlist (norad_id, label, added_at) VALUES (?,?,?)",
                     (ASSET_NORAD, "TEST ASSET", PLAN_NOW.isoformat()))
        for norad, (l1, l2) in ((ASSET_NORAD, ASSET_TLE), (SECONDARY_NORAD, SECONDARY_TLE)):
            t = parse_tle(l1, l2)
            conn.execute("INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2)"
                         " VALUES (?,?,?,?,?)", (norad, f"OBJ {norad}", t.epoch.isoformat(), l1, l2))
            conn.execute("INSERT OR REPLACE INTO objects (norad_id, name, object_type) VALUES (?,?,?)",
                         (norad, f"OBJ {norad}", "PAYLOAD"))
        # A DB copy may already hold the real screened row (unique on asset, object, tca):
        # then that row is used as it is.
        conn.execute(
            """INSERT OR IGNORE INTO conjunctions (asset_norad, object_norad, tca, miss_km, rel_speed_kms, pc,
                   sigma_asset, sigma_object, geometry, hbr_m, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (ASSET_NORAD, SECONDARY_NORAD, EVENT_TCA.isoformat(), 1.4187, 10.78, 4.0615e-06,
             "[0.4,16.5,0.3]", "[0.4,14.8,0.3]", "{}", 10.0, PLAN_NOW.isoformat()))
        row = conn.execute("SELECT id FROM conjunctions WHERE asset_norad=? AND object_norad=? AND tca=?",
                           (ASSET_NORAD, SECONDARY_NORAD, EVENT_TCA.isoformat())).fetchone()
        return int(row[0])


def flock_sigmas(model_name: str) -> dict:
    """Combined along-track sigma at TCA from the two bands, three ways."""
    from app.astro.frames import rsw_matrix
    from app.astro.pc import covariance_teme
    from app.astro.tle import datetime_to_jd, parse_tle
    from app.core.db import get_conn
    from app.ml.uncertainty import UncertaintyModel
    from app.services import screening

    from app.campaign import planner

    umodel = UncertaintyModel()
    a, b = parse_tle(*ASSET_TLE), parse_tle(*SECONDARY_TLE)
    tca = planner._locate_tca(a, b, EVENT_TCA)          # refined TCA (the stored one is whole seconds)
    jd, fr = datetime_to_jd(tca)
    _, r1, v1 = a.satrec.sgp4(jd, fr)
    _, r2, v2 = b.satrec.sgp4(jd, fr)
    r1, v1, r2, v2 = map(np.asarray, (r1, v1, r2, v2))
    ba, bb = umodel.sigma_band_for_tle(a, tca), umodel.sigma_band_for_tle(b, tca)
    u_s = rsw_matrix(r1, v1)[:, 1]
    out = {"model": model_name, "tca_refined": tca.isoformat(), "calibration": umodel.provenance.get("calibration"),
           "context_mode": umodel.provenance.get("context_mode"), "bands": {}}
    for end in ("lo", "nominal", "hi"):
        sa, sb = np.asarray(ba[end], float), np.asarray(bb[end], float)
        e = {"sigma_asset_km": sa, "sigma_object_km": sb,
             "combined_alongtrack_marginal_km": float(math.hypot(sa[1], sb[1]))}
        ca = ba.get(f"cov_{end}")
        cb = bb.get(f"cov_{end}")
        Ca = covariance_teme(ca if ca is not None else sa, r1, v1)
        Cb = covariance_teme(cb if cb is not None else sb, r2, v2)
        e["combined_projected_on_asset_alongtrack_km"] = float(math.sqrt(u_s @ (Ca + Cb) @ u_s))
        if ca is not None:
            e["cov_asset_rsw_km2"] = np.asarray(ca)
            e["cov_object_rsw_km2"] = np.asarray(cb)
            e["combined_alongtrack_joint_cov_km"] = float(math.hypot(math.sqrt(ca[1][1]), math.sqrt(cb[1][1])))
        out["bands"][end] = e
    asset_row = {"norad_id": ASSET_NORAD, "label": "TEST ASSET", "hbr_m": None}
    ev = screening._build_event(get_conn(), umodel, asset_row, a, b, tca)
    geo = json.loads(ev["geometry"])
    out["event"] = {"pc": ev["pc"], "pc_lo": ev["pc_lo"], "pc_hi": ev["pc_hi"], "miss_km": ev["miss_km"],
                    "asset_tle_age_days": geo["asset_tle_age_days"],
                    "object_tle_age_days": geo["object_tle_age_days"]}
    prov = umodel.provenance
    if prov.get("calibration") == "pigat_conformal":
        out["context"] = prov["context"]["recent_queries"]
    return out


def run_planner(model_name: str, cid: int) -> dict:
    from app.campaign import planner
    t0 = time.perf_counter()
    plan = planner.plan_campaign(cid, now=PLAN_NOW)
    keep = ("status", "reason", "lead_hours", "displacement_km", "displacement_sigma_km",
            "sigma_alongtrack_combined_km", "pc_before", "pc_after", "pc_after_pessimistic",
            "miss_before_km", "miss_after_km", "decision_by")
    out = {k: plan.get(k) for k in keep if k in plan}
    if "detail" in plan:
        out["detail"] = {k: plan["detail"].get(k) for k in
                         ("best_displacement_km", "displacement_sigma_km", "sigma_alongtrack_combined_km",
                          "best_pc", "worst_case_pc", "failing_test")}
    if "baseline" in plan:
        out["baseline"] = plan["baseline"]
    out["wall_s"] = round(time.perf_counter() - t0, 1)
    out["model"] = model_name
    return out


def campaign_test_skip_reason() -> dict:
    """Run the skipping backend test and capture pytest's own skip line."""
    py = Path(sys.executable)
    cmd = [str(py), "-m", "pytest", "-rs", "-q", "-p", "no:cacheprovider",
           "tests/test_campaign.py::test_end_to_end_plan_against_a_real_screened_event"]
    env = dict(os.environ, PYTHONIOENCODING="ascii:replace", OCW_UNCERTAINTY_MODEL="quantile")
    r = subprocess.run(cmd, cwd=str(_common.BACKEND), capture_output=True, text=True, env=env, timeout=900)
    lines = [ln for ln in r.stdout.splitlines() if "SKIP" in ln or "passed" in ln or "skipped" in ln
             or "failed" in ln]
    return {"command": " ".join(cmd[1:]), "returncode": r.returncode, "lines": lines[-6:]}


def stage_flock(scratch: Path) -> dict:
    from app.core.config import settings
    from app.core.db import get_conn
    saved = (settings.db_path, settings.uncertainty_model)
    out = {"event": {"asset": ASSET_NORAD, "secondary": SECONDARY_NORAD, "tca": EVENT_TCA.isoformat(),
                     "plan_now": PLAN_NOW.isoformat(), "readme_displacement_km": README_DISPLACEMENT_KM,
                     "readme_v2_combined_sigma_km": README_V2_SIGMA_KM}, "runs": {}}
    try:
        # (1) the backend test's conditions: an empty throwaway DB + the seeded event
        for model in ("quantile", "pigat"):
            db = scratch / f"flock_empty_{model}.sqlite3"
            if db.exists():
                db.unlink()
            _use(db, model)
            key = f"empty_db_{model}"
            cid = _seed_event(get_conn())
            out["runs"][key] = {"sigmas": flock_sigmas(model), "planner": run_planner(model, cid)}
            log(f"[flock] {key}: {out['runs'][key]['planner']['status']} "
                f"sigma_S comb {out['runs'][key]['planner'].get('sigma_alongtrack_combined_km')}")
        # (2) a copy of the real DB: real space weather and the catalog context for T = 2026-07-26
        for model, ctx_on in (("quantile", True), ("pigat", True), ("pigat", False)):
            db = copy_db(scratch / f"flock_copy_{model}_{int(ctx_on)}.sqlite3")
            _use(db, model, ctx_on)
            key = f"db_copy_{model}" + ("" if ctx_on else "_isolated")
            cid = _seed_event(get_conn())
            out["runs"][key] = {"sigmas": flock_sigmas(model), "planner": run_planner(model, cid)}
            log(f"[flock] {key}: {out['runs'][key]['planner']['status']} "
                f"sigma_S comb {out['runs'][key]['planner'].get('sigma_alongtrack_combined_km')}")
    finally:
        _use(*saved, context=True)
    out["backend_test_skip"] = campaign_test_skip_reason()
    return out


def _replay_tles(scen) -> tuple[list, list]:
    """The scenario's archival TLEs from the committed flat files, filtered
    exactly as replay._store_tles does, first occurrence per (norad, epoch)
    (INSERT OR IGNORE), sorted by epoch -- the same list _load_cached reads,
    without writing replay_tles."""
    from app.astro.tle import parse_tle_text
    from app.services import replay
    start = scen.outcome_utc - timedelta(days=scen.window_days)
    out = []
    for norad, name in ((scen.primary_norad, scen.primary_name), (scen.secondary_norad, scen.secondary_name)):
        text = replay._flat_file(scen, norad).read_text()
        seen, keep = set(), []
        for t in parse_tle_text(text):
            if t.norad_id == norad and start <= t.epoch <= scen.outcome_utc and t.epoch not in seen:
                seen.add(t.epoch)
                keep.append(t)
        keep.sort(key=lambda t: t.epoch)
        out.append(keep)
    return out[0], out[1]


def replay_series(db: Path, model: str) -> dict:
    from app.astro.tle import tle_age_days
    from app.core.db import get_conn
    from app.ml.uncertainty import UncertaintyModel
    from app.services import replay

    _use(db, model)
    scen = replay.SCENARIOS[REPLAY_ID]
    prim, sec = _replay_tles(scen)
    conn = get_conn()
    umodel = UncertaintyModel()
    asset_row = {"norad_id": scen.primary_norad, "label": scen.primary_name, "hbr_m": None}
    checkpoints = sorted({t.epoch for t in prim} | {t.epoch for t in sec})
    pts, modes, defaulted = [], [], []
    t0 = time.perf_counter()
    for as_of in checkpoints:
        p = replay._latest_before(prim, as_of)
        s = replay._latest_before(sec, as_of)
        if p is None or s is None:
            continue
        ev = replay._predict_encounter(conn, umodel, asset_row, p, s, scen.outcome_utc)
        if ev is None:
            continue
        geo = json.loads(ev["geometry"])
        prov = geo["uncertainty_provenance"]
        if prov.get("calibration") == "pigat_conformal":
            modes.append(prov["context_mode"])
            defaulted.extend(q["weather_defaulted"] for q in prov["context"]["recent_queries"])
        pts.append({"as_of": as_of.isoformat(), "tca": ev["tca"], "miss_km": ev["miss_km"], "pc": ev["pc"],
                    "pc_lo": ev["pc_lo"], "pc_hi": ev["pc_hi"],
                    "sigma_primary_km": json.loads(ev["sigma_asset"]),
                    "sigma_secondary_km": json.loads(ev["sigma_object"]),
                    "primary_age_days": tle_age_days(p.epoch, as_of),
                    "secondary_age_days": tle_age_days(s.epoch, as_of)})
    pcs = np.array([q["pc"] for q in pts])
    i = int(np.argmax(pcs))
    return {"model": model, "n_tles": [len(prim), len(sec)], "n_checkpoints": len(checkpoints),
            "points": pts, "n_points": len(pts), "peak_pc": float(pcs[i]), "peak_at": pts[i]["as_of"],
            "peak_miss_km": pts[i]["miss_km"], "last": pts[-1],
            "context_modes": sorted(set(modes)), "weather_defaulted_all": bool(defaulted) and all(defaulted),
            "wall_s": round(time.perf_counter() - t0, 1)}


def stage_replay(scratch: Path) -> dict:
    from app.core.config import settings
    saved = (settings.db_path, settings.uncertainty_model)
    db = copy_db(scratch / "replay_copy.sqlite3")
    out = {"scenario": REPLAY_ID, "db": "scratch copy of data/ocw.sqlite3 (replay tables never written)"}
    try:
        for model in ("quantile", "pigat"):
            out[model] = replay_series(db, model)
            log(f"[replay] {model}: {out[model]['n_points']} points, peak Pc {out[model]['peak_pc']:.3e} "
                f"at {out[model]['peak_at']}, modes {out[model]['context_modes']}")
    finally:
        _use(*saved)
    # stored replay_points (read-only) vs the in-memory v2 recomputation
    ro = sqlite3.connect(f"file:{_common.REPO_ROOT / 'data' / 'ocw.sqlite3'}?mode=ro", uri=True)
    ro.row_factory = sqlite3.Row
    stored = {r["as_of"]: r for r in ro.execute(
        "SELECT as_of, pc, miss_km, computed_at, geometry FROM replay_points WHERE scenario_id=?", (REPLAY_ID,))}
    n_tles = ro.execute("SELECT COUNT(*) FROM replay_tles WHERE scenario_id=?", (REPLAY_ID,)).fetchone()[0]
    ro.close()
    rel = [abs(p["pc"] - stored[p["as_of"]]["pc"]) / max(abs(stored[p["as_of"]]["pc"]), 1e-300)
           for p in out["quantile"]["points"] if p["as_of"] in stored]
    some = next(iter(stored.values()), None)
    out["stored_replay_points"] = {
        "n": len(stored), "n_replay_tles_in_db": n_tles, "matched": len(rel),
        "max_rel_pc_diff_vs_v2_now": float(max(rel)) if rel else None,
        "computed_at": some["computed_at"] if some else None,
        "stored_model_trained_at": json.loads(some["geometry"])["uncertainty_provenance"].get("trained_at")
        if some else None}
    # paired comparison
    q, g = out["quantile"]["points"], out["pigat"]["points"]
    if [p["as_of"] for p in q] == [p["as_of"] for p in g]:
        ratio = np.array([b["pc"] / a["pc"] if a["pc"] > 0 else np.nan for a, b in zip(q, g)])
        sig_ratio = np.array([math.hypot(b["sigma_primary_km"][1], b["sigma_secondary_km"][1])
                              / math.hypot(a["sigma_primary_km"][1], a["sigma_secondary_km"][1])
                              for a, b in zip(q, g)])
        out["paired"] = {"pc_ratio_pigat_over_v2": tp._q(ratio[np.isfinite(ratio)]),
                         "combined_alongtrack_sigma_ratio": tp._q(sig_ratio)}
    return out


# ============================================================== report ===
def fmt(x, nd=4):
    if x is None:
        return "  -  "
    if isinstance(x, float) and not math.isfinite(x):
        return " nan "
    return f"{x:.{nd}f}"


def ms(agg: dict, key: str, nd=4) -> str:
    v = agg.get(key)
    return f"{v['mean']:.{nd}f} +- {v['std']:.{nd}f}" if v else "-"


def text_report(ev: dict) -> str:
    L = []
    b = ev.get("bench")
    L.append("PI-GAT pre-registered test benchmark (docs/pigat-design.md 6, 6.2)")
    L.append(f"generated {ev['generated_at']}  split {b['split'] if b else '-'}")
    L.append(f"hash guard: {len(ev['hash_guard']['sha256'])} frozen files, checks "
             + ", ".join(f"{c['when']}: {'unchanged' if c['unchanged'] else 'CHANGED'}"
                         for c in ev['hash_guard']['checks']))
    if b:
        si = b["split_info"]
        L.append(f"rows {si['rows']}  objects {si['objects']}  snapshots {si['snapshots_with_rows']}  "
                 f"(cal {si['cal_rows']})")
        L.append("")
        L.append("Table 1. Arms on the identical rows; uncorrected set (default serving); neural arms mean +- std "
                 "over seeds 0,1,2")
        hdr = (f"{'arm':4s} {'joint@0.5':>16s} {'joint@0.683':>16s} {'joint@0.954':>16s} {'joint@0.997':>16s} "
               f"{'med logdet@0.954':>18s} {'vol ratio vs A1':>16s} {'NLL@anchor med':>16s}")
        L.append(hdr)
        a1 = b["arms"]["A1"]["diag_joint"]["uncorrected"]
        L.append(f"{'A1':4s} " + " ".join(f"{a1['joint_coverage'][lk]:16.4f}" for lk in LEVEL_KEYS)
                 + f" {a1['median_logdet'][SEL]:18.4f} {1.0:16.3f} {a1['nll_anchor']['median']:16.3f}")
        for arm in list(NEURAL_ARMS) + ["A7"]:
            ag = b["arms"][arm]["agg"]
            vrs = [b["volume_vs_A1"][f"{arm}_s{s}"]["median_paired_volume_ratio"] for s in SEEDS]
            L.append(f"{arm:4s} " + " ".join(f"{ms(ag, f'uncorrected.joint_coverage.{lk}'):>16s}"
                                              for lk in LEVEL_KEYS)
                     + f" {ms(ag, f'uncorrected.median_logdet.{SEL}'):>18s}"
                     + f" {np.mean(vrs):9.3f} +- {np.std(vrs, ddof=1):.3f}"
                     + f" {ms(ag, 'uncorrected.nll_anchor.median', 3):>16s}")
        p = b["per_seed"][PROD_NAME]["uncorrected"]
        L.append(f"{'A4_s1':5s}" + " ".join(f"{p['joint_coverage'][lk]:16.4f}" for lk in LEVEL_KEYS)
                 + f" {p['median_logdet'][SEL]:18.4f} "
                 + f"{b['volume_vs_A1'][PROD_NAME]['median_paired_volume_ratio']:16.3f} "
                 + f"{p['nll_anchor']['median']:16.3f}   (production, torch)")
        pn_ = b["production_numpy_metrics"]["uncorrected"]
        L.append(f"{'A4_s1':5s}" + " ".join(f"{pn_['joint_coverage'][lk]:16.4f}" for lk in LEVEL_KEYS)
                 + f" {pn_['median_logdet'][SEL]:18.4f} {'':16s} {pn_['nll_anchor']['median']:16.3f}"
                 + "   (production, numpy serving forward)")
        L.append("")
        L.append("Table 2. Per-component marginal coverage (uncorrected), R / S / W")
        L.append(f"{'arm':6s} " + " ".join(f"{'@' + lk:>26s}" for lk in LEVEL_KEYS))
        nat = b["arms"]["A1"]["native_marginal"]["marginal_coverage"]
        L.append(f"{'A1v2':6s} " + " ".join(f"{' / '.join(f'{v:.4f}' for v in nat[lk]):>26s}"
                                            for lk in LEVEL_KEYS) + "  (v2's own quantiles)")
        dj = b["arms"]["A1"]["diag_joint"]["uncorrected"]["marginal_coverage"]
        L.append(f"{'A1dg':6s} " + " ".join(f"{' / '.join(f'{v:.4f}' for v in dj[lk]):>26s}"
                                            for lk in LEVEL_KEYS) + "  (diag + marginal conformal)")
        for arm in list(NEURAL_ARMS) + ["A7"]:
            ag = b["arms"][arm]["agg"]
            L.append(f"{arm:6s} " + " ".join(
                f"{' / '.join(f'{ag[f'uncorrected.marginal_coverage.{lk}.{c}']['mean']:.4f}' for c in 'RSW'):>26s}"
                for lk in LEVEL_KEYS))
        L.append("")
        L.append("Table 3. Sharpness: median 0.954 per-component half-width (km) R / S W; corrected-set joint@0.954")
        L.append(f"{'A1v2':6s} native 0.954 quantile  "
                 + " / ".join(f"{v:.3f}" for v in b["arms"]["A1"]["native_marginal"]["median_quantile_km"][SEL]))
        L.append(f"{'A1dg':6s} diag+conformal       "
                 + " / ".join(f"{v:.3f}" for v in b["arms"]["A1"]["diag_joint"]["uncorrected"]
                              ["median_halfwidth_km"][SEL]))
        for arm in list(NEURAL_ARMS) + ["A7"]:
            ag = b["arms"][arm]["agg"]
            L.append(f"{arm:6s} uncorrected          "
                     + " / ".join(f"{ag[f'uncorrected.median_halfwidth_km.{SEL}.{c}']['mean']:.3f}" for c in "RSW")
                     + f"   corrected joint@0.954 {ms(ag, 'corrected.joint_coverage.' + SEL)}"
                     + f"  corrected med logdet {ms(ag, 'corrected.median_logdet.' + SEL)}")
        L.append("")
        L.append("Table 4. Mean correction: RMSE (km) R / S / W  (A0 = SGP4, mu = 0)")
        L.append(f"{'A0':6s} " + " / ".join(f"{v:.3f}" for v in b["arms"]["A0"]["rmse_km"])
                 + "   median |y| " + " / ".join(f"{v:.3f}" for v in b["arms"]["A0"]["medabs_km"]))
        for arm in NEURAL_ARMS:
            ag = b["arms"][arm]["agg"]
            L.append(f"{arm:6s} " + " / ".join(ms(ag, f"mean_correction.rmse_corrected_km.{c}", 3) for c in "RSW")
                     + "   median |y-mu| " + " / ".join(
                         f"{ag[f'mean_correction.medabs_corrected_km.{c}']['mean']:.3f}" for c in "RSW"))
        L.append("")
        L.append("Table 5. NLL (Gaussian) - mean is a tail statistic; median and 1%-trimmed mean")
        L.append(f"{'A1dg':6s} anchor (uncorr): mean {a1['nll_anchor']['mean']:.4g} median "
                 f"{a1['nll_anchor']['median']:.3f} trimmed {a1['nll_anchor']['trimmed_mean_1pct']:.3f}")
        for arm in list(NEURAL_ARMS) + ["A7"]:
            ag = b["arms"][arm]["agg"]
            L.append(f"{arm:6s} anchor (uncorr): mean {ms(ag, 'uncorrected.nll_anchor.mean', 3)} median "
                     f"{ms(ag, 'uncorrected.nll_anchor.median', 3)} trimmed "
                     f"{ms(ag, 'uncorrected.nll_anchor.trimmed_mean_1pct', 3)} | raw (y-mu, Sigma) median "
                     f"{ms(ag, 'nll_raw.median', 3)}")
        L.append("")
        L.append("Table 6. Joint coverage@0.954 by group, object-clustered bootstrap 95% CI "
                 f"({b['bootstrap']['reps']} reps)")
        for gname, gv in b["bootstrap"]["joint_coverage_0954_by_group"].items():
            for k, e in gv.items():
                parts = []
                for key in (PROD_NAME, "A4", "A7_s1", "A1"):
                    c = e[key]
                    parts.append(f"{key} {c['point']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]")
                L.append(f"  {gname[3:]:7s} {k:9s} n {e['n']:6d} obj {e['n_objects']:5d} | " + " | ".join(parts))
        L.append("")
        L.append("Table 7. Marginal coverage@0.954 R / S / W by type: A1 v2 native vs A4 (seed mean)")
        for t in TYPES:
            nb = b["arms"]["A1"]["native_marginal"]["by_type"].get(t)
            ag = b["arms"]["A4"]["agg"]
            if nb:
                L.append(f"  {t}: n {nb['n']:6d}  v2 " + " / ".join(f"{v:.4f}" for v in nb["marginal_coverage"][SEL])
                         + "   A4 " + " / ".join(
                             f"{ag[f'uncorrected.by_type.{t}.marginal_coverage.{SEL}.{c}']['mean']:.4f}"
                             for c in "RSW")
                         + f"   A4 joint {ms(ag, f'uncorrected.by_type.{t}.joint_coverage.{SEL}')}"
                         + f"   A1dg joint {b['arms']['A1']['diag_joint']['uncorrected']['by_type'][t]['joint_coverage'][SEL]:.4f}")
        L.append("")
        L.append("Table 8. Paired differences, object-clustered bootstrap 95% CI (arm = mean over seeds)")
        for lab, dv in b["bootstrap"]["differences"].items():
            c, l_ = dv["joint_coverage_0954"], dv["median_logdet_0954"]
            L.append(f"  {lab:9s} joint cov@0.954 {c['point']:+.4f} [{c['lo']:+.4f}, {c['hi']:+.4f}]   "
                     f"median logdet@0.954 {l_['point']:+.4f} [{l_['lo']:+.4f}, {l_['hi']:+.4f}]  "
                     f"P(boot>0) {l_['frac_gt_0']:.3f}")
        L.append("")
        L.append("Table 9. Learned correlation (median C entry) by regime, A4 seed mean; dT (K) by type")
        ag = b["arms"]["A4"]["agg"]
        for r in ["_global"] + REGIMES:
            if f"correlation_median.{r}.RS" in ag:
                L.append(f"  {r:9s} RS {ms(ag, f'correlation_median.{r}.RS', 3)}  RW "
                         f"{ms(ag, f'correlation_median.{r}.RW', 3)}  SW {ms(ag, f'correlation_median.{r}.SW', 3)}"
                         f"  |RS| p90 {ms(ag, f'correlation_median.{r}.RS_abs_p90', 3)}")
        for t in TYPES:
            L.append(f"  dT {t}: p10 {ms(ag, f'dT_K.{t}.p10', 1)}  p50 {ms(ag, f'dT_K.{t}.p50', 1)}  "
                     f"p90 {ms(ag, f'dT_K.{t}.p90', 1)}")
        L.append("")
        L.append("Table 10. Reliability: nominal vs empirical coverage (test), v2 vs PI-GAT A4_s1")
        rel = b["reliability"]
        L.append(f"  {'nominal':>8s} {'v2 R':>7s} {'v2 S':>7s} {'v2 W':>7s} {'v2dg jnt':>9s} "
                 f"{'A4 R':>7s} {'A4 S':>7s} {'A4 W':>7s} {'A4 jnt':>7s} {'A4 raw':>7s}")
        vm = rel["v2"].get("marginal_native", {}).get("marginal", {})
        pg = rel["pigat"][PROD_NAME]
        for i, g in enumerate(rel["grid"]):
            L.append(f"  {g:8.4f} " + " ".join(f"{vm[c][i]:7.4f}" if vm else "   -   " for c in "RSW")
                     + f" {rel['v2']['diag_joint']['joint'][i]:9.4f} "
                     + " ".join(f"{pg['marginal'][c][i]:7.4f}" for c in "RSW")
                     + f" {pg['joint'][i]:7.4f} {pg['joint_raw'][i]:7.4f}")
        L.append("")
        L.append("Table 11. Cross-object residual correlation (normalised by A4_s1 uncorrected sd), "
                 "snapshot-day bootstrap 95% CI")
        for lab, xc in b["cross_correlation"].items():
            for sub, xx in (("all", xc), ("ref<=0.5d", xc["ref_epochs_within_0p5d"])):
                st = xx["stats"]["pigat_uncorrected_sd"]
                for comp in "SRW":
                    e = st[comp]
                    parts = []
                    for kind in ("co_shell", "conjunction", "random_same_snapshot", "random_same_snapshot_regime"):
                        k = e.get(kind, {})
                        if k.get("n", 0) and k["rank"]["point"] is not None:
                            parts.append(f"{kind} n {k['n']} rank {k['rank']['point']:+.3f} "
                                         f"[{fmt(k['rank']['lo'], 3)}, {fmt(k['rank']['hi'], 3)}]")
                    d = e.get("co_shell_minus_random_same_snapshot_regime_rank")
                    if d and d["point"] is not None:
                        parts.append(f"shell-randreg {d['point']:+.3f} [{fmt(d['lo'], 3)}, {fmt(d['hi'], 3)}]")
                    L.append(f"  {lab:9s} {sub:9s} {comp}: " + " | ".join(parts))
        L.append("")
        ch = b["checks"]
        L.append(f"Checks: golden worst rel {max(ch['golden_worst_rel'].values()):.2e}; cal-table refit worst rel "
                 f"{max(v['conformal'] for v in ch['cal_table_refit_worst_rel'].values()):.2e}; serving parity "
                 f"max |dmu|/sd {b['serving_parity']['max_abs_mu_diff_over_sd']:.2e}, max rel Sigma diag "
                 f"{b['serving_parity']['max_rel_Sigma_diag']:.2e}, 0.954 decisions differing "
                 f"{b['serving_parity']['rows_joint_0954_decision_differs']}; gpu peak {ch['gpu_peak_mb']} MB")
        if "reproduction" in b["arms"]["A1"]:
            rp = b["arms"]["A1"]["reproduction"]
            L.append(f"v2 reproduction of its own test metrics: refit worst |diff| {rp['worst_abs_diff_refit']:.2e} "
                     f"(reproduced {rp['reproduced']}); served (rounded) coefficients worst |diff| "
                     f"{rp['worst_abs_diff_served']:.2e}; reliability curve worst |diff| "
                     f"{b['reliability']['v2']['marginal_native']['worst_abs_diff_vs_artifact']:.2e}")
    d = ev.get("downstream")
    if d:
        L.append("")
        L.append("FLOCK 4G-15 (62678) vs STARLINK (57077), TCA 2026-07-29 16:16:39, plan_now 2026-07-27 12:00")
        for key, r in d["flock"]["runs"].items():
            sg, pl = r["sigmas"], r["planner"]
            nb = sg["bands"]["nominal"]
            extra = (f" joint-cov {nb['combined_alongtrack_joint_cov_km']:.2f}"
                     if "combined_alongtrack_joint_cov_km" in nb else "")
            L.append(f"  {key:18s} mode {sg.get('context_mode')}: nominal sigma_S asset/object "
                     f"{nb['sigma_asset_km'][1]:.2f}/{nb['sigma_object_km'][1]:.2f} km; combined along-track: "
                     f"marginal {nb['combined_alongtrack_marginal_km']:.2f}{extra} projected "
                     f"{nb['combined_projected_on_asset_alongtrack_km']:.2f} km | Pc {sg['event']['pc']:.3e} "
                     f"[{sg['event']['pc_lo']:.3e}, {sg['event']['pc_hi']:.3e}]")
            det = pl.get("detail") or {}
            L.append(f"  {'':18s} planner: {pl['status']}; displacement "
                     f"{(pl.get('displacement_km') or det.get('best_displacement_km'))} km vs combined sigma "
                     f"{(pl.get('sigma_alongtrack_combined_km') or det.get('sigma_alongtrack_combined_km'))} km; "
                     f"failing test {det.get('failing_test')}")
        L.append(f"  backend test skip: {d['flock']['backend_test_skip']['lines']}")
        rp = d["replay"]
        L.append("")
        L.append("Iridium 33 / Cosmos 2251 replay (in memory, DB copy)")
        for m in ("quantile", "pigat"):
            r = rp[m]
            L.append(f"  {m:8s}: {r['n_points']} points, peak Pc {r['peak_pc']:.3e} at {r['peak_at']} "
                     f"(miss {r['peak_miss_km']:.3f} km); last as_of {r['last']['as_of']} Pc {r['last']['pc']:.3e} "
                     f"miss {r['last']['miss_km']:.3f} km; modes {r['context_modes']}; weather defaulted "
                     f"{r['weather_defaulted_all']}")
        if "paired" in rp:
            L.append(f"  Pc ratio pigat/v2: {json.dumps(jsonable(rp['paired']['pc_ratio_pigat_over_v2']))}")
            L.append(f"  combined along-track sigma ratio: "
                     f"{json.dumps(jsonable(rp['paired']['combined_alongtrack_sigma_ratio']))}")
        L.append(f"  stored replay_points vs v2 recomputation: {json.dumps(jsonable(rp['stored_replay_points']))}")
    return "\n".join(L) + "\n"


def explorer_payload(ev: dict, prod: dict) -> dict:
    """Compact pigat_report.json (schema: docs/pigat-design.md 6.2)."""
    b, d = ev["bench"], ev.get("downstream", {})
    hg = ev["hash_guard"]["sha256"]
    arms = []
    keys = ([f"uncorrected.joint_coverage.{lk}" for lk in LEVEL_KEYS]
            + [f"uncorrected.marginal_coverage.{lk}.{c}" for lk in LEVEL_KEYS for c in "RSW"]
            + [f"uncorrected.median_logdet.{SEL}"]
            + [f"uncorrected.median_halfwidth_km.{SEL}.{c}" for c in "RSW"]
            + ["uncorrected.nll_anchor.median", "uncorrected.nll_anchor.trimmed_mean_1pct",
               f"corrected.joint_coverage.{SEL}", f"corrected.median_logdet.{SEL}"]
            + [f"mean_correction.rmse_corrected_km.{c}" for c in "RSW"])
    a1 = b["arms"]["A1"]
    arms.append({"arm": "A0", "desc": ARM_DESC["A0"], "n_seeds": 0,
                 "rmse_km": b["arms"]["A0"]["rmse_km"]})
    a1u = a1["diag_joint"]["uncorrected"]
    a1m = {f"uncorrected.joint_coverage.{lk}": {"mean": a1u["joint_coverage"][lk], "std": 0.0} for lk in LEVEL_KEYS}
    a1m.update({f"uncorrected.marginal_coverage.{lk}.{c}": {"mean": a1["native_marginal"]["marginal_coverage"][lk][i],
                                                             "std": 0.0}
                for lk in LEVEL_KEYS for i, c in enumerate("RSW")})
    a1m[f"uncorrected.median_logdet.{SEL}"] = {"mean": a1u["median_logdet"][SEL], "std": 0.0}
    a1m.update({f"uncorrected.median_halfwidth_km.{SEL}.{c}": {"mean": a1u["median_halfwidth_km"][SEL][i], "std": 0.0}
                for i, c in enumerate("RSW")})
    a1m["uncorrected.nll_anchor.median"] = {"mean": a1u["nll_anchor"]["median"], "std": 0.0}
    a1m["uncorrected.nll_anchor.trimmed_mean_1pct"] = {"mean": a1u["nll_anchor"]["trimmed_mean_1pct"], "std": 0.0}
    arms.append({"arm": "A1", "desc": ARM_DESC["A1"], "n_seeds": 1, "metrics": a1m,
                 "volume_ratio_vs_A1": {"mean": 1.0, "std": 0.0},
                 "note": "marginal = v2's own quantiles; joint / logdet / NLL = diagonal Sigma + joint conformal"})
    for arm in list(NEURAL_ARMS) + ["A7"]:
        ag = b["arms"][arm]["agg"]
        vr = [b["volume_vs_A1"][f"{arm}_s{s}"]["median_paired_volume_ratio"] for s in SEEDS]
        arms.append({"arm": arm, "desc": ARM_DESC[arm], "n_seeds": 3,
                     "metrics": {k: ag[k] for k in keys if k in ag},
                     "volume_ratio_vs_A1": {"mean": float(np.mean(vr)), "std": float(np.std(vr, ddof=1))}})
    rel = b["reliability"]
    vm = rel["v2"].get("marginal_native", {}).get("marginal")
    reliability = {"grid": rel["grid"],
                   "v2": {"marginal": vm, "joint_diag": rel["v2"]["diag_joint"]["joint"]},
                   "pigat": {"seed": PROD_NAME, "marginal": rel["pigat"][PROD_NAME]["marginal"],
                             "joint": rel["pigat"][PROD_NAME]["joint"],
                             "joint_raw": rel["pigat"][PROD_NAME]["joint_raw"],
                             "joint_isolated": rel["pigat"]["A7_s1"]["joint"]}}
    by = {}
    for gname in ("by_regime", "by_type", "by_bucket"):
        by[gname] = {}
        for k, e in b["bootstrap"]["joint_coverage_0954_by_group"][gname].items():
            nat = a1["native_marginal"][gname].get(k, {})
            pr = b["per_seed"][PROD_NAME]["uncorrected"][gname].get(k, {})
            by[gname][k] = {"n": e["n"], "n_objects": e["n_objects"],
                            "pigat_joint_0954": {x: e[PROD_NAME][x] for x in ("point", "lo", "hi")},
                            "pigat_isolated_joint_0954": {x: e["A7_s1"][x] for x in ("point", "lo", "hi")},
                            "v2_diag_joint_0954": {x: e["A1"][x] for x in ("point", "lo", "hi")},
                            "pigat_marginal_0954": pr.get("marginal_coverage", {}).get(SEL),
                            "v2_marginal_0954": nat.get("marginal_coverage", {}).get(SEL),
                            "pigat_median_logdet_0954": pr.get("median_logdet_0954")}
    corr = {r: {p: b["per_seed"][PROD_NAME]["correlation_median"][r][p] for p in ("RS", "RW", "SW", "n")}
            for r in b["per_seed"][PROD_NAME]["correlation_median"]}
    xc_main = b["cross_correlation"][b["split"]]["stats"]["pigat_uncorrected_sd"]
    xsum = {comp: {kind: ({"n": v["n"], "rank": {x: v["rank"][x] for x in ("point", "lo", "hi")},
                           "pearson": {x: v["pearson"][x] for x in ("point", "lo", "hi")}} if v.get("n") else {"n": 0})
                   for kind, v in xc_main[comp].items() if not kind.startswith("co_shell_minus")}
            for comp in "RSW"}
    for comp in "RSW":
        for kind, v in xc_main[comp].items():
            if kind.startswith("co_shell_minus"):
                xsum[comp][kind] = {x: v[x] for x in ("point", "lo", "hi")}
    examples = []
    if d.get("flock"):
        fr = d["flock"]["runs"].get("db_copy_pigat"), d["flock"]["runs"].get("db_copy_quantile")
        if fr[0] and fr[1]:
            for who, k_cov, k_sig in (("FLOCK 4G-15 (62678) at TCA", "cov_asset_rsw_km2", "sigma_asset_km"),
                                      ("STARLINK (57077) at TCA", "cov_object_rsw_km2", "sigma_object_km")):
                cv = np.asarray(fr[0]["sigmas"]["bands"]["nominal"][k_cov])
                sv = np.asarray(fr[1]["sigmas"]["bands"]["nominal"][k_sig])
                examples.append({"label": who, "level": 0.683, "frame": "RSW", "units": "km^2",
                                 "pigat_cov": cv, "pigat_corr": corr_from_cov(cv[None])[0],
                                 "v2_cov_diag": np.diag(sv ** 2),
                                 "source": "flock_sigmas on a DB copy (catalog_graph mode)"})
    ex = b["example_row"]
    examples.append({"label": f"test row, NORAD {ex['norad_id']} ({ex['object_type']}, leo_mid, "
                              f"tau {ex['tau_days']:.2f} d)", "level": 0.683, "frame": "RSW", "units": "km^2",
                     "pigat_cov": ex["pigat_cov_nominal_rsw_km2"], "pigat_corr": ex["pigat_corr"],
                     "v2_cov_diag": ex["v2_cov_nominal_rsw_km2"], "y_km": ex["y_km"], "rule": ex["rule"]})
    flock = {}
    if d.get("flock"):
        for key, r in d["flock"]["runs"].items():
            nb = r["sigmas"]["bands"]["nominal"]
            pl = r["planner"]
            det = pl.get("detail") or {}
            flock[key] = {"context_mode": r["sigmas"].get("context_mode"),
                          "sigma_S_asset_km": nb["sigma_asset_km"][1], "sigma_S_object_km": nb["sigma_object_km"][1],
                          "combined_alongtrack_marginal_km": nb["combined_alongtrack_marginal_km"],
                          "combined_alongtrack_joint_cov_km": nb.get("combined_alongtrack_joint_cov_km"),
                          "combined_projected_km": nb["combined_projected_on_asset_alongtrack_km"],
                          "pc": r["sigmas"]["event"]["pc"], "planner_status": pl["status"],
                          "planner_displacement_km": (pl.get("displacement_km") or det.get("best_displacement_km")),
                          "planner_sigma_alongtrack_combined_km": (pl.get("sigma_alongtrack_combined_km")
                                                                          or det.get("sigma_alongtrack_combined_km")),
                          "failing_test": det.get("failing_test")}
        flock = {"event": d["flock"]["event"], "runs": flock,
                 "backend_test_skip": d["flock"]["backend_test_skip"]["lines"]}
    replay = {}
    if d.get("replay"):
        rp = d["replay"]
        replay = {"scenario": rp["scenario"]}
        for m in ("quantile", "pigat"):
            r = rp[m]
            replay[m] = {"n_points": r["n_points"], "peak_pc": r["peak_pc"], "peak_at": r["peak_at"],
                         "context_modes": r["context_modes"], "weather_defaulted_all": r["weather_defaulted_all"],
                         "series": [[p["as_of"][:19], p["pc"], round(p["miss_km"], 4)] for p in r["points"]]}
        replay["paired"] = rp.get("paired")
    return {
        "kind": "pigat_eval_report", "version": 1,
        "provenance": {"arm": prod["arm"], "seed": prod["seed"], "selected_by": prod["selected_by"],
                       "production_sha256": hg.get("backend/ml_artifacts/pigat_model.json"),
                       "v2_sha256": hg.get("backend/ml_artifacts/uncertainty_model.json"),
                       "run_sha256": {Path(k).stem: v for k, v in hg.items() if "/pigat_runs/" in k},
                       "eval_date": ev["generated_at"], "split": b["split"], "rows": b["split_info"]["rows"],
                       "objects": b["split_info"]["objects"], "script": "training/eval_pigat.py",
                       "protocol": "docs/pigat-design.md 6 / 6.1 (pre-registered), schema 6.2",
                       "limitations": [
                           "object split over shared snapshot days: query weather identifies the day, so PI-GAT "
                           "can learn day-level error levels from fit objects; v2's inputs cannot (6.1 audit)",
                           "metrics are conditional on no detected maneuver (v2's screen)",
                           "mean NLL is a tail statistic; medians and 1%-trimmed means are reported"]},
        "levels": LEVELS,
        "arms": arms,
        "reliability": reliability,
        "coverage_by_group": by,
        "correlation_by_regime": corr,
        "bootstrap": {"reps": b["bootstrap"]["reps"], "cluster": b["bootstrap"]["cluster"],
                      "differences": b["bootstrap"]["differences"]},
        "cross_correlation": {"normalisation": "y / sqrt(diag(Sigma + mu mu^T)) of A4_s1",
                              "statistic": "rank correlation of the symmetrised pair sample, snapshot-day bootstrap",
                              "split": b["split"], "components": xsum},
        "flock": flock,
        "replay": replay,
        "examples": examples,
    }


# ================================================================ main ===
def main(argv=None) -> int:
    global _LOG_PATH
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["bench", "downstream", "all", "report"])
    ap.add_argument("--split", choices=["test", "val"], default="test",
                    help="test (the benchmark) or val (development dry run; requires --out-dir)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--scratch", required=False, help="scratch dir for DB copies (downstream)")
    ap.add_argument("--out-dir", default=None, help="where eval.json / eval.txt go (default pigat_runs)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir) if args.out_dir else RUN_DIR
    if args.split == "val" and out_dir.resolve() == RUN_DIR.resolve():
        raise SystemExit("--split val is a dry run: pass --out-dir outside data/training/pigat_runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    _LOG_PATH = out_dir / "eval.log"
    eval_path = out_dir / "eval.json"
    ev = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    guard = HashGuard(guarded_paths())
    log(f"eval_pigat {args.stage} split {args.split}: {len(guard.ref)} frozen files hashed")
    ev["hash_guard_initial"] = guard.to_dict()
    if args.stage in ("bench", "all"):
        device = tp.resolve_device(args.device)
        if device.type != "cuda":
            log("WARNING: not on GPU 0 (explicit --device)")
        log(f"device {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'})")
        ev["bench"] = jsonable(stage_bench(args, guard, device))
    if args.stage in ("downstream", "all"):
        if not args.scratch:
            raise SystemExit("downstream needs --scratch (DB copies are made there)")
        scratch = Path(args.scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        down = {"flock": stage_flock(scratch), "replay": stage_replay(scratch)}
        ev["downstream"] = jsonable(down)
        guard.verify("after downstream")
    guard.verify("end")
    ev["hash_guard"] = guard.to_dict()
    ev["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ev["torch"] = torch.__version__
    eval_path.write_text(json.dumps(jsonable(ev), indent=1), encoding="utf-8")
    if "bench" in ev:
        (out_dir / "eval.txt").write_text(text_report(ev), encoding="ascii", errors="replace")
        if args.split == "test" and "downstream" in ev:
            prod = json.loads(PROD_PATH.read_text(encoding="utf-8"))
            rep = jsonable(explorer_payload(ev, prod))
            text = json.dumps(rep, separators=(",", ":"))
            if len(text) > 300_000:
                raise RuntimeError(f"pigat_report.json would be {len(text)} bytes (> 300 KB)")
            REPORT_PATH.write_text(text + "\n", encoding="utf-8")
            log(f"wrote {REPORT_PATH} ({len(text) / 1024:.1f} KB)")
        elif args.split == "val":
            prod = json.loads(PROD_PATH.read_text(encoding="utf-8"))
            if "downstream" in ev:
                rep = jsonable(explorer_payload(ev, prod))
                (out_dir / "pigat_report_dryrun.json").write_text(json.dumps(rep, separators=(",", ":")),
                                                                  encoding="utf-8")
    log(f"wrote {eval_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
