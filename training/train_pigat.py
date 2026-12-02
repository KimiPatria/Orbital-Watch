"""Train PI-GAT arms, fit the conformal layer, write the production artifact.

Contract: docs/pigat-design.md sections 3-6 and 8 (the pre-registered
protocol is section 6.1 -- it was written before any of these runs).

Data use is the point of this file as much as the model is:
* gradients only from `keep & fit` rows, early stopping on `val`, every
  hyperparameter / seed choice on `val`, conformal tables fitted on `cal`;
* **no test row is ever moved to the device, forwarded, or scored here**.
  The device cache is built from fit|val|cal queries only (`assert_not_test`),
  every forward is by split name and `test` is refused (`guard_split`), and
  each run ends by checking that no row it touched is a test row (the touched
  mask is saved in the per-epoch checkpoint, so a resumed run's check covers
  the epochs before the resume too). `main` also derives the test *objects*
  independently from error_dataset.csv (v2's split, test taken positively as
  the last 20% of shuffled objects, not as a complement) and refuses to start
  if the split masks or the device cache disagree with it. Phase 3 reads the
  test split once per arm, after the production model is frozen.

Stages (each run writes its own JSON; re-running skips finished runs unless
--force, and an interrupted run resumes from its per-epoch checkpoint):

    sweep   A4 seed 0, the 2x2x2 grid of section 6.1, reduced epochs
    seeds   A2..A6 x seeds 0,1,2 with the sweep's winning config
    select  summary.json (all runs, mean +- std per arm, sweep table,
            selection) and backend/ml_artifacts/pigat_model.json
    all     the three in order

Usage (repo root):
    backend/.venv/Scripts/python.exe training/train_pigat.py all
    backend/.venv/Scripts/python.exe training/train_pigat.py seeds --arms A4 --seeds 0
Log: data/training/pigat_runs/train.log (ASCII only, cp1252 console).

A training step is one snapshot's fit queries, or a chunk of at most
`chunk` of them (the context is re-encoded per chunk): ~60% of the fit rows
sit on three snapshots, and with one Adam step per whole snapshot those three
updates would carry most of each epoch. The loss of a step is weighted by its
row count over the epoch's mean rows per step (contract 8), physics terms
included.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _common  # noqa: F401  (puts backend/ on sys.path)
import torch

import graph_data as gd
import physics_loss as pl
import pigat_model as pm
import smoke_pigat as sp
from app.ml import pigat_features as pf
from app.ml import pigat_nn as pn
from app.ml.features import UNCERTAINTY_LEVELS, SIGMA_ANCHOR_LEVEL, min_calibration_samples

RUN_DIR = _common.TRAINING_DATA_DIR / "pigat_runs"
PROD_PATH = _common.ARTIFACT_DIR / "pigat_model.json"
V2_PATH = _common.ARTIFACT_DIR / "uncertainty_model.json"
LEVELS = [float(x) for x in UNCERTAINTY_LEVELS]
LEVEL_KEYS = [str(x) for x in LEVELS]
REGIMES = list(pf.REGIME_NAMES)
SEL_LEVEL = 0.954
COVERAGE_WINDOW = (0.934, 0.974)
TIE_TOL = 1e-6
TRAIN_SPLITS = ("fit", "val", "cal")      # everything this script may touch
SELECTED_BY = ("Pre-registered (docs/pigat-design.md 6.1): A4 seed with the lowest val median "
               "log det of the uncorrected 0.954 joint covariance after Mondrian joint conformal "
               "fitted on cal, subject to val joint coverage at 0.954 in [0.934, 0.974]; "
               "ties (< 1e-6) or no eligible seed -> lowest val mean Gaussian NLL.")

ARMS = {
    "A2": {"use_graph": False, "zero_physics": False, "diag": False, "conj": False},
    "A3": {"use_graph": True, "zero_physics": True, "diag": False, "conj": False},
    "A4": {"use_graph": True, "zero_physics": False, "diag": False, "conj": False},
    "A5": {"use_graph": True, "zero_physics": False, "diag": True, "conj": False},
    "A6": {"use_graph": True, "zero_physics": False, "diag": False, "conj": True},
}
ARM_DESC = {"A2": "MLP + physics (no graph)", "A3": "GAT, no physics", "A4": "PI-GAT (production arm)",
            "A5": "PI-GAT diagonal", "A6": "PI-GAT + conjunction edges",
            "A7": "A4 evaluated with all edges removed (isolated mode)"}

BASE_HP = {"lr": 1e-3, "lam_kep": 1.0, "lam_drag": 1.0, "huber_delta": None,
           "weight_decay": 1e-4, "max_epochs": 80, "patience": 10, "plateau_patience": 4,
           "plateau_factor": 0.5, "warmup_epochs": 1, "grad_clip": 5.0, "chunk": 512,
           "k_col": 4, "use_j2": True, "min_delta": 1e-4}
SWEEP_GRID = [{"lr": lr, "lam_kep": lam, "lam_drag": lam, "huber_delta": hd}
              for lr in (1e-3, 3e-3) for lam in (0.1, 1.0) for hd in (None, 3.0)]
SWEEP_EPOCHS = {"max_epochs": 30, "patience": 6}

_LOG_PATH: Path | None = None


def log(msg: str) -> None:
    line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    line = line.encode("ascii", "replace").decode("ascii")
    print(line, flush=True)
    if _LOG_PATH is not None:
        with open(_LOG_PATH, "a", encoding="ascii", errors="replace") as fh:
            fh.write(line + "\n")


# ------------------------------------------------------------- guards ----
def guard_split(split: str) -> str:
    """Only fit / val / cal may be forwarded or scored here."""
    if split == "test":
        raise RuntimeError("train_pigat must never forward or score the test split")
    if split not in TRAIN_SPLITS:
        raise ValueError(f"unknown split {split!r}")
    return split


def assert_not_test(row_mask: np.ndarray, masks: dict, what: str = "rows") -> None:
    if np.any(np.asarray(row_mask, bool) & masks["test"]):
        raise RuntimeError(f"{what} include test-split rows; the test split is phase 3's")


def independent_test_norads(csv_path: Path, threshold: float) -> np.ndarray:
    """Test-split NORAD ids recomputed from error_dataset.csv, not from the
    graph dataset or `masks`: v2's split (train_uncertainty.main: keep =
    maneuver_score < threshold, default_rng(42) shuffle of the unique kept
    ids) with test taken *positively* as the objects after the first 80%.
    `graph_data.v2_split_masks` defines test as the complement of fit|cal, so
    a check against its own `test` mask cannot fail (audit F1, leakage lens)."""
    import csv
    ids, manv = [], []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ids.append(int(row["norad_id"]))
            manv.append(float(row.get("maneuver_score", 0.0)))
    ids, manv = np.asarray(ids), np.asarray(manv)
    uniq = np.unique(ids[manv < threshold])
    np.random.default_rng(42).shuffle(uniq)
    return np.sort(uniq[int(0.8 * len(uniq)):])


def assert_cache_disjoint(cache: list, test_norads: np.ndarray) -> None:
    """No query object in the device cache is a test object (independent set)."""
    cached = np.concatenate([c.norad for c in cache]) if cache else np.zeros(0, np.int64)
    hit = np.intersect1d(cached, np.asarray(test_norads))
    if len(hit):
        raise RuntimeError(f"device cache holds {len(hit)} test-split objects "
                           f"(e.g. {hit[:3].tolist()}); the test split is phase 3's")


def resolve_device(arg: str):
    """GPU 0 unless the caller names another device; never a silent CPU
    fallback (the user's rule: training runs on GPU 0, stop if CUDA is absent)."""
    dev = torch.device(arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"--device {arg}: CUDA is not available; refusing to fall back to CPU "
                         "(pass --device cpu explicitly for a CPU run)")
    return dev


# --------------------------------------------------------- device cache --
class DevSnap:
    """One snapshot on the device, restricted to fit|val|cal queries."""

    def __init__(self, snap: gd.Snapshot, masks: dict, device, keep_conj: bool):
        sm = gd.snapshot_masks(snap, masks)
        allowed = sm["fit"] | sm["val"] | sm["cal"]
        if np.any(allowed & sm["test"]):
            raise RuntimeError("split masks overlap test")
        g = sp.snapshot_tensors(snap, device, conj=False, query_mask=allowed)
        self.day, self.n_ctx = snap.day, snap.n_ctx
        self.ctx = (g["ctx_x"], g["ctx_ei"], g["ctx_ea"])
        self.q_x, self.q_ei, self.q_ea = g["q_x"], g["q_ei"], g["q_ea"]
        self.tau, self.y, self.phys = g["q_tau"], g["y"], g["phys"]
        self.n = g["n_query"]
        if keep_conj:
            gc = sp.snapshot_tensors(snap, device, conj=True, query_mask=allowed)
            self.qc_ei, self.qc_ea = gc["q_ei"], gc["q_ea"]
        else:
            self.qc_ei = self.qc_ea = None
        sel = np.flatnonzero(allowed)
        self.rows = snap.q_row[sel]
        self.norad = np.asarray(snap.q_norad[sel])
        self.regime = np.asarray(snap.q_regime[sel])
        self.type = np.asarray(snap.q_type[sel])
        self.split = {k: sm[k][sel] for k in TRAIN_SPLITS}
        self.device = device

    def subset(self, idx: np.ndarray, conj: bool, isolated: bool = False) -> dict:
        dev = self.device
        sel = torch.as_tensor(idx, dtype=torch.int64, device=dev)
        ei, ea = (self.qc_ei, self.qc_ea) if conj else (self.q_ei, self.q_ea)
        if isolated:
            fe = ea.shape[1]
            ei = torch.zeros((2, 0), dtype=torch.int64, device=dev)
            ea = torch.zeros((0, fe), dtype=self.q_ea.dtype, device=dev)
            ctx = (torch.zeros((0, self.ctx[0].shape[1]), dtype=self.ctx[0].dtype, device=dev),
                   torch.zeros((2, 0), dtype=torch.int64, device=dev),
                   torch.zeros((0, self.ctx[2].shape[1]), dtype=self.ctx[2].dtype, device=dev))
        else:
            remap = torch.full((self.n,), -1, dtype=torch.int64, device=dev)
            remap[sel] = torch.arange(len(idx), device=dev)
            k = remap[ei[1]] >= 0
            ei = torch.stack([ei[0, k], remap[ei[1, k]]])
            ea = ea[k]
            ctx = self.ctx
        return {"ctx_x": ctx[0], "ctx_ei": ctx[1], "ctx_ea": ctx[2], "q_x": self.q_x[sel],
                "q_ei": ei, "q_ea": ea, "q_tau": self.tau[sel], "y": self.y[sel],
                "phys": self.phys[sel], "n": len(idx)}


def build_cache(ds, masks: dict, device, keep_conj: bool,
                test_norads: np.ndarray | None = None) -> list[DevSnap]:
    """Device cache of fit|val|cal queries. The mask check below is structural
    (test is the complement of fit|cal); `test_norads`, when given, is the
    independently derived test object set and is the check that can fail."""
    allowed = masks["fit"] | masks["val"] | masks["cal"]
    assert_not_test(allowed, masks, "the device cache")
    cache = [DevSnap(s, masks, device, keep_conj) for s in ds]
    if test_norads is not None:
        assert_cache_disjoint(cache, test_norads)
    return cache


def ctx_bucket(n_ctx: int) -> str:
    if n_ctx == 0:
        return "empty"
    if n_ctx < 1000:
        return "lt1k"
    if n_ctx < 10000:
        return "1k_10k"
    return "ge10k"


BUCKETS = ["empty", "lt1k", "1k_10k", "ge10k"]


# ----------------------------------------------------------- model ------
def make_config(arm: str, scale: np.ndarray) -> pm.PigatConfig:
    a = ARMS[arm]
    return pm.PigatConfig(f_node=len(pf.NODE_FEATURES), f_edge=len(pf.EDGE_FEATURES),
                          use_graph=a["use_graph"], diag=a["diag"],
                          mu_scale_km=[float(v) for v in scale],
                          log_sigma_bias=[float(math.log(v)) for v in scale])


def lambdas(arm: str, hp: dict) -> tuple[float, float]:
    return (0.0, 0.0) if ARMS[arm]["zero_physics"] else (float(hp["lam_kep"]), float(hp["lam_drag"]))


def epoch_steps(cache: list[DevSnap], chunk: int, rng: np.random.Generator) -> list[tuple]:
    steps = []
    for si, s in enumerate(cache):
        idx = np.flatnonzero(s.split["fit"])
        if len(idx) == 0:
            continue
        idx = rng.permutation(idx)
        n_chunks = max(1, math.ceil(len(idx) / chunk)) if chunk else 1
        for part in np.array_split(idx, n_chunks):
            steps.append((si, np.sort(part)))
    order = rng.permutation(len(steps))
    return [steps[i] for i in order]


def train_epoch(model, opt, cache, hp, arm, rng, gen, device, touched, epoch: int = 0) -> dict:
    model.train()
    conj = ARMS[arm]["conj"]
    lam_kep, lam_drag = lambdas(arm, hp)
    steps = epoch_steps(cache, int(hp["chunk"]), rng)
    n_rows = sum(len(p) for _, p in steps)
    nbar = n_rows / max(1, len(steps))
    tot = {"nll": 0.0, "kep": 0.0, "drag": 0.0, "prior": 0.0, "r_kep_med": 0.0, "r_drag_med": 0.0}
    base_lrs = [gp["lr"] for gp in opt.param_groups]
    warm_steps = int(hp["warmup_epochs"]) * len(steps)
    for i_step, (si, idx) in enumerate(steps):
        if warm_steps and epoch * len(steps) + i_step < warm_steps:   # linear per-step warm-up
            frac = (epoch * len(steps) + i_step + 1) / warm_steps
            for gp, lr in zip(opt.param_groups, base_lrs):
                gp["lr"] = lr * frac
        s = cache[si]
        touched[s.rows[idx]] = True
        g = s.subset(idx, conj)
        opt.zero_grad(set_to_none=True)
        h_q = model.encode(g["ctx_x"], g["ctx_ei"], g["ctx_ea"], g["q_x"], g["q_ei"], g["q_ea"])
        d = model.distribution(h_q, g["q_tau"])
        nll = pl.gaussian_nll(g["y"], d["mu"], d["chol"], huber_delta=hp["huber_delta"]).mean()
        dT, g_free = model.drag_latents(h_q)
        tau_col = pl.sample_collocation(g["n"], int(hp["k_col"]), device=device, generator=gen)
        terms = pl.physics_terms(model.head_fn(h_q), tau_col, g["phys"], pf.QUERY_PHYSICS, dT, g_free,
                                 lam_kep=lam_kep, lam_drag=lam_drag, use_j2=bool(hp["use_j2"]))
        w = g["n"] / nbar
        loss = w * (nll + terms["total"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss on snapshot day {s.day}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(hp["grad_clip"]))
        opt.step()
        f = g["n"] / n_rows
        tot["nll"] += f * float(nll.detach())
        for k in ("kep", "drag", "prior"):
            tot[k] += f * float(terms[k].detach())
        tot["r_kep_med"] += f * float(terms["r_kep_abs_med"])
        tot["r_drag_med"] += f * float(terms["r_drag_abs_med"])
    for gp, lr in zip(opt.param_groups, base_lrs):
        gp["lr"] = lr
    tot["steps"] = len(steps)
    return tot


# ------------------------------------------------------- eval forward ---
@torch.no_grad()
def forward_split(model, cache, split: str, arm: str, isolated: bool, touched) -> dict:
    """Eval-mode outputs (float64 numpy) for every row of `split`."""
    guard_split(split)
    model.eval()
    conj = ARMS[arm]["conj"]
    cfg = model.cfg.to_dict()
    raws, dts, gfs, ys, rows, regs, types, buckets, taus = [], [], [], [], [], [], [], [], []
    for s in cache:
        idx = np.flatnonzero(s.split[split])
        if len(idx) == 0:
            continue
        touched[s.rows[idx]] = True
        g = s.subset(idx, conj, isolated=isolated)
        h_q = model.encode(g["ctx_x"], g["ctx_ei"], g["ctx_ea"], g["q_x"], g["q_ei"], g["q_ea"])
        raws.append(model.head_raw(h_q, g["q_tau"]).double().cpu().numpy())
        dT, g_free = model.drag_latents(h_q)
        dts.append(dT.double().cpu().numpy())
        gfs.append(g_free.double().cpu().numpy())
        ys.append(g["y"].double().cpu().numpy())
        taus.append(g["q_tau"].double().cpu().numpy())
        rows.append(s.rows[idx])
        regs.append(s.regime[idx])
        types.append(s.type[idx])
        # bucket = the snapshot's catalog size, also in isolated mode (so A7 vs A4 compares like rows)
        buckets.append(np.full(len(idx), ctx_bucket(s.n_ctx), dtype=object))
    raw = np.concatenate(raws)
    out = pn.covariance_from_raw(raw, cfg)
    out.update({"dT": np.concatenate(dts), "g_free": np.concatenate(gfs), "y": np.concatenate(ys),
                "tau": np.concatenate(taus), "rows": np.concatenate(rows),
                "regime": np.concatenate(regs), "type": np.concatenate(types),
                "bucket": np.concatenate(buckets)})
    return out


def val_objective(model, cache, arm, huber_delta, touched) -> dict:
    """Mean val NLL (plain, and the training likelihood) -- NLL only."""
    o = forward_split(model, cache, "val", arm, False, touched)
    m2 = pn.mahalanobis(o["y"] - o["mu"], o["Sigma"]) ** 2
    half_logdet = 0.5 * np.linalg.slogdet(o["Sigma"])[1]
    plain = 0.5 * m2 + half_logdet + 1.5 * math.log(2 * math.pi)
    if huber_delta is None:
        obj = plain
    else:
        m = np.sqrt(m2)
        quad = np.where(m <= huber_delta, 0.5 * m2, huber_delta * (m - 0.5 * huber_delta))
        obj = quad + half_logdet + 1.5 * math.log(2 * math.pi)
    return {"objective": float(obj.mean()), "nll_plain": float(plain.mean())}


def physics_residuals(model, cache, split: str, arm: str, touched, k_col=4, seed=1234) -> dict:
    """Dimensionless |r_kep| and |r_drag| (the physics_terms scaling) at
    seeded collocation ages, eval mode -- a diagnostic for every arm."""
    guard_split(split)
    model.eval()
    conj = ARMS[arm]["conj"]
    dev = next(model.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    kep, drag = [], []
    names = pf.QUERY_PHYSICS
    for s in cache:
        idx = np.flatnonzero(s.split[split])
        if len(idx) == 0:
            continue
        touched[s.rows[idx]] = True
        g = s.subset(idx, conj)
        with torch.no_grad():
            h_q = model.encode(g["ctx_x"], g["ctx_ei"], g["ctx_ea"], g["q_x"], g["q_ei"], g["q_ea"])
            dT, g_free = model.drag_latents(h_q)
        tau = pl.sample_collocation(g["n"], k_col, device=dev, generator=gen).requires_grad_(True)
        with torch.enable_grad():
            mu, sigma = model.head_fn(h_q)(tau)
            n = pl.physics_column(g["phys"], names, "n_rad_day")[:, None]
            _, kappa, beta = pl.ss_coefficients(pl.physics_column(g["phys"], names, "sma_km"),
                                                pl.physics_column(g["phys"], names, "inc_rad"), True)
            (d_s,) = torch.autograd.grad(mu[..., 1].sum(), tau, create_graph=True)
            (d2_s,) = torch.autograd.grad(d_s.sum(), tau)
        gf = pl.drag_forcing(g["phys"], names, dT, g_free)
        r_kep = (d_s + kappa[:, None] * n * mu[..., 0]) / (sigma[..., 1] / tau + kappa[:, None] * n * sigma[..., 0])
        r_drag = (d2_s + beta[:, None] * gf[:, None]) / (sigma[..., 1] / tau ** 2)
        kep.append(r_kep.detach().abs().double().cpu().numpy().ravel())
        drag.append(r_drag.detach().abs().double().cpu().numpy().ravel())
    kep, drag = np.concatenate(kep), np.concatenate(drag)
    return {"r_kep_abs_median": float(np.median(kep)), "r_kep_abs_p90": float(np.percentile(kep, 90)),
            "r_drag_abs_median": float(np.median(drag)),
            "r_drag_abs_p90": float(np.percentile(drag, 90))}


# --------------------------------------------------------- conformal ----
def residual_sets(o: dict) -> dict:
    """The two residual sets of contract 5: uncorrected e = y with
    Sigma' = Sigma + mu mu^T, corrected e = y - mu with Sigma."""
    return {"uncorrected": (o["y"], pn.uncorrected_covariance(o["Sigma"], o["mu"])),
            "corrected": (o["y"] - o["mu"], o["Sigma"])}


def _mondrian_filled(scores: np.ndarray, regimes: np.ndarray, level: float) -> tuple[dict, list]:
    q, fell = pn.mondrian_quantiles(scores, regimes, level, REGIMES)
    return {r: q.get(r, q["_global"]) for r in REGIMES + ["_global"]}, fell


def full_fallbacks(n: dict) -> list[str]:
    """Regimes whose cal count is below max(min_calibration_samples(L), 50)
    at *every* level -- their whole entry is the `_global` one."""
    need = min(max(min_calibration_samples(L), 50) for L in LEVELS)
    return [r for r in REGIMES if int(n.get(r, 0)) < need]


def conformal_tables(o: dict) -> dict:
    """Section 5.1 'conformal' block from calibration outputs. Every regime
    carries every level; a (regime, level) without enough samples holds the
    `_global` value (the per-level rule of train_uncertainty.calibrate), and
    `fallbacks` lists the regimes that fell back at *every* level, i.e. whose
    entry is `_global` throughout. Serving reads a listed regime as `_global`
    and any other regime's own entry (`pigat_nn.conformal_table_regime`), so
    both serve exactly these values. Audit fix: `fallbacks` used to be the
    union over levels, which made serving use `_global` at every level for a
    regime (meo, 86 cal rows) that keeps its own quantiles below 0.997, while
    the val metrics used the stored per-level values."""
    out = {}
    reg = o["regime"]
    for name, (e, S) in residual_sets(o).items():
        d = pn.mahalanobis(e, S)
        ms = pn.marginal_scores(e, S)
        joint = {r: {} for r in REGIMES + ["_global"]}
        marg = {r: {} for r in REGIMES + ["_global"]}
        fallbacks = set(REGIMES)
        for L, lk in zip(LEVELS, LEVEL_KEYS):
            qj, fell = _mondrian_filled(d, reg, L)
            fallbacks &= set(fell)
            qk = []
            for k in range(3):
                qm, fell_k = _mondrian_filled(ms[:, k], reg, L)
                fallbacks &= set(fell_k)
                qk.append(qm)
            for r in REGIMES + ["_global"]:
                joint[r][lk] = float(qj[r])
                marg[r][lk] = [float(qk[k][r]) for k in range(3)]
        n = {r: int((reg == r).sum()) for r in REGIMES}
        n["_global"] = int(len(reg))
        if sorted(fallbacks) != sorted(full_fallbacks(n)):
            raise RuntimeError(f"fallback bookkeeping disagrees with the counts: {fallbacks}")
        out[name] = {"joint": joint, "marginal": marg, "n": n,
                     "fallbacks": [r for r in REGIMES if r in fallbacks]}
    return out


def _lookup(tab: dict, key: str, regimes: np.ndarray, lk: str) -> np.ndarray:
    """Per-row table values of conformal set `tab` (`key` joint | marginal) at
    level `lk`, chosen by the serving rule (pigat_nn.conformal_table_regime)."""
    use = {r: pn.conformal_table_regime(tab, r) for r in np.unique(regimes)}
    return np.array([tab[key][use[r]][lk] for r in regimes], dtype=float)


def _q(a: np.ndarray, qs=(10, 25, 50, 75, 90)) -> dict:
    if len(a) == 0:
        return {"n": 0}
    return {"n": int(len(a)), **{f"p{q}": float(np.percentile(a, q)) for q in qs},
            "mean": float(np.mean(a))}


def split_metrics(o: dict, tables: dict) -> dict:
    """Val metrics of one forward under the cal-fitted tables (no floor / cap)."""
    reg, typ, bkt = o["regime"], o["type"], o["bucket"]
    chi = {lk: pn.chi2_3_quantile(L) for L, lk in zip(LEVELS, LEVEL_KEYS)}
    sel_lk = str(SEL_LEVEL)
    res = {"n": int(len(reg))}
    per_row = {}
    for name, (e, S) in residual_sets(o).items():
        t = tables[name]
        d = pn.mahalanobis(e, S)
        ms = pn.marginal_scores(e, S)
        logdet = np.linalg.slogdet(S)[1]
        jc, mc, sharp = {}, {}, {}
        for L, lk in zip(LEVELS, LEVEL_KEYS):
            qj = _lookup(t, "joint", reg, lk)
            cov = d <= qj
            jc[lk] = float(cov.mean())
            qm = _lookup(t, "marginal", reg, lk)
            mcov = ms <= qm
            mc[lk] = [float(v) for v in mcov.mean(0)]
            ld = logdet + 3.0 * np.log(qj ** 2 / chi[lk])
            sharp[lk] = {"median_logdet": float(np.median(ld)),
                         "median_logvol": float(np.median(math.log(4 * math.pi / 3) + 3 * np.log(qj)
                                                          + 0.5 * logdet)),
                         "median_marginal_halfwidth_km": [float(v) for v in
                                                          np.median(np.sqrt(np.diagonal(S, 0, 1, 2)) * qm, 0)]}
            if lk == sel_lk:
                per_row[name] = {"cov": cov, "ld": ld, "mcov": mcov}
        res[name] = {"joint_coverage": jc, "marginal_coverage": mc, "sharpness": sharp}
        res[name]["joint_coverage_0954_by_regime"] = {
            r: {"n": int((reg == r).sum()), "cov": float(per_row[name]["cov"][reg == r].mean())}
            for r in REGIMES if (reg == r).any()}
        res[name]["by_type_0954"] = {
            ty: {"n": int((typ == ty).sum()), "joint": float(per_row[name]["cov"][typ == ty].mean()),
                 "marginal": [float(v) for v in per_row[name]["mcov"][typ == ty].mean(0)],
                 "median_logdet": float(np.median(per_row[name]["ld"][typ == ty]))}
            for ty in ("PAY", "DEB") if (typ == ty).any()}

    # likelihoods
    e, S = o["y"] - o["mu"], o["Sigma"]
    m2 = pn.mahalanobis(e, S) ** 2
    nll = 0.5 * m2 + 0.5 * np.linalg.slogdet(S)[1] + 1.5 * math.log(2 * math.pi)
    res["nll"] = float(nll.mean())
    res["nll_median"] = float(np.median(nll))
    Su = pn.uncorrected_covariance(o["Sigma"], o["mu"])
    anc = str(SIGMA_ANCHOR_LEVEL)
    qa = _lookup(tables["uncorrected"], "joint", reg, anc)
    Sa = Su * (qa ** 2 / chi[anc])[:, None, None]
    m2a = pn.mahalanobis(o["y"], Sa) ** 2
    res["nll_anchor_uncorrected"] = float(np.mean(0.5 * m2a + 0.5 * np.linalg.slogdet(Sa)[1]
                                                  + 1.5 * math.log(2 * math.pi)))
    # mean correction vs SGP4 (mu = 0)
    y, mu = o["y"], o["mu"]
    res["mean_correction"] = {
        "rmse_sgp4_km": [float(v) for v in np.sqrt(np.mean(y ** 2, 0))],
        "rmse_corrected_km": [float(v) for v in np.sqrt(np.mean((y - mu) ** 2, 0))],
        "medabs_sgp4_km": [float(v) for v in np.median(np.abs(y), 0)],
        "medabs_corrected_km": [float(v) for v in np.median(np.abs(y - mu), 0)],
    }
    # learned correlations
    C = o["C"]
    corr = {"_global": {"RS": float(np.median(C[:, 0, 1])), "RW": float(np.median(C[:, 0, 2])),
                        "SW": float(np.median(C[:, 1, 2]))}}
    for r in REGIMES:
        m = reg == r
        if m.any():
            corr[r] = {"RS": float(np.median(C[m, 0, 1])), "RW": float(np.median(C[m, 0, 2])),
                       "SW": float(np.median(C[m, 1, 2])), "n": int(m.sum())}
    res["correlation_median"] = corr
    res["dT_K"] = {ty: _q(o["dT"][typ == ty]) for ty in ("PAY", "DEB")}
    res["g_free_kmday2"] = {ty: _q(o["g_free"][typ == ty]) for ty in ("PAY", "DEB")}
    # context-size buckets (uncorrected set)
    pr = per_row["uncorrected"]
    res["by_context_bucket"] = {}
    for b in BUCKETS:
        m = bkt == b
        if m.any():
            res["by_context_bucket"][b] = {
                "n": int(m.sum()), "joint_coverage_0954": float(pr["cov"][m].mean()),
                "marginal_coverage_0954": [float(v) for v in pr["mcov"][m].mean(0)],
                "median_logdet_0954": float(np.median(pr["ld"][m])), "nll": float(nll[m].mean())}
    return res


def selection_stats(vm: dict) -> dict:
    u = vm["uncorrected"]
    return {"joint_coverage_0954": u["joint_coverage"][str(SEL_LEVEL)],
            "median_logdet_0954": u["sharpness"][str(SEL_LEVEL)]["median_logdet"],
            "nll": vm["nll"]}


def select(cands: list[dict]) -> tuple[dict, str]:
    """cands: [{"name", "joint_coverage_0954", "median_logdet_0954", "nll"}]."""
    lo, hi = COVERAGE_WINDOW
    elig = [c for c in cands if lo <= c["joint_coverage_0954"] <= hi]
    if not elig:
        best = min(cands, key=lambda c: c["nll"])
        return best, "no candidate inside the coverage window -> lowest val NLL"
    best_ld = min(c["median_logdet_0954"] for c in elig)
    tied = [c for c in elig if c["median_logdet_0954"] - best_ld < TIE_TOL]
    if len(tied) > 1:
        return min(tied, key=lambda c: c["nll"]), "tie on median log det -> lowest val NLL"
    return tied[0], "lowest val median log det among coverage-eligible candidates"


# ----------------------------------------------------------- one run ----
def spec_hash(spec: dict) -> str:
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def run_status(path: Path, spec: dict, force: bool) -> str:
    """'run' (no result / --force), 'skip' (finished with the same spec);
    a finished run with a different spec is an error unless --force."""
    if force or not path.exists():
        return "run"
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "run"
    if not old.get("run", {}).get("complete"):
        return "run"
    if old["run"].get("spec_hash") != spec_hash(spec):
        raise RuntimeError(f"{path.name} was produced by a different spec; pass --force to redo it")
    return "skip"


def run_one(name: str, arm: str, seed: int, hp: dict, ds, masks: dict, scale: np.ndarray,
            device, out_dir: Path, cache: list[DevSnap], force: bool = False,
            extra_meta: dict | None = None) -> dict | None:
    spec = {"name": name, "arm": arm, "seed": seed, "hp": hp, "scale": [float(v) for v in scale],
            "lists": [pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS]}
    out_path = out_dir / f"{name}.json"
    ckpt_path = out_dir / f"{name}.ckpt.pt"
    status = run_status(out_path, spec, force)
    if status == "skip":
        log(f"[{name}] finished already -> skip (use --force to redo)")
        return None
    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = make_config(arm, scale)
    model = pm.PigatModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=hp["plateau_factor"],
                                                       patience=hp["plateau_patience"])
    rng = np.random.default_rng(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    touched = np.zeros(ds.n_rows, bool)
    hist, best, best_state, bad, start_ep, t_prev = [], math.inf, None, 0, 0, 0.0
    if ckpt_path.exists() and not force:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck.get("spec_hash") == spec_hash(spec):
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            hist, best, bad, start_ep = ck["hist"], ck["best"], ck["bad"], ck["epoch"] + 1
            best_state, t_prev = ck["best_state"], ck.get("elapsed", 0.0)
            if "touched" in ck:        # rows touched before the resume (audit F1)
                touched |= np.asarray(ck["touched"], bool)
            else:                      # older checkpoint: assume every cached row was touched
                for c in cache:
                    touched[c.rows] = True
            rng = np.random.default_rng([seed, start_ep])
            gen.manual_seed(seed * 1000 + start_ep)
            log(f"[{name}] resuming from checkpoint after epoch {ck['epoch']}")
    log(f"[{name}] arm {arm} ({ARM_DESC[arm]}) seed {seed} params {model.n_params()} "
        f"hp {json.dumps({k: hp[k] for k in ('lr', 'lam_kep', 'lam_drag', 'huber_delta', 'max_epochs', 'patience')})}"
        f" lambdas {lambdas(arm, hp)}")
    stopped = None
    for ep in range(start_ep, int(hp["max_epochs"])):
        t0 = time.perf_counter()
        tr = train_epoch(model, opt, cache, hp, arm, rng, gen, device, touched, epoch=ep)
        vo = val_objective(model, cache, arm, hp["huber_delta"], touched)
        if not math.isfinite(vo["objective"]):
            raise FloatingPointError(f"[{name}] non-finite val objective at epoch {ep}")
        sched.step(vo["objective"])
        improved = vo["objective"] < best - hp["min_delta"]
        if improved:
            best, bad = vo["objective"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        lr_now = opt.param_groups[0]["lr"]
        hist.append({"epoch": ep, "train": tr, "val": vo, "lr": lr_now, "best": best,
                     "t": time.perf_counter() - t0})
        log(f"[{name}] ep {ep:3d} train nll {tr['nll']:.4f} kep {tr['kep']:.3g} drag {tr['drag']:.3g} "
            f"| val obj {vo['objective']:.4f} nll {vo['nll_plain']:.4f} | lr {lr_now:.2e} "
            f"{'*' if improved else ' '} bad {bad} | {time.perf_counter() - t0:.1f} s")
        torch.save({"spec_hash": spec_hash(spec), "model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "hist": hist, "best": best, "bad": bad, "epoch": ep,
                    "best_state": best_state, "touched": touched.copy(),
                    "elapsed": t_prev + time.perf_counter() - t_start}, ckpt_path)
        if bad >= int(hp["patience"]):
            stopped = ep
            break
    model.load_state_dict(best_state)
    best_epoch = int(min(range(len(hist)), key=lambda i: hist[i]["val"]["objective"]))
    t_train = t_prev + time.perf_counter() - t_start

    # ---- calibrate on cal, evaluate on val (graph and isolated mode) ----
    t1 = time.perf_counter()
    o_cal = forward_split(model, cache, "cal", arm, False, touched)
    o_val = forward_split(model, cache, "val", arm, False, touched)
    o_cal_iso = forward_split(model, cache, "cal", arm, True, touched)
    o_val_iso = forward_split(model, cache, "val", arm, True, touched)
    conf = conformal_tables(o_cal)
    conf_iso = conformal_tables(o_cal_iso)
    vm = split_metrics(o_val, conf)
    vm_iso = split_metrics(o_val_iso, conf_iso)
    vm["physics"] = physics_residuals(model, cache, "val", arm, touched, k_col=int(hp["k_col"]))
    assert_not_test(touched, masks, f"rows touched by run {name}")
    t_eval = time.perf_counter() - t1

    lists = {"node_features": pf.NODE_FEATURES, "edge_features": pf.EDGE_FEATURES,
             "query_physics": pf.QUERY_PHYSICS}
    split_rows = {k: int(masks[k].sum()) for k in ("fit", "val", "cal", "test")}
    v2 = json.loads(V2_PATH.read_text(encoding="utf-8"))
    lk, ld = lambdas(arm, hp)
    extra = {
        "kind": "pigat_conformal", "version": 1,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm": arm, "seed": int(seed), "selected_by": None,
        "levels": LEVELS, "sigma_anchor_level": float(SIGMA_ANCHOR_LEVEL),
        "sigma_floor_km": v2["sigma_floor_km"], "sigma_cap_km": v2["sigma_cap_km"],
        "maneuver_screening": v2["maneuver_screening"],
        "conformal": conf, "conformal_isolated": conf_iso,
        "training": {
            "hyperparameters": hp, "lambdas": {"lam_kep": lk, "lam_drag": ld},
            "conj_edges": ARMS[arm]["conj"],
            "epochs_run": len(hist), "early_stop_epoch": stopped, "best_epoch": best_epoch,
            "best_val_objective": best, "wall_time_train_s": round(t_train, 1),
            "wall_time_eval_s": round(t_eval, 1),
            "dataset": {"rows": split_rows, "objects": {k: int(v) for k, v in masks["n_objects"].items()},
                        "snapshots": len(ds), "maneuver_threshold": float(masks["threshold"])},
            "early_stop_metric": "val mean NLL of the training likelihood (plain or Huber), NLL only",
            "torch_version": torch.__version__,
            "device": (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"),
            "step_definition": f"one snapshot's fit queries or a chunk of <= {hp['chunk']}; "
                               "loss x rows/mean-rows-per-step",
        },
        "validation": {"catalog_graph": vm, "isolated": vm_iso, "selection": selection_stats(vm),
                       "selection_isolated": selection_stats(vm_iso)},
    }
    art = pm.export_artifact_json(model, model.cfg, lists, extra=extra)
    text = json.dumps(art, separators=(",", ":"))
    art = json.loads(text)
    net = pn.PigatNet(art, pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS)
    gold = net.check_golden()
    worst = max(v["max_rel"] for v in gold.values())
    if not worst < 1e-9:
        raise RuntimeError(f"golden parity failed for {name}: {worst:.3e}")
    art["run"] = {"name": name, "spec": spec, "spec_hash": spec_hash(spec), "complete": True,
                  "history": hist, "golden_worst_rel": worst, "meta": extra_meta or {},
                  "wall_time_total_s": round(time.perf_counter() - t_start + t_prev, 1)}
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(art, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out_path)
    try:
        ckpt_path.unlink()
    except OSError:
        pass
    s = selection_stats(vm)
    si = selection_stats(vm_iso)
    log(f"[{name}] done: best ep {best_epoch} of {len(hist)}, train {t_train:.0f} s, eval {t_eval:.0f} s | "
        f"val joint cov@0.954 {s['joint_coverage_0954']:.4f} med logdet {s['median_logdet_0954']:.4f} "
        f"nll {s['nll']:.4f} | isolated cov {si['joint_coverage_0954']:.4f} logdet "
        f"{si['median_logdet_0954']:.4f} | golden {worst:.1e}")
    return art


# ---------------------------------------------------------- stages ------
def load_run(out_dir: Path, name: str) -> dict | None:
    p = out_dir / f"{name}.json"
    if not p.exists():
        return None
    a = json.loads(p.read_text(encoding="utf-8"))
    return a if a.get("run", {}).get("complete") else None


def sweep_name(i: int) -> str:
    return f"sweep_c{i}"


def sweep_hp(i: int) -> dict:
    return {**BASE_HP, **SWEEP_GRID[i], **SWEEP_EPOCHS}


def sweep_winner(out_dir: Path) -> tuple[dict, list[dict], str]:
    rows = []
    for i in range(len(SWEEP_GRID)):
        a = load_run(out_dir, sweep_name(i))
        if a is None:
            raise RuntimeError(f"sweep run {sweep_name(i)} missing; run the sweep stage first")
        s = a["validation"]["selection"]
        rows.append({"name": sweep_name(i), "config": SWEEP_GRID[i], **s,
                     "best_epoch": a["training"]["best_epoch"], "epochs_run": a["training"]["epochs_run"],
                     "wall_time_s": a["run"]["wall_time_total_s"],
                     "val_objective": a["training"]["best_val_objective"],
                     "isolated_joint_coverage_0954": a["validation"]["selection_isolated"]["joint_coverage_0954"],
                     "isolated_median_logdet_0954": a["validation"]["selection_isolated"]["median_logdet_0954"]})
    best, why = select(rows)
    for r in rows:
        r["selected"] = r["name"] == best["name"]
    return best, rows, why


def final_hp(out_dir: Path) -> dict:
    best, _, _ = sweep_winner(out_dir)
    return {**BASE_HP, **best["config"]}


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, list) and d and all(isinstance(x, (int, float)) for x in d):
        for i, v in enumerate(d):
            out[f"{prefix}{'RSW'[i] if len(d) == 3 else i}"] = float(v)
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix[:-1]] = float(d)
    return out


def aggregate(metric_dicts: list[dict]) -> dict:
    flats = [flatten(m) for m in metric_dicts]
    keys = sorted(set().union(*flats)) if flats else []
    agg = {}
    for k in keys:
        vals = [f[k] for f in flats if k in f]
        if len(vals) == len(flats):
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return agg


TABLE_KEYS = (
    ["uncorrected.joint_coverage." + lk for lk in LEVEL_KEYS]
    + [f"uncorrected.marginal_coverage.{lk}.{c}" for lk in LEVEL_KEYS for c in "RSW"]
    + ["uncorrected.sharpness.0.954.median_logdet", "uncorrected.sharpness.0.954.median_logvol"]
    + [f"uncorrected.sharpness.0.954.median_marginal_halfwidth_km.{c}" for c in "RSW"]
    + ["corrected.joint_coverage.0.954", "corrected.sharpness.0.954.median_logdet",
       "nll", "nll_median", "nll_anchor_uncorrected"]
    + [f"mean_correction.rmse_{w}_km.{c}" for w in ("sgp4", "corrected") for c in "RSW"]
    + [f"mean_correction.medabs_{w}_km.{c}" for w in ("sgp4", "corrected") for c in "RSW"]
    + [f"correlation_median._global.{p}" for p in ("RS", "RW", "SW")]
    + [f"correlation_median.{r}.{p}" for r in REGIMES for p in ("RS", "RW", "SW")]
    + [f"dT_K.{t}.p{q}" for t in ("PAY", "DEB") for q in (10, 50, 90)]
    + ["physics.r_kep_abs_median", "physics.r_drag_abs_median"]
    + [f"by_context_bucket.{b}.{m}" for b in BUCKETS
       for m in ("n", "joint_coverage_0954", "median_logdet_0954", "nll")]
)


def stage_select(out_dir: Path, seeds: list[int], write_prod: bool = True) -> dict:
    hp = final_hp(out_dir)
    best_cfg, sweep_rows, sweep_why = sweep_winner(out_dir)
    runs, per_arm = {}, {}
    for arm in ARMS:
        for seed in seeds:
            a = load_run(out_dir, f"{arm}_s{seed}")
            if a is None:
                log(f"[select] {arm}_s{seed} missing")
                continue
            runs[f"{arm}_s{seed}"] = a
            per_arm.setdefault(arm, []).append(a["validation"]["catalog_graph"])
            if arm == "A4":
                per_arm.setdefault("A7", []).append(a["validation"]["isolated"])
    if not any(k.startswith("A4_") for k in runs):
        raise RuntimeError("no finished A4 run to select from")
    cands = []
    for seed in seeds:
        a = runs.get(f"A4_s{seed}")
        if a is not None:
            cands.append({"name": f"A4_s{seed}", "seed": seed, **a["validation"]["selection"]})
    best, why = select(cands)
    for c in cands:
        lo, hi = COVERAGE_WINDOW
        c["eligible"] = lo <= c["joint_coverage_0954"] <= hi
        c["selected"] = c["name"] == best["name"]
    arm_table = {}
    for arm, ms in per_arm.items():
        agg = aggregate(ms)
        arm_table[arm] = {"desc": ARM_DESC[arm], "n_seeds": len(ms),
                          "table": {k: agg[k] for k in TABLE_KEYS if k in agg}}
    run_rows = {}
    for name, a in runs.items():
        t = a["training"]
        run_rows[name] = {"selection": a["validation"]["selection"],
                          "selection_isolated": a["validation"]["selection_isolated"],
                          "best_epoch": t["best_epoch"], "epochs_run": t["epochs_run"],
                          "early_stop_epoch": t["early_stop_epoch"],
                          "wall_time_s": a["run"]["wall_time_total_s"],
                          "golden_worst_rel": a["run"]["golden_worst_rel"]}
    walls = {"sweep_s": round(sum(r["wall_time_s"] for r in sweep_rows), 1),
             "seeds_s": round(sum(r["wall_time_s"] for r in run_rows.values()), 1)}
    summary = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "protocol": "docs/pigat-design.md 6.1 (pre-registered)",
               "final_hp": hp,
               "sweep": {"grid": SWEEP_GRID, "epochs": SWEEP_EPOCHS, "rows": sweep_rows,
                         "winner": best_cfg["name"], "why": sweep_why},
               "selection": {"criterion": SELECTED_BY, "candidates": cands,
                             "selected": best["name"], "why": why},
               "arms": arm_table, "runs": run_rows, "wall_times": walls,
               "note": "validation split only; no test-split number exists in this file"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"[select] sweep winner {best_cfg['name']} {json.dumps(best_cfg['config'])} ({sweep_why})")
    log(f"[select] production = {best['name']} ({why})")
    if write_prod:
        write_production(runs[best["name"]], cands, why)
    return summary


PROD_KEYS = ("kind", "version", "trained_at", "arm", "seed", "selected_by", "levels",
             "sigma_anchor_level", "sigma_floor_km", "sigma_cap_km", "maneuver_screening",
             "conformal", "conformal_isolated", "training", "validation")


def write_production(run_art: dict, cands: list[dict], why: str) -> dict:
    base_keys = ("format", "config", "n_params", "node_features", "edge_features", "query_physics",
                 "weights", "golden")
    art = {k: run_art[k] for k in base_keys}
    for k in PROD_KEYS:
        art[k] = copy.deepcopy(run_art[k])
    art["selected_by"] = SELECTED_BY
    art["validation"] = {"candidates": cands, "why": why,
                         "selected": {"catalog_graph": run_art["validation"]["catalog_graph"],
                                      "isolated": run_art["validation"]["isolated"]},
                         "note": "val split only; test is read once in phase 3"}
    text = json.dumps(art, separators=(",", ":"))
    net = pn.PigatNet(json.loads(text), pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS)
    gold = net.check_golden()
    worst = max(v["max_rel"] for v in gold.values())
    if not worst < 1e-9:
        raise RuntimeError(f"production golden parity failed: {worst:.3e}")
    PROD_PATH.write_text(text + "\n", encoding="utf-8")
    log(f"[select] wrote {PROD_PATH} ({len(text) / 2**20:.2f} MB, golden worst rel {worst:.1e})")
    return art


# ------------------------------------------------------------ main ------
def main(argv=None) -> int:
    global _LOG_PATH
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["sweep", "seeds", "select", "all"])
    ap.add_argument("--arms", default="A2,A3,A4,A5,A6")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--device", default="cuda:0",
                    help="torch device (default GPU 0; no silent CPU fallback)")
    ap.add_argument("--out-dir", default=str(RUN_DIR))
    ap.add_argument("--no-production", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _LOG_PATH = out_dir / "train.log"
    device = resolve_device(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = args.arms.split(",")
    log(f"train_pigat {args.stage}: torch {torch.__version__}, device {device}")

    if args.stage in ("sweep", "seeds", "all"):
        t0 = time.perf_counter()
        ds = gd.load_graph_dataset()
        ra = gd.row_arrays(ds)
        masks = gd.v2_split_masks(ra["norad"], ra["manv"])
        assert int(masks["keep"].sum()) == 60432
        scale = sp.robust_scales(ds, masks["fit"])
        need_conj = args.stage in ("seeds", "all") and "A6" in arms
        test_ids = independent_test_norads(_common.TRAINING_DATA_DIR / "error_dataset.csv",
                                           float(masks["threshold"]))
        if not np.array_equal(np.unique(ra["norad"][masks["test"]]), test_ids):
            raise RuntimeError("split masks disagree with the test objects derived from the CSV")
        cache = build_cache(ds, masks, device, keep_conj=need_conj, test_norads=test_ids)
        log(f"data: {len(ds)} snapshots, rows fit {int(masks['fit'].sum())} val {int(masks['val'].sum())} "
            f"cal {int(masks['cal'].sum())} (test {int(masks['test'].sum())} never loaded); scale R/S/W "
            f"{scale[0]:.4f}/{scale[1]:.4f}/{scale[2]:.4f} km; cache {time.perf_counter() - t0:.1f} s")
        if args.stage in ("sweep", "all"):
            for i in range(len(SWEEP_GRID)):
                run_one(sweep_name(i), "A4", 0, sweep_hp(i), ds, masks, scale, device, out_dir, cache,
                        force=args.force, extra_meta={"sweep_config": SWEEP_GRID[i]})
            best, rows, why = sweep_winner(out_dir)
            log(f"[sweep] winner {best['name']} {json.dumps(best['config'])}: {why}")
        if args.stage in ("seeds", "all"):
            hp = final_hp(out_dir)
            for arm in arms:
                for seed in seeds:
                    run_one(f"{arm}_s{seed}", arm, seed, hp, ds, masks, scale, device, out_dir, cache,
                            force=args.force)
    if args.stage in ("select", "all"):
        stage_select(out_dir, seeds, write_prod=not args.no_production)
    return 0


if __name__ == "__main__":
    sys.exit(main())
