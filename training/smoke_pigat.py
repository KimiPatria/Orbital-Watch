"""End-to-end PI-GAT smoke test on the real graph dataset (no training run).

Why this exists: Track A (features, graph dataset, loader) and Track B (torch
model, physics loss, numpy mirror) were each tested against their own
synthetic inputs. This script is the first place the two meet on *real* data,
so it checks the seams a trainer would otherwise discover one crash at a time:

1. `graph_data.load_graph_dataset` -> tensors -> `PigatModel` with the real
   NODE/EDGE widths; Gaussian NLL + all physics terms with the real
   QUERY_PHYSICS columns looked up by name; backward; one Adam step. Loss,
   every gradient and every updated parameter must be finite.
2. The same step on the worst-case snapshots for a 4 GB card (most edges:
   2026-07-24; most queries: 2026-07-16), plus the conjunction-edge arm, with
   wall time and peak CUDA memory per phase.
3. Export through `pigat_model.export_artifact_json`, a JSON round trip,
   `app.ml.pigat_nn.PigatNet`, golden check, then numpy vs torch on a real
   small snapshot and on the empty-context first day (isolated mode).
4. Numpy forward cost at a full-catalog snapshot (what serving pays per `T`).

The weights after one Adam step are meaningless; only shapes, finiteness,
memory, time and parity are being tested. `mu_scale_km` / `log_sigma_bias` are
set from fit-split robust scales (1.4826 * median |y|) so the cold-start NLL is
in sensible units; the real trainer is free to choose otherwise.

Usage (repo root or training/):
    backend/.venv/Scripts/python.exe training/smoke_pigat.py [--device cpu]
        [--write-artifact PATH] [--skip-numpy-big]
Exit status is non-zero if any check fails. ASCII output only (cp1252 console).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date

import numpy as np

import _common  # noqa: F401  (puts backend/ on sys.path)
import torch

import graph_data as gd
import physics_loss as pl
import pigat_model as pm
from app.ml import pigat_features as pf
from app.ml.pigat_nn import PigatNet

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(f"  [{'ok' if ok else 'FAIL'}] {what}")
    if not ok:
        FAILS.append(what)


def day_str(day: int) -> str:
    return date.fromtimestamp(day * 86400).isoformat()


# -------------------------------------------------------------- data glue --
def snapshot_tensors(snap: gd.Snapshot, device, dtype=torch.float32, conj: bool = False,
                     query_mask: np.ndarray | None = None) -> dict:
    """One snapshot as model inputs. `conj=True` appends the conjunction edges
    to the query edges (the A6 arm; `is_conj` is already set in their features).
    `query_mask` keeps a subset of queries and re-indexes their edges (queries
    feed nothing, so dropping some cannot change the others)."""
    q_ei, q_ea = snap.q_ei, snap.q_ea
    if conj:
        q_ei = np.concatenate([q_ei, snap.q_conj_ei], 1)
        q_ea = np.concatenate([q_ea, snap.q_conj_ea], 0)
    sel = np.arange(snap.n_query) if query_mask is None else np.flatnonzero(query_mask)
    if query_mask is not None:
        remap = np.full(snap.n_query, -1, np.int64)
        remap[sel] = np.arange(len(sel))
        keep_e = remap[q_ei[1]] >= 0
        q_ei = np.stack([q_ei[0, keep_e], remap[q_ei[1, keep_e]]])
        q_ea = q_ea[keep_e]

    def f(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    def i(a):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int64, device=device)

    return {"ctx_x": f(snap.ctx_x), "ctx_ei": i(snap.ctx_ei), "ctx_ea": f(snap.ctx_ea),
            "q_x": f(snap.q_x[sel]), "q_ei": i(q_ei), "q_ea": f(q_ea),
            "q_tau": f(snap.q_tau[sel]), "y": f(snap.q_y[sel]), "phys": f(snap.q_phys[sel]),
            "n_query": len(sel)}


def robust_scales(ds: gd.GraphDataset, fit_rows: np.ndarray) -> np.ndarray:
    y = np.zeros((ds.n_rows, 3))
    for s in ds:
        y[s.q_row] = s.q_y
    return 1.4826 * np.median(np.abs(y[fit_rows]), axis=0)


# -------------------------------------------------------------- one step ---
def sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def mem_mb(device) -> float:
    return torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")


def train_step(model: pm.PigatModel, opt: torch.optim.Optimizer, g: dict, loss_mask: np.ndarray,
               device, *, lam_kep=1.0, lam_drag=1.0, k_col=4, seed=0) -> dict:
    """The recommended trainer step: encode once, NLL at the label ages,
    physics at fresh collocation ages reusing the same h_q, one backward."""
    model.train()
    opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
    t = {}
    sync(device); t0 = time.perf_counter()
    h_q = model.encode(g["ctx_x"], g["ctx_ei"], g["ctx_ea"], g["q_x"], g["q_ei"], g["q_ea"])
    sync(device); t["encode"] = time.perf_counter() - t0; m_enc = mem_mb(device)

    lm = torch.as_tensor(loss_mask, device=device)
    h_l = h_q[lm]
    dist = model.distribution(h_l, g["q_tau"][lm])
    nll = pl.gaussian_nll(g["y"][lm], dist["mu"], dist["chol"]).mean()
    dT, g_free = model.drag_latents(h_l)
    gen = torch.Generator(device=device).manual_seed(seed)
    tau_col = pl.sample_collocation(h_l.shape[0], k_col, device=device, dtype=h_l.dtype,
                                    generator=gen)
    terms = pl.physics_terms(model.head_fn(h_l), tau_col, g["phys"][lm], pf.QUERY_PHYSICS,
                             dT, g_free, lam_kep=lam_kep, lam_drag=lam_drag, use_j2=True)
    loss = nll + terms["total"]
    sync(device); t["heads+physics"] = time.perf_counter() - t0 - t["encode"]
    m_fwd = mem_mb(device)

    loss.backward()
    sync(device); t["backward"] = time.perf_counter() - t0 - t["encode"] - t["heads+physics"]
    m_bwd = mem_mb(device)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    n_with_grad = len(grads)
    g_finite = all(bool(torch.isfinite(gr).all()) for gr in grads)
    g_norm = float(torch.sqrt(sum((gr.double() ** 2).sum() for gr in grads)))
    opt.step()
    sync(device); t["total"] = time.perf_counter() - t0
    p_finite = all(bool(torch.isfinite(p).all()) for p in model.parameters())
    return {"loss": float(loss), "nll": float(nll), "kep": float(terms["kep"]),
            "drag": float(terms["drag"]), "prior": float(terms["prior"]),
            "r_kep_med": float(terms["r_kep_abs_med"]), "r_drag_med": float(terms["r_drag_abs_med"]),
            "g_absmax": float(terms["g"].abs().max()) if terms["g"] is not None else 0.0,
            "grad_norm": g_norm, "grads_finite": g_finite, "params_finite": p_finite,
            "n_with_grad": n_with_grad, "n_params_tensors": len(list(model.parameters())),
            "n_loss": int(lm.sum()), "t": t, "mem_base_mb": base,
            "mem_peak_encode_mb": m_enc, "mem_peak_fwd_mb": m_fwd, "mem_peak_bwd_mb": m_bwd}


def report_step(name: str, r: dict) -> None:
    t = r["t"]
    print(f"  {name}: loss {r['loss']:.4f} (nll {r['nll']:.4f}, kep {r['kep']:.4g}, "
          f"drag {r['drag']:.4g}, prior {r['prior']:.4g}); |grad| {r['grad_norm']:.4g}; "
          f"rows in loss {r['n_loss']}")
    print(f"    medians r_kep {r['r_kep_med']:.4g} r_drag {r['r_drag_med']:.4g}; max|g| "
          f"{r['g_absmax']:.4g} km/day^2")
    print(f"    time s: encode {t['encode']:.3f}, heads+physics {t['heads+physics']:.3f}, "
          f"backward {t['backward']:.3f}, total {t['total']:.3f}")
    print(f"    CUDA MB: resident before {r['mem_base_mb']:.0f}, peak after encode "
          f"{r['mem_peak_encode_mb']:.0f}, after fwd {r['mem_peak_fwd_mb']:.0f}, "
          f"after backward {r['mem_peak_bwd_mb']:.0f}")
    check(math.isfinite(r["loss"]), f"{name}: finite loss")
    check(r["grads_finite"], f"{name}: all gradients finite")
    check(r["params_finite"], f"{name}: parameters finite after the Adam step")


def step_on(model, snap, row_masks, device, name, conj=False, repeats=2, split=None,
            **kw) -> dict:
    """`split=None` encodes every query of the snapshot and puts the `keep`
    rows in the loss (worst-case memory); `split="fit"` encodes only that
    split's queries (what the trainer should do)."""
    sm = gd.snapshot_masks(snap, row_masks)
    qm = None if split is None else sm[split]
    g = snapshot_tensors(snap, device, conj=conj, query_mask=qm)
    loss_mask = sm["keep"] if qm is None else np.ones(g["n_query"], bool)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    r = None
    for i in range(repeats):           # the first call pays CUDA kernel warm-up
        r = train_step(model, opt, g, loss_mask, device, seed=i, **kw)
    report_step(f"{name} [{day_str(snap.day)}: Nc {snap.n_ctx}, Ec {g['ctx_ei'].shape[1]}, "
                f"Nq {g['n_query']}, Eq {g['q_ei'].shape[1]}]", r)
    return r


def subset_invariance(model, snap, row_masks, device) -> float:
    """Queries feed nothing, so encoding only one split's queries must give
    those queries exactly the h_q they get when every query is encoded."""
    model.eval()
    sm = gd.snapshot_masks(snap, row_masks)
    with torch.no_grad():
        g_all = snapshot_tensors(snap, device)
        g_fit = snapshot_tensors(snap, device, query_mask=sm["fit"])
        keys = ("ctx_x", "ctx_ei", "ctx_ea", "q_x", "q_ei", "q_ea")
        h_all = model.encode(*(g_all[k] for k in keys))
        h_fit = model.encode(*(g_fit[k] for k in keys))
    sel = torch.as_tensor(np.flatnonzero(sm["fit"]), device=device)
    return float((h_all[sel] - h_fit).abs().max())


# ------------------------------------------------------------- parity -----
def max_diffs(a: np.ndarray, b: np.ndarray, floor: float = 1e-12) -> tuple[float, float]:
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    return float(d.max(initial=0.0)), float((d / np.maximum(np.abs(b), floor)).max(initial=0.0))


def numpy_inputs(snap: gd.Snapshot) -> dict:
    return {"ctx_x": snap.ctx_x, "ctx_ei": snap.ctx_ei, "ctx_ea": snap.ctx_ea,
            "q_x": snap.q_x, "q_ei": snap.q_ei, "q_ea": snap.q_ea, "q_tau": snap.q_tau}


def parity(net: PigatNet, model: pm.PigatModel, art: dict, snap: gd.Snapshot, label: str) -> dict:
    graph = numpy_inputs(snap)
    t0 = time.perf_counter()
    np_out = net.forward(**graph)
    t_np = time.perf_counter() - t0
    state = {k: np.asarray(v, np.float64) for k, v in art["weights"].items()}
    ref64 = pm.torch_outputs(pm.float64_copy(model, state), graph)
    m32 = model.eval()
    ref32 = pm.torch_outputs(m32, graph)
    rep = {"t_numpy_s": t_np}
    print(f"  {label} [{day_str(snap.day)}: Nc {snap.n_ctx}, Nq {snap.n_query}, "
          f"Eq {snap.q_ei.shape[1]}], numpy forward {t_np:.3f} s")
    for k in ("mu", "Sigma", "chol", "dT"):
        a64, r64 = max_diffs(np_out[k], ref64[k])
        a32, r32 = max_diffs(np_out[k], ref32[k], floor=1e-6)
        rep[k] = {"vs_torch64_rounded": (a64, r64), "vs_torch32_trained": (a32, r32)}
        print(f"    {k:5s} vs torch f64 (rounded weights) max abs {a64:.2e} rel {r64:.2e} | "
              f"vs torch f32 (unrounded) max abs {a32:.2e} rel {r32:.2e} (rel floor 1e-6)")
    check(rep["mu"]["vs_torch64_rounded"][1] < 1e-9 and rep["Sigma"]["vs_torch64_rounded"][1] < 1e-9,
          f"{label}: numpy == torch float64 to < 1e-9 relative (mu, Sigma)")
    check(all(np.isfinite(np_out[k]).all() for k in ("mu", "Sigma", "chol")),
          f"{label}: numpy outputs finite")
    ev = np.linalg.eigvalsh(np_out["Sigma"])
    check(bool((ev > 0).all()), f"{label}: every numpy Sigma positive definite "
          f"(min eigenvalue {ev.min():.3e} km^2)")
    return rep


# ------------------------------------------------------------------ main ---
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda:0",
                    help="default GPU 0; no silent CPU fallback (pass --device cpu explicitly)")
    ap.add_argument("--write-artifact", default=None,
                    help="also write the exported smoke artifact JSON here (never to "
                         "backend/ml_artifacts: these weights are one Adam step from random)")
    ap.add_argument("--skip-numpy-big", action="store_true",
                    help="skip the numpy forward timing on the full-catalog snapshot")
    args = ap.parse_args()
    from train_pigat import resolve_device  # local: train_pigat imports this module
    device = resolve_device(args.device)
    print(f"torch {torch.__version__}, device {device}"
          + (f" ({torch.cuda.get_device_name(0)}, "
             f"{torch.cuda.get_device_properties(0).total_memory / 2**20:.0f} MB)"
             if device.type == "cuda" else ""))

    print("[1] load dataset")
    t0 = time.perf_counter()
    ds = gd.load_graph_dataset()
    print(f"  {len(ds)} snapshots, {ds.n_rows} rows, loaded in {time.perf_counter() - t0:.2f} s")
    ra = gd.row_arrays(ds)
    masks = gd.v2_split_masks(ra["norad"], ra["manv"])
    check(int(masks["keep"].sum()) == 60432, f"keep = {int(masks['keep'].sum())} rows (v2: 60432)")
    check(ds.meta["node_features"] == pf.NODE_FEATURES and ds.meta["edge_features"] == pf.EDGE_FEATURES
          and ds.meta["query_physics"] == pf.QUERY_PHYSICS, "dataset feature lists == pigat_features")
    missing = [n for n in pl.REQUIRED_PHYSICS if n not in pf.QUERY_PHYSICS]
    check(not missing, f"physics_loss.REQUIRED_PHYSICS all in QUERY_PHYSICS (missing {missing})")
    i_shell, i_conj = pf.EDGE_FEATURES.index("is_shell"), pf.EDGE_FEATURES.index("is_conj")
    shell_ok = all((s.q_ea[:, i_shell] == 1).all() and (s.q_ea[:, i_conj] == 0).all()
                   and (s.ctx_ea[:, i_shell] == 1).all() for s in ds)
    conj_ok = all((s.q_conj_ea[:, i_conj] == 1).all() and (s.q_conj_ea[:, i_shell] == 0).all()
                  for s in ds)
    check(shell_ok and conj_ok, "edge flags: shell edges is_shell=1/is_conj=0, conj edges the reverse "
          "(so concatenating them for the conj arm is unambiguous)")

    by_edges = max(ds, key=lambda s: s.ctx_ei.shape[1] + s.q_ei.shape[1])
    by_query = max(ds, key=lambda s: s.n_query)
    nonempty = [s for s in ds if s.n_ctx > 0 and s.n_query >= 30]
    med_ctx = np.median([s.n_ctx for s in nonempty])
    small = min(nonempty, key=lambda s: (abs(s.n_ctx - med_ctx), -s.n_query))
    empty = next(s for s in ds if s.n_ctx == 0)
    print(f"  largest by edges {day_str(by_edges.day)}, by queries {day_str(by_query.day)}, "
          f"small {day_str(small.day)} (Nc {small.n_ctx}, Nq {small.n_query}), "
          f"empty-context {day_str(empty.day)} (Nq {empty.n_query})")

    scale = robust_scales(ds, masks["fit"])
    print(f"  fit-split robust scale (1.4826 median|y|) R/S/W km: "
          f"{scale[0]:.4f} / {scale[1]:.4f} / {scale[2]:.4f}")

    print("[2] model + one training step on real snapshots")
    torch.manual_seed(0)
    cfg = pm.PigatConfig(f_node=len(pf.NODE_FEATURES), f_edge=len(pf.EDGE_FEATURES),
                         mu_scale_km=[float(v) for v in scale],
                         log_sigma_bias=[float(math.log(v)) for v in scale])
    model = pm.PigatModel(cfg).to(device)
    print(f"  params {model.n_params()}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        print(f"  CUDA MB with model resident: {torch.cuda.memory_allocated() / 2**20:.1f}")
    steps = {}
    steps["small"] = step_on(model, small, masks, device, "small")
    steps["empty"] = step_on(model, empty, masks, device, "empty-context")
    steps["big_edges"] = step_on(model, by_edges, masks, device, "largest (edges)")
    if by_query is not by_edges:
        steps["big_queries"] = step_on(model, by_query, masks, device, "largest (queries)")
    steps["big_conj"] = step_on(model, by_edges, masks, device, "largest + conj edges (A6)", conj=True)
    steps["big_fit"] = step_on(model, by_query, masks, device, "largest (queries), fit queries only",
                               split="fit")
    inv = subset_invariance(model, by_query, masks, device)
    check(inv < 1e-5, f"encoding only the fit queries leaves their h_q unchanged "
          f"(max abs diff {inv:.2e}, float32)")

    # Cold-start NLL is dominated by the label tails: how heavy are they, and
    # does the Huber-capped variant the design allows stay well behaved?
    model.eval()
    sm = gd.snapshot_masks(by_query, masks)
    with torch.no_grad():
        g = snapshot_tensors(by_query, device, query_mask=sm["fit"])
        out = model(*(g[k] for k in ("ctx_x", "ctx_ei", "ctx_ea", "q_x", "q_ei", "q_ea", "q_tau")))
        m2 = pl.mahalanobis_sq(g["y"], out["mu"], out["chol"])
        nll = pl.gaussian_nll(g["y"], out["mu"], out["chol"])
        hub = pl.gaussian_nll(g["y"], out["mu"], out["chol"], huber_delta=3.0)
    m = torch.sqrt(m2).cpu().numpy()
    top = np.sort(nll.cpu().numpy())[::-1]
    print(f"  cold-start tails on {day_str(by_query.day)} fit queries: Mahalanobis median "
          f"{np.median(m):.2f}, p99 {np.percentile(m, 99):.1f}, max {m.max():.1f}; "
          f"top 1% of rows carry {top[: max(1, len(top) // 100)].sum() / top.sum():.0%} of the NLL; "
          f"mean NLL {float(nll.mean()):.2f} vs Huber(3) {float(hub.mean()):.2f}")
    check(bool(torch.isfinite(hub).all()) and bool((hub <= nll + 1e-4).all()),
          "Huber-capped NLL finite and <= plain NLL")
    mlp = pm.PigatModel(pm.PigatConfig(**{**cfg.to_dict(), "use_graph": False})).to(device)
    steps["mlp"] = step_on(mlp, by_query, masks, device, "MLP arm (A2), largest (queries)")
    check(steps["small"]["n_with_grad"] == steps["small"]["n_params_tensors"],
          f"small: every parameter tensor received a gradient "
          f"({steps['small']['n_with_grad']}/{steps['small']['n_params_tensors']})")
    print(f"  empty-context: {steps['empty']['n_with_grad']}/{steps['empty']['n_params_tensors']} "
          "parameter tensors have a .grad (edge-path ones are exact zeros there)")
    del mlp
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("[3] export -> JSON -> numpy PigatNet, parity on real snapshots")
    lists = {"node_features": pf.NODE_FEATURES, "edge_features": pf.EDGE_FEATURES,
             "query_physics": pf.QUERY_PHYSICS}
    t0 = time.perf_counter()
    art = pm.export_artifact_json(model, model.cfg, lists,
                                  extra={"notes": "smoke test: one Adam step, not a trained model"})
    text = json.dumps(art, separators=(",", ":"))
    art = json.loads(text)
    print(f"  export + JSON round trip {time.perf_counter() - t0:.2f} s, {len(text) / 2**20:.2f} MB")
    if args.write_artifact:
        with open(args.write_artifact, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"  wrote {args.write_artifact}")
    net = PigatNet(art, pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS)
    gold = net.check_golden()
    worst = max(v["max_rel"] for v in gold.values())
    print("  golden: " + ", ".join(f"{k} {v['max_rel']:.1e}" for k, v in gold.items()))
    check(worst < 1e-9, f"golden vectors match (worst max_rel {worst:.2e})")
    par = {"small": parity(net, model, art, small, "small"),
           "empty": parity(net, model, art, empty, "empty-context (isolated)")}
    if not args.skip_numpy_big:
        par["big"] = parity(net, model, art, by_edges, "largest (edges)")

    print("[summary]")
    print(f"  checks failed: {len(FAILS)}" + ("" if not FAILS else ": " + "; ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
