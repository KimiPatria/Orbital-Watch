"""Learned density correction (protocol: docs/density.md).

    python training/train_density.py val  [--device cuda]   # fit, choose on 2023, calibrate
    python training/train_density.py test                   # the 2024+ test, read once
    python training/train_density.py export                 # artifact, if the test said so

Records: data/training/density_runs/{val,test}.json; fitted models in models.pkl
(gitignored).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn

import density_data as D
from app.ml.density_features import FEATURES

RUNS = D.RUNS
AP_BINS = [0.0, 15.0, 30.0, 50.0, float("inf")]     # quiet, unsettled, active, storm
Z68 = 0.683


def rms(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")


def summary(y, pred, d, m) -> dict:
    e = y[m] - pred
    out = {"n": int(m.sum()), "rms": rms(e), "bias": float(np.mean(e)), "mae": float(np.mean(np.abs(e))),
           "by_sat": {s: rms(e[d["sat"][m] == s]) for s in ("A", "B", "C")},
           "storm": rms(e[d["ap"][m] >= D.STORM_AP]), "n_storm": int((d["ap"][m] >= D.STORM_AP).sum())}
    return out


class MLP(nn.Module):
    def __init__(self, n_in: int, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(width, width), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_mlp(Xtr, ytr, Xva, yva, mu, sd, seed: int, device: str) -> tuple[dict, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = MLP(Xtr.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=device)
    yt = torch.tensor(ytr, dtype=torch.float32, device=device)
    xv = torch.tensor((Xva - mu) / sd, dtype=torch.float32, device=device)
    best, best_state, bad = float("inf"), None, 0
    for epoch in range(80):
        net.train()
        perm = torch.randperm(len(xt), device=device)
        for i in range(0, len(xt), 1024):
            b = perm[i:i + 1024]
            loss = torch.mean((net(xt[b]) - yt[b]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            r = rms(yva - net(xv).cpu().numpy())
        if r < best - 1e-5:
            best, bad = r, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    return best_state, best


def mlp_predict(states: list[dict], X, mu, sd) -> np.ndarray:
    net = MLP(X.shape[1])
    x = torch.tensor((X - mu) / sd, dtype=torch.float32)
    preds = []
    for s in states:
        net.load_state_dict(s)
        net.eval()
        with torch.no_grad():
            preds.append(net(x).numpy())
    return np.mean(preds, axis=0)


def band(resid: np.ndarray, ap: np.ndarray) -> list[dict]:
    """Per Ap bin: the central 68.3% interval of the residuals (log space)."""
    out = []
    for lo, hi in zip(AP_BINS[:-1], AP_BINS[1:]):
        r = resid[(ap >= lo) & (ap < hi)]
        q = np.quantile(r, [(1 - Z68) / 2, (1 + Z68) / 2]) if len(r) >= 50 else [np.nan, np.nan]
        out.append({"ap_lo": lo, "ap_hi": hi, "n": int(len(r)), "q_lo": float(q[0]), "q_hi": float(q[1]),
                    "half_width": float((q[1] - q[0]) / 2)})
    return out


def in_band(resid, ap, bands) -> np.ndarray:
    ok = np.zeros(len(resid), bool)
    for b in bands:
        m = (ap >= b["ap_lo"]) & (ap < b["ap_hi"])
        ok[m] = (resid[m] >= b["q_lo"]) & (resid[m] <= b["q_hi"])
    return ok


def predict_all(models: dict, X) -> dict[str, np.ndarray]:
    return {"B0": np.zeros(len(X)), "B1": np.full(len(X), models["B1"]),
            "B2": models["B2"].predict((X - models["mu"]) / models["sd"]),
            "GBM": models["GBM"].predict(X),
            "MLP": mlp_predict(models["MLP"], X, models["mu"], models["sd"])}


def cmd_val(device: str) -> None:
    d = D.load()
    s = D.split(d)
    X, y = d["X"], d["y"]
    Xtr, ytr, Xva, yva = X[s["train"]], y[s["train"]], X[s["val"]], y[s["val"]]
    print(f"rows: train {len(ytr)}, val {len(yva)}, test {int(s['test'].sum())} (held out); "
          f"dropped for missing space weather {int(d['dropped'])}", flush=True)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    models = {"mu": mu, "sd": sd, "B1": float(ytr.mean())}

    best = None
    for a in (0.1, 1.0, 10.0, 100.0, 1000.0):
        r = Ridge(alpha=a).fit((Xtr - mu) / sd, ytr)
        v = rms(yva - r.predict((Xva - mu) / sd))
        if best is None or v < best[0]:
            best = (v, a, r)
    models["B2"], ridge_alpha = best[2], best[1]

    t0, grid = time.time(), []
    for leaves in (15, 31, 63):
        for msl in (100, 500):
            g = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=1500, max_leaf_nodes=leaves,
                                              min_samples_leaf=msl, l2_regularization=1.0,
                                              early_stopping=False, random_state=0).fit(Xtr, ytr)
            curve = [rms(yva - p) for p in g.staged_predict(Xva)]
            it = int(np.argmin(curve)) + 1
            grid.append({"leaves": leaves, "min_samples_leaf": msl, "iters": it, "val_rms": curve[it - 1]})
            print(f"  GBM leaves {leaves} msl {msl}: best iter {it}, val rms {curve[it - 1]:.4f}", flush=True)
    g_best = min(grid, key=lambda r: r["val_rms"])
    models["GBM"] = HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=g_best["iters"], max_leaf_nodes=g_best["leaves"],
        min_samples_leaf=g_best["min_samples_leaf"], l2_regularization=1.0, early_stopping=False,
        random_state=0).fit(Xtr, ytr)
    print(f"GBM grid {time.time() - t0:.0f} s", flush=True)

    states, mlp_runs = [], []
    for seed in (0, 1, 2):
        st, v = fit_mlp(Xtr, ytr, Xva, yva, mu, sd, seed, device)
        states.append(st)
        mlp_runs.append(v)
        print(f"  MLP seed {seed}: val rms {v:.4f}", flush=True)
    models["MLP"] = states

    preds = predict_all(models, Xva)
    res = {k: summary(y, p, d, s["val"]) for k, p in preds.items()}
    chosen = "GBM" if res["GBM"]["rms"] <= res["MLP"]["rms"] else "MLP"
    bands = {k: band(yva - preds[k], d["ap"][s["val"]]) for k in ("B0", "B1", chosen)}
    rec = {"rows": {k: int(v.sum()) for k, v in s.items()}, "features": FEATURES,
           "ridge_alpha": ridge_alpha, "gbm_grid": grid, "gbm_chosen": g_best, "mlp_seed_val_rms": mlp_runs,
           "val": res, "chosen": chosen, "bands": bands,
           "train_alt_km": [float(Xtr[:, 1].min()), float(Xtr[:, 1].max())]}
    (RUNS / "val.json").write_text(json.dumps(rec, indent=1))
    with (RUNS / "models.pkl").open("wb") as fh:
        pickle.dump(models, fh)
    for k, r in res.items():
        print(f"{k:4s} val rms {r['rms']:.4f}  bias {r['bias']:+.4f}  storm rms {r['storm']:.4f} (n {r['n_storm']})"
              f"  by sat {', '.join(f'{a} {v:.3f}' for a, v in r['by_sat'].items())}")
    print(f"chosen: {chosen}")


def block_bootstrap(days: np.ndarray, se: dict[str, np.ndarray], reps: int = 2000, block: int = 27,
                    seed: int = 0) -> dict[str, np.ndarray]:
    """RMS per model over moving blocks of days (all satellites of a day together)."""
    u, inv = np.unique(days, return_inverse=True)
    n_days = len(u)
    per_day = {k: np.bincount(inv, weights=v, minlength=n_days) for k, v in se.items()}
    cnt = np.bincount(inv, minlength=n_days).astype(float)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    out = {k: np.empty(reps) for k in se}
    for i in range(reps):
        starts = rng.integers(0, n_days - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()
        c = cnt[idx].sum()
        for k in se:
            out[k][i] = np.sqrt(per_day[k][idx].sum() / c)
    return out


def cmd_test() -> None:
    rec = json.loads((RUNS / "val.json").read_text())
    if (RUNS / "test.json").exists():
        raise SystemExit("test.json exists: the test set has been read. Delete it only to re-run the same, unchanged models.")
    with (RUNS / "models.pkl").open("rb") as fh:
        models = pickle.load(fh)
    d = D.load()
    s = D.split(d)
    m = s["test"]
    X, y = d["X"][m], d["y"][m]
    preds = predict_all(models, X)
    res = {k: summary(d["y"], p, d, m) for k, p in preds.items()}
    chosen = rec["chosen"]
    se = {k: (y - p) ** 2 for k, p in preds.items()}
    boot = block_bootstrap(d["day"][m], se)

    def ci(a):
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    diffs = {f"{chosen}-B1": boot[chosen] - boot["B1"], "B1-B0": boot["B1"] - boot["B0"],
             f"{chosen}-B0": boot[chosen] - boot["B0"], f"{chosen}-B2": boot[chosen] - boot["B2"]}
    diff_rec = {k: {"point": float(res[k.split('-')[0]]["rms"] - res[k.split('-')[1]]["rms"]), "ci95": ci(v)}
                for k, v in diffs.items()}
    ap = d["ap"][m]
    coverage = {}
    for k, bands in rec["bands"].items():
        ok = in_band(y - preds[k], ap, bands)
        coverage[k] = {"all": float(ok.mean()),
                       "by_ap": [float(ok[(ap >= b["ap_lo"]) & (ap < b["ap_hi"])].mean())
                                 if ((ap >= b["ap_lo"]) & (ap < b["ap_hi"])).any() else None for b in bands]}
    learned_wins = diff_rec[f"{chosen}-B1"]["ci95"][1] < 0
    recal_wins = diff_rec["B1-B0"]["ci95"][1] < 0
    decision = chosen if learned_wins else ("B1" if recal_wins else "none")
    out = {"test": res, "rms_ci95": {k: ci(v) for k, v in boot.items()}, "differences": diff_rec,
           "coverage_68": coverage, "chosen_on_val": chosen, "decision": decision,
           "days": int(len(np.unique(d["day"][m]))),
           "period": [int(d["day"][m].min()), int(d["day"][m].max())]}
    (RUNS / "test.json").write_text(json.dumps(out, indent=1))
    for k, r in res.items():
        print(f"{k:4s} test rms {r['rms']:.4f} {ci(boot[k])}  bias {r['bias']:+.4f}  storm {r['storm']:.4f}"
              f"  by sat {', '.join(f'{a} {v:.3f}' for a, v in r['by_sat'].items())}")
    for k, v in diff_rec.items():
        print(f"  {k}: {v['point']:+.4f}  CI {v['ci95'][0]:+.4f} to {v['ci95'][1]:+.4f}")
    print(f"  68.3% band coverage on test: {json.dumps(coverage)}")
    print(f"decision: {decision}")


def cmd_export() -> None:
    """Write backend/ml_artifacts/density_model.json and check numpy against torch."""
    from _common import ARTIFACT_DIR
    from app.ml.density_model import ARTIFACT, DensityModel
    rec = json.loads((RUNS / "val.json").read_text())
    test = json.loads((RUNS / "test.json").read_text())
    if test["decision"] != "MLP":
        raise SystemExit(f"the test decided {test['decision']!r}; this export writes the network only")
    with (RUNS / "models.pkl").open("rb") as fh:
        models = pickle.load(fh)

    def layers(state):
        lin = [k[:-len(".weight")] for k in state if k.endswith(".weight")]
        return [{"w": state[k + ".weight"].numpy().tolist(), "b": state[k + ".bias"].numpy().tolist()} for k in lin]

    def bands(bs):
        return [{**b, "ap_hi": None if b["ap_hi"] == float("inf") else b["ap_hi"]} for b in bs]
    art = {
        "kind": "density_correction", "version": 1, "features": FEATURES,
        "target": "ln(rho_true / atmosphere.density_kg_m3(alt, f107, f107_c81, ap))",
        "mu": models["mu"].tolist(), "sd": models["sd"].tolist(),
        "nets": [layers(s_) for s_ in models["MLP"]],
        "alt_km": rec["train_alt_km"],
        "bands": {"learned": bands(rec["bands"]["MLP"]), "app": bands(rec["bands"]["B0"])},
        "provenance": {
            "data": "ESA Swarm A/B/C DNSxPOD_2 (TU Delft), orbit means; CelesTrak SW-All space weather",
            "train": "2014-01-01..2022-12-31", "validation": "2023", "test": "2024-01-01 onward, read once",
            "test_rms_log": {k: test["test"][k]["rms"] for k in ("B0", "B1", "MLP")},
            "test_rms_ci95": {k: test["rms_ci95"][k] for k in ("B0", "B1", "MLP")},
            "test_coverage_68": test["coverage_68"]["MLP"]["all"],
            "protocol": "docs/density.md",
        },
    }
    m = DensityModel(json.loads(json.dumps(art)))
    d = D.load()
    X = d["X"][D.split(d)["test"]][:5000]
    gap = float(np.max(np.abs(m.predict(X) - mlp_predict(models["MLP"], X, models["mu"], models["sd"]))))
    if gap > 1e-4:
        raise SystemExit(f"numpy and torch disagree by {gap:.2e}")
    path = ARTIFACT_DIR / ARTIFACT
    path.write_text(json.dumps(art))
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB); numpy vs torch max gap {gap:.1e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["val", "test", "export"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"val": lambda: cmd_val(a.device), "test": cmd_test, "export": cmd_export}[a.cmd]()


if __name__ == "__main__":
    main()
