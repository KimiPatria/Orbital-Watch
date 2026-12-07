"""Train and evaluate the risk forecaster (protocol: docs/risk-forecast.md).

    python training/train_risk.py cv        # 5 folds over ESA's training events, every candidate
    python training/train_risk.py final     # train the two choices on all of it; export the portable one
    python training/train_risk.py test      # ESA's official test set, once
    python training/train_risk.py transfer  # this system's own passes; decides whether the app shows it
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import torch
from torch import nn

import risk_data as R
from _common import ARTIFACT_DIR, TRAINING_DATA_DIR
from fetch_cdm_dataset import DEST
from risk_model import MAX_LEN, QUANTILES, RiskNet, pinball

from _trees import export_trees

from app.ml.risk_features import HIGH_RISK, PORTABLE
from app.ml.risk_forecast import ARTIFACT, RiskForecaster

OUT = TRAINING_DATA_DIR / "risk_runs"
SEEDS, FOLDS, BATCH = 3, 5, 256
PRE_EPOCHS, EPOCHS = 12, 30
# high-risk endings are 0.8% of ESA training events, so useful thresholds are small
THRESHOLDS = np.concatenate([np.geomspace(1e-4, 0.02, 30), np.linspace(0.03, 0.98, 39)])


# ---------------------------------------------------------------- data ---
def cached(name: str, build):
    path = DEST / f"cache_{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    obj = build()
    path.write_bytes(pickle.dumps(obj))
    return obj


def esa_train():
    return cached("train", lambda: R.load_esa("train")[0])


def esa_series() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Every ESA training event whole: (portable rows, time to closest approach)."""
    def build():
        ev = R._events(R.ESA_DIR / "train_data.csv")
        return {k: (R.portable_rows(v), np.array([float(c["time_to_tca"]) for c in v]))
                for k, v in ev.items() if len(v) >= 2}
    return cached("series", build)


def folds(samples: list[dict]) -> np.ndarray:
    """Fold of each event, with the high-risk ones spread evenly."""
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(samples)), ~R.high([s["y"] for s in samples])))
    f = np.empty(len(samples), int)
    f[order] = np.arange(len(samples)) % FOLDS
    return f


def batch(rows: list[np.ndarray]):
    """Left-aligned, padded; the newest MAX_LEN warnings of each."""
    rows = [r[-MAX_LEN:] for r in rows]
    x = np.zeros((len(rows), MAX_LEN, rows[0].shape[1]), np.float32)
    pad = np.ones((len(rows), MAX_LEN), bool)
    for i, r in enumerate(rows):
        x[i, :len(r)], pad[i, :len(r)] = r, False
    return x, pad, np.array([min(len(r), MAX_LEN) - 1 for r in rows])


# ------------------------------------------------------------- network ---
def _lr(opt, base, epoch, epochs):
    for g in opt.param_groups:
        g["lr"] = base * min(1.0, (epoch + 1) / 3) * 0.5 * (1 + np.cos(np.pi * epoch / epochs))


def pretrain(model, series: list[np.ndarray], rng, dev) -> None:
    """Predict each next warning's risk and spread from the ones before it."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    k = PORTABLE.index("risk"), PORTABLE.index("risk_spread"), PORTABLE.index("time_to_tca")
    for epoch in range(PRE_EPOCHS):
        _lr(opt, 1e-3, epoch, PRE_EPOCHS)
        for idx in np.array_split(rng.permutation(len(series)), max(1, len(series) // BATCH)):
            s = [series[i][-MAX_LEN - 1:] for i in idx]
            x, pad, _ = batch([r[:-1] for r in s])
            y, ypad, _ = batch([r[1:] for r in s])
            x, pad, y = (torch.as_tensor(v, device=dev) for v in (x, pad, y))
            nxt = torch.stack([y[..., k[2]], x[..., k[2]] - y[..., k[2]]], -1)   # when the next one comes
            pred = model.next(torch.cat([model.encode(x, pad), nxt], -1))
            loss = nn.functional.smooth_l1_loss(pred[~pad], y[..., [k[0], k[1]]][~pad])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def fit_net(train: list[dict], series: list[np.ndarray] | None, seed: int, dev) -> RiskNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = RiskNet(len(PORTABLE)).to(dev)
    if series is not None:
        pretrain(model, series, rng, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if series is None else 3e-4, weight_decay=0.05)
    y = torch.as_tensor(np.array([s["y"] for s in train], np.float32), device=dev)
    for epoch in range(EPOCHS):
        _lr(opt, opt.defaults["lr"], epoch, EPOCHS)
        # half the events cut short, so a short history is not out of distribution
        rows = [s["portable"][: rng.integers(1, len(s["portable"]) + 1)] if rng.random() < 0.5 else s["portable"]
                for s in train]
        x, pad, last = (torch.as_tensor(v, device=dev) for v in batch(rows))
        model.train()
        for idx in torch.as_tensor(rng.permutation(len(train)), device=dev).split(BATCH):
            logit, q = model(x[idx], pad[idx])
            at = torch.arange(len(idx), device=dev), last[idx]
            loss = nn.functional.binary_cross_entropy_with_logits(logit[at], (y[idx] >= HIGH_RISK).float()) \
                + pinball(q[at], y[idx] / 10).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval()


@torch.no_grad()
def predict_net(models: list[RiskNet], samples: list[dict], dev) -> tuple[np.ndarray, np.ndarray]:
    """(P(high), quantiles of the final risk [n,3]) from each event's warnings so far."""
    x, pad, last = (torch.as_tensor(v, device=dev) for v in batch([s["portable"] for s in samples]))
    logit, q = zip(*(m(x, pad) for m in models))
    at = torch.arange(len(samples), device=dev), last
    p = torch.sigmoid(torch.stack(logit).mean(0)[at])
    return p.cpu().numpy(), (torch.stack(q).mean(0)[at] * 10).cpu().numpy()


# ------------------------------------------------------- boosted trees ---
def table(samples: list[dict], kind: str) -> np.ndarray:
    return np.array([s[kind][-1] for s in samples])


def fit_gbm(train: list[dict], kind: str) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    x, y = table(train, kind), np.array([s["y"] for s in train])
    common = {"learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 15, "min_samples_leaf": 20,
              "l2_regularization": 1.0, "early_stopping": False}
    return {"clf": HistGradientBoostingClassifier(**common, random_state=0).fit(x, y >= HIGH_RISK),
            "q": [HistGradientBoostingRegressor(loss="quantile", quantile=t, **common, random_state=0).fit(x, y)
                  for t in QUANTILES]}


def predict_gbm(m: dict, samples: list[dict], kind: str) -> tuple[np.ndarray, np.ndarray]:
    x = table(samples, kind)
    q = np.sort(np.stack([r.predict(x) for r in m["q"]], 1), 1)
    return m["clf"].predict_proba(x)[:, 1], q


# -------------------------------------------------------------- scores ---
def latest_risk(samples: list[dict]) -> np.ndarray:
    return np.array([max(float(s["cdms"][-1]["risk"]), -30.0) for s in samples])


def point(p: np.ndarray, latest: np.ndarray, threshold: float) -> np.ndarray:
    """ESA's metric needs one number. An event is called high-risk when the model
    says so or its latest risk already is, and then given its latest risk (at least
    -6); otherwise just below -6. The model's own median cannot serve: most events
    end at the -30 floor, so the median sits there even for those that end high."""
    called = (p >= threshold) | (latest >= HIGH_RISK)
    return np.where(called, np.maximum(latest, HIGH_RISK), HIGH_RISK - 0.001)


def best_threshold(p, latest, y) -> float:
    return float(min(THRESHOLDS, key=lambda t: R.official_score(point(p, latest, t), y)["L"]))


def average_precision(p, hit) -> float:
    o = np.argsort(-p, kind="stable")
    h = hit[o]
    return float(np.sum(np.cumsum(h) / np.arange(1, len(h) + 1) * h) / max(h.sum(), 1))


def summary(p, q, y, latest, threshold) -> dict:
    hit = R.high(y)
    return {**R.official_score(point(p, latest, threshold), y), "threshold": threshold,
            "ap": average_precision(p, hit), "brier": float(np.mean((p - hit) ** 2)),
            "coverage_10_90": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2])))}


def naive(samples: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The latest risk, as a point and as a ranking."""
    r = np.array([max(float(s["cdms"][-1]["risk"]), -30.0) for s in samples])
    return (r >= HIGH_RISK).astype(float), np.stack([r, r, r], 1)


# ------------------------------------------------------------ commands ---
def cv(dev) -> None:
    train, series = esa_train(), esa_series()
    fold = folds(train)
    y = np.array([s["y"] for s in train])
    oof = {n: (np.zeros(len(train)), np.zeros((len(train), 3)))
           for n in ("gbm-full", "gbm-portable", "net", "net-pretrained")}
    for f in range(FOLDS):
        t0 = time.time()
        tr = [s for s, g in zip(train, fold) if g != f]
        va = np.flatnonzero(fold == f)
        held = {train[i]["id"] for i in va}
        # a held-out event's last 2 days hold its target: pretraining must not read them
        pre = [rows if k not in held else rows[t >= R.LEAD_DAYS] for k, (rows, t) in series.items()]
        pre = [r for r in pre if len(r) >= 2]
        vs = [train[i] for i in va]
        for kind in ("full", "portable"):
            p, q = predict_gbm(fit_gbm(tr, kind), vs, kind)
            oof[f"gbm-{kind}"][0][va], oof[f"gbm-{kind}"][1][va] = p, q
        for name, s in (("net", None), ("net-pretrained", pre)):
            p, q = predict_net([fit_net(tr, s, seed, dev) for seed in range(SEEDS)], vs, dev)
            oof[name][0][va], oof[name][1][va] = p, q
        print(f"fold {f}: {time.time() - t0:.0f} s", flush=True)
    np.savez(OUT / "cv_scores.npz", y=y, fold=fold, **{f"{n}|p": v[0] for n, v in oof.items()},
             **{f"{n}|q": v[1] for n, v in oof.items()})
    rescore()


def rescore(dev=None) -> None:
    """Scores of every candidate from the saved out-of-fold predictions."""
    train = esa_train()
    z = np.load(OUT / "cv_scores.npz")
    y, latest = z["y"], latest_risk(train)
    oof = {n[:-2]: (z[n], z[n[:-2] + "|q"]) for n in z.files if n.endswith("|p") and not n.startswith(("naive", "blend"))}
    oof["naive"] = naive(train)
    for net in ("net", "net-pretrained"):
        oof[f"blend({net})"] = ((oof["gbm-portable"][0] + oof[net][0]) / 2, (oof["gbm-portable"][1] + oof[net][1]) / 2)
    res = {}
    for name, (p, q) in oof.items():
        thr = 2.0 if name == "naive" else best_threshold(p, latest, y)   # naive: latest risk alone
        res[name] = summary(p, q, y, latest, thr)
        r = res[name]
        print(f"  {name:22s} L {r['L']:.3f} (MSE_HR {r['mse_hr']:.3f}, F2 {r['f2']:.3f})  AP {r['ap']:.3f}  "
              f"Brier {r['brier']:.4f}  10-90% covers {r['coverage_10_90']:.2f}", flush=True)
    (OUT / "cv.json").write_text(json.dumps(res, indent=1))


def choices() -> dict:
    """The two choices of the protocol, from the cross-validation record."""
    res = {k: v for k, v in json.loads((OUT / "cv.json").read_text()).items() if k != "naive"}
    portable = {k: v for k, v in res.items() if "full" not in k}
    return {"benchmark": min(res, key=lambda k: res[k]["L"]), "portable": min(portable, key=lambda k: portable[k]["L"])}


def fit_candidate(name: str, train: list[dict], dev) -> dict:
    """{'net': [...], 'gbm': model, 'kind': ...} for one candidate name."""
    out: dict = {"kind": "full" if "full" in name else "portable"}
    if name.startswith("gbm") or name.startswith("blend"):
        out["gbm"] = fit_gbm(train, out["kind"])
    if "net" in name:
        pre = [r for r, _ in esa_series().values()] if "pretrained" in name else None
        out["net"] = [fit_net(train, pre, seed, dev) for seed in range(SEEDS)]
    return out


def predict_candidate(m: dict, samples: list[dict], dev):
    parts = []
    if "gbm" in m:
        parts.append(predict_gbm(m["gbm"], samples, m["kind"]))
    if "net" in m:
        parts.append(predict_net(m["net"], samples, dev))
    return np.mean([p for p, _ in parts], 0), np.mean([q for _, q in parts], 0)


def final(dev) -> None:
    train = esa_train()
    oof = np.load(OUT / "cv_scores.npz")
    chosen = choices()
    print("chosen:", chosen)
    models = {}
    for role, name in chosen.items():
        thr = best_threshold(oof[f"{name}|p"], latest_risk(train), oof["y"])
        models[role] = {"name": name, "threshold": thr, "model": fit_candidate(name, train, dev)}
    (OUT / "final.pkl").write_bytes(pickle.dumps({r: {**m, "model": {k: v for k, v in m["model"].items() if k != "net"},
                                                      "net_state": [n.state_dict() for n in m["model"].get("net", [])]}
                                                  for r, m in models.items()}))
    m = models["portable"]
    art = {"kind": "risk_forecast", "name": m["name"], "inputs": PORTABLE, "threshold": m["threshold"],
           "trained_on": "ESA's 2015-2019 conjunction messages (Kelvins challenge, CC BY 4.0)", "transfer": None}
    if "net" in m["model"]:
        art["heads"] = m["model"]["net"][0].cfg["heads"]
        art["nets"] = [{k: v.cpu().numpy().tolist() for k, v in n.state_dict().items() if not k.startswith("next.")}
                       for n in m["model"]["net"]]
    if "gbm" in m["model"]:
        g = m["model"]["gbm"]
        art["trees"] = {"clf": export_trees([g["clf"]]), "q": [export_trees([r]) for r in g["q"]]}
    served = RiskForecaster(json.loads(json.dumps(art)))
    check = train[:300]
    p, q = predict_candidate(m["model"], check, dev)
    worst = 0.0
    for s, pi, qi in zip(check, p, q):
        parts = served.parts(s["portable"])
        sp, sq = np.mean([a for a, _ in parts]), np.mean([b for _, b in parts], 0)
        worst = max(worst, abs(sp - pi), np.abs(sq - qi).max() / 10)
    print(f"served vs trained, worst difference {worst:.1e}")
    if worst > 1e-3:
        raise SystemExit("the numpy forecaster does not reproduce the trained one")
    (OUT / ARTIFACT).write_text(json.dumps(art, separators=(",", ":")), encoding="utf-8")


def _load_final(dev) -> dict:
    saved = pickle.loads((OUT / "final.pkl").read_bytes())
    for m in saved.values():
        if m["net_state"]:
            nets = []
            for st in m["net_state"]:
                n = RiskNet(len(PORTABLE)).to(dev)
                n.load_state_dict(st)
                nets.append(n.eval())
            m["model"]["net"] = nets
    return saved


def test(dev) -> None:
    """ESA's official test set, once, for both choices and the naive baseline."""
    path = OUT / "test.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the test set has been read already")
    samples = cached("test", lambda: R.load_esa("test")[0])
    y = np.array([s["y"] for s in samples])
    res, keep = {}, {"y": y}
    latest = latest_risk(samples)
    runs = {"naive": (naive(samples), 2.0)}
    for role, m in _load_final(dev).items():
        runs[f"{role}: {m['name']}"] = (predict_candidate(m["model"], samples, dev), m["threshold"])
    for name, ((p, q), thr) in runs.items():
        res[name] = summary(p, q, y, latest, thr)
        keep[f"{name}|p"], keep[f"{name}|q"] = p, q
        r = res[name]
        print(f"  {name:32s} L {r['L']:.3f} (MSE_HR {r['mse_hr']:.3f}, F2 {r['f2']:.3f})  AP {r['ap']:.3f}  "
              f"Brier {r['brier']:.4f}  10-90% covers {r['coverage_10_90']:.2f}")
    path.write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "test_scores.npz", **keep)


def transfer(dev) -> None:
    """The exported forecaster on this system's own passes, against their latest risk."""
    samples = R.load_ocw()
    hit = R.high([s["y"] for s in samples])
    served = RiskForecaster(json.loads((OUT / ARTIFACT).read_text(encoding="utf-8")))
    p = np.array([np.mean([a for a, _ in served.parts(s["portable"])]) for s in samples])
    latest = np.array([float(s["cdms"][-1]["risk"]) for s in samples])
    pairs = np.array([s["pair"] for s in samples])
    names = np.unique(pairs)
    rng = np.random.default_rng(0)
    diff = []
    for _ in range(2000):
        pick = rng.choice(names, len(names))
        idx = np.concatenate([np.flatnonzero(pairs == n) for n in pick])
        if hit[idx].any():
            diff.append(average_precision(p[idx], hit[idx]) - average_precision(latest[idx], hit[idx]))
    lo, hi = np.percentile(diff, [2.5, 97.5])
    ap_m, ap_l = average_precision(p, hit), average_precision(latest, hit)
    ok = bool(ap_m >= ap_l)
    note = (f"On {len(samples)} of this system's own passes ({hit.sum()} ending at 1e-6 or above), it ranked them "
            f"{'at least as well as' if ok else 'worse than'} their latest Pc does "
            f"(average precision {ap_m:.2f} against {ap_l:.2f}; difference 95% interval {lo:+.2f} to {hi:+.2f}).")
    print(note)
    res = {"events": len(samples), "high": int(hit.sum()), "pairs": len(names), "ap_model": ap_m, "ap_latest": ap_l,
           "ap_diff_ci": [lo, hi], "better_than_latest": ok, "note": note,
           "brier_model": float(np.mean((p - hit) ** 2))}
    (OUT / "transfer.json").write_text(json.dumps(res, indent=1))
    art = json.loads((OUT / ARTIFACT).read_text(encoding="utf-8"))
    art["transfer"] = {"better_than_latest": ok, "note": note}
    (OUT / ARTIFACT).write_text(json.dumps(art, separators=(",", ":")), encoding="utf-8")
    # the app serves it only if it passed (docs/risk-forecast.md)
    if ok:
        (ARTIFACT_DIR / ARTIFACT).write_text(json.dumps(art, separators=(",", ":")), encoding="utf-8")
    else:
        (ARTIFACT_DIR / ARTIFACT).unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["cv", "rescore", "final", "test", "transfer"])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    dev = torch.device(args.device)
    {"cv": cv, "rescore": rescore, "final": final, "test": test, "transfer": transfer}[args.command](dev)


if __name__ == "__main__":
    main()
