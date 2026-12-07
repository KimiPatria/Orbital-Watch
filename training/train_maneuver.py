"""Train and evaluate the sequence maneuver detector (protocol: docs/maneuver.md).

    python training/train_maneuver.py cv                      # baselines + every variant, development folds
    python training/train_maneuver.py cv --variant scratch    # baselines + one variant
    python training/train_maneuver.py final                   # train the chosen blend, export the artifact
    python training/train_maneuver.py test                    # score the test satellites, once
    python training/train_maneuver.py shares                  # alarm reliability shown in the app, all 15 satellites
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch import nn

import maneuver_data as M
from _common import ARTIFACT_DIR, TRAINING_DATA_DIR
from _trees import export_trees
from maneuver_model import SeqDetector, burn_loss

from app.ml.anomaly import ManeuverDetector
from app.ml.maneuver_features import N_INPUTS, RESIDUALS, WINDOW, window_inputs
from app.ml.maneuver_seq import ARTIFACT, MAX_STEP_DAYS, REVIEW_STEPS, SequenceDetector, step_windows, tree_rows

RIGHT = {"live": 0, "review": REVIEW_STEPS}      # later steps the detector may see
# How a network starts before it sees the real labels:
#   scratch  nothing
#   masked   fills in hidden steps of unlabelled histories
#   synth    finds simulated burns injected into quiet histories
VARIANTS = ["scratch", "masked", "synth"]
BATCH, SEEDS, NOISE = 128, 3, 0.1
OUT = TRAINING_DATA_DIR / "maneuver_runs"


def split_debris(cat: dict) -> tuple[list, list]:
    """(train on, hold out for the false-alarm check), alternating by NORAD id."""
    ids = sorted(n for n, d in cat.items() if d["type"] in ("DEB", "R/B"))
    return [cat[n] for n in ids[::2]], [cat[n] for n in ids[1::2]]


def quiet_debris(cat: dict) -> list:
    """Debris cannot burn: whole histories of known negatives. Without them the
    detector read uneven drag on small fragments as maneuvers."""
    return [{**d, "group": np.full(len(d["dt"]), -1)} for d in split_debris(cat)[0]]


def background(cat: dict) -> list:
    """Unlabelled histories to train on: everything but the held-out debris."""
    held = {id(d) for d in split_debris(cat)[1]}
    return [d for d in cat.values() if id(d) not in held]


# ------------------------------------------------------------- windows ---
def pad_up(xs, gs=None):
    x = np.zeros((len(xs), WINDOW, N_INPUTS), np.float32)
    g = np.full((len(xs), WINDOW), -2)
    pad = np.ones((len(xs), WINDOW), bool)
    for i, w in enumerate(xs):
        x[i, :len(w)], pad[i, :len(w)] = w, False
        if gs is not None:
            g[i, :len(w)] = gs[i]
    return x, g, pad


def sample_windows(series: list[dict], rng, synth: bool = False):
    """Windows ending at random steps; a quarter are short, like a new object's
    history. With `synth`, most also get one to three simulated burns."""
    xs, gs = [], []
    for d in series:
        n = len(d["dt"])
        group = d.get("group", np.full(n, -1))
        for end in range(n - int(rng.integers(0, 8)), 7, -8):
            size = WINDOW if rng.random() < 0.75 else int(rng.integers(8, WINDOW + 1))
            a = max(0, end - size)
            res, dt, orb, g = d["res"][a:end], d["dt"][a:end], d["orb"][a:end], group[a:end]
            if synth and rng.random() < 0.7:
                res, g = res.copy(), g.copy()
                for _ in range(int(rng.integers(1, 4))):
                    k = int(rng.integers(0, end - a))
                    if np.all(g[max(0, k - 1):k + 3] == -1):
                        M.inject_burn(res, dt, orb, k, rng)
                        g[k:k + 2] = 10000 + k
            xs.append(window_inputs(res, dt, orb))
            gs.append(g)
    return pad_up(xs, gs)


# ------------------------------------------------------------ training ---
def run_epochs(model, series, epochs, lr, rng, dev, mode: str) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    k = 2 * len(RESIDUALS)
    model.train()
    for epoch in range(epochs):
        for grp in opt.param_groups:   # short warm-up, then cosine
            grp["lr"] = lr * min(1.0, (epoch + 1) / 4) * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
        x, g, pad = (torch.as_tensor(v, device=dev) for v in sample_windows(series, rng, mode == "synth"))
        for idx in torch.as_tensor(rng.permutation(len(x)), device=dev).split(BATCH):
            xi, pi = x[idx], pad[idx]
            if mode == "masked":
                hide = (torch.rand(pi.shape, device=dev) < 0.2) & ~pi
                loss = nn.functional.smooth_l1_loss(model.recon(model.encode(xi, pi, hide))[hide], xi[hide][:, :k])
            else:
                xi = torch.cat([xi[..., :k] + NOISE * torch.randn_like(xi[..., :k]), xi[..., k:]], -1)
                loss = burn_loss(model(xi, pi), g[idx], pi)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()


def fit(labelled: list[dict], cat: dict, variant: str, seed: int, dev) -> SeqDetector:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqDetector().to(dev)
    if variant == "scratch":
        run_epochs(model, labelled, 30, 1e-3, rng, dev, "real")
    else:
        run_epochs(model, labelled + background(cat), 80, 2e-3, rng, dev, variant)
        run_epochs(model, labelled, 20, 3e-4, rng, dev, "real")
    return model.eval()


@torch.no_grad()
def score(models: list[SeqDetector], d: dict, right: int, dev) -> np.ndarray:
    """Mean logit of the seeds, per step."""
    xs, at = step_windows(d, right)
    x, _, pad = pad_up(xs)
    x, pad = torch.as_tensor(x, device=dev), torch.as_tensor(pad, device=dev)
    out = torch.stack([torch.cat([m(a, b) for a, b in zip(x.split(2048), pad.split(2048))]) for m in models]).mean(0)
    return out[torch.arange(len(at), device=dev), torch.as_tensor(at, device=dev)].double().cpu().numpy()


# ----------------------------------------------------------- baselines ---
def gbm_table(d: dict, right: int) -> np.ndarray:
    return tree_rows(*step_windows(d, right), right)


def fit_gbm(labelled: list[dict], right: int, cat: dict | None = None) -> list:
    """With `cat`, the synthetic-burn windows are added to the real table."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    x = [gbm_table(d, right)[d["group"] > -2] for d in labelled]
    y = [(d["group"] >= 0)[d["group"] > -2] for d in labelled]
    if cat is not None:
        rng = np.random.default_rng(0)
        for _ in range(5):
            w, g, pad = sample_windows(labelled + background(cat), rng, True)
            n = (~pad).sum(1)
            rows = np.full((len(w), (5 + right) * N_INPUTS), np.nan)
            for i in range(len(w)):
                a = max(0, n[i] - 5 - right)
                rows[i, -(n[i] - a) * N_INPUTS:] = w[i, a:n[i]].ravel()
            lab = g[np.arange(len(w)), n - 1 - right]
            x.append(rows[lab > -2])
            y.append((lab >= 0)[lab > -2])
    x, y = np.concatenate(x), np.concatenate(y)
    return [HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0,
                                           max_features=0.3, random_state=s).fit(x, y) for s in range(SEEDS)]


def score_gbm(models: list, d: dict, right: int) -> np.ndarray:
    x = gbm_table(d, right)
    return np.mean([m.decision_function(x) for m in models], axis=0)


def score_current(d: dict) -> np.ndarray:
    det = ManeuverDetector()
    by = {}
    for a, b in zip(d["tles"], d["tles"][1:]):
        r = det.score_pair(a, b)
        by[b.epoch.timestamp() / 86400.0] = r["score"] if r else np.nan
    return np.array([by[t] for t in d["t1"]])


def score_rule(d: dict, right: int) -> np.ndarray:
    """Largest residual relative to the object's own recent noise."""
    xs, at = step_windows(d, right)
    k = len(RESIDUALS)
    return np.array([np.abs(w[i, k:2 * k]).max() for w, i in zip(xs, at)])


# ------------------------------------------------------------ commands ---
def report(name: str, m: dict) -> dict:
    out = {"ap": M.average_precision(m), **M.operating_point(m, M.best_f1_threshold(m))}
    print(f"  {name:20s} AP {out['ap']:.3f}   best F1: recall {out['recall']:.2f} "
          f"precision {out['precision']:.2f}", flush=True)
    return out


def cv(dev, names: list[str]) -> None:
    """Out-of-fold scores of every detector on the development satellites."""
    data, cat = M.load_benchmark(M.DEV), M.load_catalogue()
    sc = {(n, m): {} for n in ["current", "rule", "gbm", "gbm+synth", *names] for m in RIGHT}
    for fold in M.FOLDS:
        train = [data[s] for s in M.DEV if s not in fold] + quiet_debris(cat)
        nets = {}
        for name in names:
            t = time.time()
            nets[name] = [fit(train, cat, name, seed, dev) for seed in range(SEEDS)]
            print(f"{fold} {name}: {time.time() - t:.0f} s", flush=True)
        for mode, right in RIGHT.items():
            gbm, gbm_syn = fit_gbm(train, right), fit_gbm(train, right, cat)
            for s in fold:
                sc["current", mode][s] = score_current(data[s])
                sc["rule", mode][s] = score_rule(data[s], right)
                sc["gbm", mode][s] = score_gbm(gbm, data[s], right)
                sc["gbm+synth", mode][s] = score_gbm(gbm_syn, data[s], right)
                for name in names:
                    sc[name, mode][s] = score(nets[name], data[s], right, dev)
    res = {}
    for mode in RIGHT:
        print(mode)
        for g in ("gbm", "gbm+synth"):    # both are log-odds, so a plain mean
            if "synth" in names:
                sc[f"blend({g})", mode] = {s: (sc["synth", mode][s] + sc[g, mode][s]) / 2 for s in M.DEV}
        for (name, m), v in sc.items():
            if m == mode:
                res[f"{name}/{mode}"] = report(name, M.match(data, v))
    (OUT / "cv.json").write_text(json.dumps(res, indent=1))
    np.savez(OUT / "cv_scores.npz", **{f"{n}|{m}|{s}": v for (n, m), d in sc.items() for s, v in d.items()})


def final(dev) -> None:
    """Train on every development satellite and export what the app serves."""
    data, cat = M.load_benchmark(M.DEV), M.load_catalogue()
    oof = np.load(OUT / "cv_scores.npz")
    thresholds, shares = {}, {}
    for mode in RIGHT:
        m = M.match(data, {s: (oof[f"gbm|{mode}|{s}"] + oof[f"masked|{mode}|{s}"]) / 2 for s in data})
        thresholds[mode] = M.best_f1_threshold(m)
        on = m["score"] >= thresholds[mode]
        score_on, hit = m["score"][on][::-1], m["hit"][on][::-1]
        shares[mode] = [{"from": 0.0 if i == 0 else float(score_on[g[0]] - thresholds[mode]),
                         "share": round(float(hit[g].mean()), 3), "n": len(g)}
                        for i, g in enumerate(np.array_split(np.arange(on.sum()), 3))]
    train = list(data.values()) + quiet_debris(cat)
    nets = [fit(train, cat, "masked", seed, dev) for seed in range(SEEDS)]
    gbms = {mode: fit_gbm(train, right) for mode, right in RIGHT.items()}
    art = {
        "kind": "maneuver_sequence", "trained_on": M.DEV, "labels": "operator burn logs (arXiv:2212.08662)",
        "inputs": [RESIDUALS, N_INPUTS, WINDOW], "heads": nets[0].cfg["heads"],
        "thresholds": thresholds, "real_share": shares,
        "nets": [{k: [[float(f"{x:.6g}") for x in r] for r in v.tolist()] if v.ndim == 2
                  else [float(f"{x:.6g}") for x in v.tolist()]
                  for k, v in n.state_dict().items() if not k.startswith(("recon", "mask_token"))} for n in nets],
        "trees": {mode: export_trees(g) for mode, g in gbms.items()},
    }
    served = SequenceDetector(json.loads(json.dumps(art)))
    d = data["Sentinel-6A"]
    for mode, right in RIGHT.items():
        net, tree = served.parts(d, mode)
        worst = max(np.abs(net - score(nets, d, right, dev)).max(), np.abs(tree - score_gbm(gbms[mode], d, right)).max())
        print(f"{mode}: served vs trained, worst difference {worst:.1e}; threshold {thresholds[mode]:.2f}; {shares[mode]}")
        if worst > 1e-3:
            raise SystemExit("the numpy detector does not reproduce the trained one")
    (ARTIFACT_DIR / ARTIFACT).write_text(json.dumps(art, separators=(",", ":")), encoding="utf-8")


def test() -> None:
    """Score the held-out satellites once, through the serving code and the
    exported artifact. Per-step scores are kept so questions can be answered later."""
    path = OUT / "test.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the test satellites have been read already")
    data, cat = M.load_benchmark(M.TEST), M.load_catalogue()
    det = SequenceDetector(json.loads((ARTIFACT_DIR / ARTIFACT).read_text(encoding="utf-8")))
    held = split_debris(cat)[1]
    res: dict = {}
    keep: dict = {}
    for mode, right in RIGHT.items():
        parts = {s: det.parts(d, mode) for s, d in data.items()}
        sc = {"blend": {s: (a + b) / 2 for s, (a, b) in parts.items()},
              "transformer": {s: a for s, (a, _) in parts.items()},
              "gradient boosting": {s: b for s, (_, b) in parts.items()},
              "robust z rule": {s: score_rule(d, right) for s, d in data.items()},
              "current": {s: score_current(d) for s, d in data.items()}}
        ms = {n: M.match(data, v) for n, v in sc.items()}
        boot = M.bootstrap_ap(list(ms.values()))
        print(mode)
        for i, (n, m) in enumerate(ms.items()):
            lo, hi = np.percentile(boot[:, i], [2.5, 97.5])
            diff = np.percentile(boot[:, 0] - boot[:, i], [2.5, 97.5])
            res[f"{n}/{mode}"] = {"ap": M.average_precision(m), "ap_ci": [lo, hi], "blend_minus_this_ci": diff.tolist()}
            print(f"  {n:18s} AP {M.average_precision(m):.3f} [{lo:.3f}, {hi:.3f}]  blend minus this [{diff[0]:+.3f}, {diff[1]:+.3f}]")
        ops = {"blend": det.art["thresholds"][mode], "current": ManeuverDetector().threshold}
        for n, thr in ops.items():
            res[f"{n}/{mode}"]["at_live_threshold"] = op = M.operating_point(ms[n], thr)
            print(f"  {n} at its threshold: {op}")
        per = {s: M.operating_point(M.match({s: d}, {s: sc["blend"][s]}), ops["blend"]) for s, d in data.items()}
        res[f"blend/{mode}"]["per_satellite"] = per
        for s, op in per.items():
            print(f"    {s:12s} {op['detected']}/{op['events']} found, {op['false_alarms']} false")
        n_alarm, years = 0, 0.0
        for d in held:
            v = sum(det.parts(d, mode)) / 2
            n_alarm += int((v[M.alarms(d["t1"], v)] >= ops["blend"]).sum())
            years += np.ptp(d["t1"]) / 365.25
        res[f"blend/{mode}"]["held_out_debris"] = {"objects": len(held), "object_years": years, "false_alarms": n_alarm}
        print(f"  debris that cannot burn: {n_alarm} alarms in {years:.1f} object-years ({len(held)} objects)")
        keep.update({f"{n}|{mode}|{s}": v for n, x in sc.items() for s, v in x.items()})
    path.write_text(json.dumps(res, indent=1))
    np.savez_compressed(OUT / "test_scores.npz", **keep)


def shares() -> None:
    """Replace the development-only reliability of each alarm strength with the one
    over all 15 satellites, which the test showed to be lower. Nothing else changes."""
    path = ARTIFACT_DIR / ARTIFACT
    art = json.loads(path.read_text(encoding="utf-8"))
    cv_, te = np.load(OUT / "cv_scores.npz"), np.load(OUT / "test_scores.npz")
    data = {**M.load_benchmark(M.DEV), **M.load_benchmark(M.TEST)}
    for mode, bins in art["real_share"].items():
        sc = {s: te[f"blend|{mode}|{s}"] if s in M.TEST else (cv_[f"gbm|{mode}|{s}"] + cv_[f"masked|{mode}|{s}"]) / 2
              for s in data}
        m = M.match(data, {s: np.where(data[s]["dt"] > MAX_STEP_DAYS, np.nan, v) for s, v in sc.items()})
        margin = m["score"] - art["thresholds"][mode]
        for b, top in zip(bins, [x["from"] for x in bins[1:]] + [np.inf]):
            on = (margin >= b["from"]) & (margin < top)
            b.update(share=round(float(m["hit"][on].mean()), 3), n=int(on.sum()))
        print(mode, bins)
    path.write_text(json.dumps(art, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["cv", "final", "test", "shares"])
    ap.add_argument("--variant", nargs="*", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.command == "cv":
        cv(torch.device(args.device), args.variant)
    elif args.command == "final":
        final(torch.device(args.device))
    elif args.command == "test":
        test()
    else:
        shares()


if __name__ == "__main__":
    main()
