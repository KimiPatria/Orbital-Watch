"""train_pigat: conformal-table schema (design 5.1), the test-split guard,
resumability, and one tiny end-to-end run on CPU over a synthetic dataset."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import graph_data as gd
import train_pigat as tp
from app.ml import pigat_features as pf
from app.ml import pigat_nn as pn

LEVEL_KEYS = ["0.5", "0.683", "0.954", "0.997"]


def _outputs(n=900, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 3, 3)) * 0.3
    sigma = a @ np.swapaxes(a, 1, 2) + np.eye(3)
    mu = rng.normal(size=(n, 3)) * 0.2
    y = mu + np.einsum("nij,nj->ni", np.linalg.cholesky(sigma), rng.normal(size=(n, 3)))
    reg = np.array(["leo_low"] * (n - 400) + ["leo_mid"] * 360 + ["geo"] * 40, dtype=object)
    c = np.eye(3)[None].repeat(n, 0)
    return {"mu": mu, "Sigma": sigma, "y": y, "regime": reg, "C": c,
            "type": np.array(["PAY", "DEB"] * (n // 2), dtype=object),
            "bucket": np.array(["lt1k"] * n, dtype=object),
            "dT": rng.normal(size=n), "g_free": rng.normal(size=n) * 1e-3}


def test_conformal_tables_match_schema():
    o = _outputs()
    t = tp.conformal_tables(o)
    assert set(t) == {"uncorrected", "corrected"}
    regs = pf.REGIME_NAMES + ["_global"]
    for name in t:
        blk = t[name]
        assert set(blk) == {"joint", "marginal", "n", "fallbacks"}
        assert set(blk["joint"]) == set(regs) and set(blk["marginal"]) == set(regs)
        for r in regs:
            assert list(blk["joint"][r]) == LEVEL_KEYS
            assert all(isinstance(v, float) for v in blk["joint"][r].values())
            assert all(len(v) == 3 for v in blk["marginal"][r].values())
            qs = [blk["joint"][r][k] for k in LEVEL_KEYS]
            assert qs == sorted(qs)                       # monotone in level
        assert blk["n"]["_global"] == 900 and blk["n"]["leo_mid"] == 360
        # geo (40 < 50) falls back at every level, leo_mid (360 >= 333) at none,
        # and an absent regime falls back with the _global value
        assert "geo" in blk["fallbacks"] and "meo" in blk["fallbacks"]
        assert "leo_mid" not in blk["fallbacks"]
        assert blk["joint"]["geo"] == blk["joint"]["_global"]
    # the uncorrected set scores e = y under Sigma + mu mu^T
    d = pn.mahalanobis(o["y"], pn.uncorrected_covariance(o["Sigma"], o["mu"]))
    assert t["uncorrected"]["joint"]["_global"]["0.954"] == pytest.approx(
        pn.conformal_quantile(d, 0.954))
    # json-serialisable with string level keys
    json.dumps(t)


def test_split_metrics_coverage_on_own_calibration():
    o = _outputs(n=2000, seed=1)
    o["regime"] = np.array(["leo_low"] * 2000, dtype=object)
    t = tp.conformal_tables(o)
    m = tp.split_metrics(o, t)
    for lk in LEVEL_KEYS:     # in-sample: the conformal rule is conservative by construction
        assert m["uncorrected"]["joint_coverage"][lk] >= float(lk) - 1e-9
    assert set(m["by_context_bucket"]) == {"lt1k"}


def test_test_split_guard():
    with pytest.raises(RuntimeError):
        tp.guard_split("test")
    with pytest.raises(ValueError):
        tp.guard_split("train")
    assert tp.guard_split("cal") == "cal"
    masks = {"test": np.array([False, True, False])}
    tp.assert_not_test(np.array([True, False, True]), masks)
    with pytest.raises(RuntimeError):
        tp.assert_not_test(np.array([False, True, False]), masks)


def test_selection_rule():
    c = [{"name": "a", "joint_coverage_0954": 0.90, "median_logdet_0954": 1.0, "nll": 5.0},
         {"name": "b", "joint_coverage_0954": 0.95, "median_logdet_0954": 3.0, "nll": 9.0},
         {"name": "c", "joint_coverage_0954": 0.96, "median_logdet_0954": 2.0, "nll": 8.0}]
    assert tp.select(c)[0]["name"] == "c"            # a is outside the window
    c[1]["median_logdet_0954"] = 2.0 + 1e-9          # tie -> lower NLL
    assert tp.select(c)[0]["name"] == "c"
    c[2]["nll"] = 10.0
    assert tp.select(c)[0]["name"] == "b"
    out = [{**x, "joint_coverage_0954": 0.5} for x in c]
    assert tp.select(out)[0]["name"] == "a"          # none eligible -> lowest NLL


def test_run_status_resumability(tmp_path):
    spec = {"name": "x", "hp": {"lr": 1e-3}}
    p = tmp_path / "x.json"
    assert tp.run_status(p, spec, force=False) == "run"
    p.write_text(json.dumps({"run": {"complete": False}}))
    assert tp.run_status(p, spec, force=False) == "run"           # unfinished -> redo
    p.write_text(json.dumps({"run": {"complete": True, "spec_hash": tp.spec_hash(spec)}}))
    assert tp.run_status(p, spec, force=False) == "skip"
    assert tp.run_status(p, spec, force=True) == "run"
    with pytest.raises(RuntimeError):
        tp.run_status(p, {"name": "x", "hp": {"lr": 2e-3}}, force=False)


# ------------------------------------------------------ tiny end to end --
def _synthetic(n_snap=3, nq=420, nc=30, seed=0):
    rng = np.random.default_rng(seed)
    F, E = len(pf.NODE_FEATURES), len(pf.EDGE_FEATURES)
    phys_row = {"n_rad_day": 15.5 * 2 * np.pi, "sma_km": 6778.0, "inc_rad": 0.9, "ecc": 1e-3,
                "h_mean_km": 400.0, "a_drag_kmday2": 1e-3, "drag_valid": 1.0, "T_now_K": 1000.0,
                "T_fit_K": 990.0, "regime": 0.0}
    ds = gd.GraphDataset()
    row = 0
    i_shell = pf.EDGE_FEATURES.index("is_shell")
    for s in range(n_snap):
        src = rng.integers(0, nc, 4 * nc)
        dst = np.repeat(np.arange(nc), 4)
        ctx_ea = rng.normal(size=(4 * nc, E)).astype(np.float32)
        ctx_ea[:, i_shell] = 1
        q_src = rng.integers(0, nc, 3 * nq)
        q_dst = np.repeat(np.arange(nq), 3)
        q_ea = rng.normal(size=(3 * nq, E)).astype(np.float32)
        q_ea[:, i_shell] = 1
        tau = rng.uniform(0.1, 10, nq)
        y = rng.normal(size=(nq, 3)) * np.array([0.3, 5.0, 0.3]) * np.sqrt(tau)[:, None]
        phys = np.tile([phys_row[k] for k in pf.QUERY_PHYSICS], (nq, 1)).astype(np.float32)
        reg = np.array(["leo_low"] * (nq - 20) + ["leo_mid"] * 20)
        ds.append(gd.Snapshot(
            day=20000 + s, ctx_x=rng.normal(size=(nc, F)).astype(np.float32),
            ctx_ei=np.stack([src, dst]).astype(np.int64), ctx_ea=ctx_ea,
            ctx_norad=np.arange(nc), ctx_epoch=np.full(nc, 19999.5 + s),
            q_x=rng.normal(size=(nq, F)).astype(np.float32),
            q_ei=np.stack([q_src, q_dst]).astype(np.int64), q_ea=q_ea,
            q_conj_ei=np.zeros((2, 0), np.int64), q_conj_ea=np.zeros((0, E), np.float32),
            q_tau=tau.astype(np.float32), q_y=y.astype(np.float32), q_phys=phys,
            q_row=np.arange(row, row + nq), q_norad=np.arange(row, row + nq),
            q_type=np.array(["PAY", "DEB"] * (nq // 2)), q_regime=reg,
            q_manv=np.zeros(nq), q_epoch_old=np.full(nq, 20000.0 + s),
            q_epoch_ref=np.full(nq, 20001.0 + s), q_old_index=np.zeros(nq, np.int64)))
        row += nq
    ds.meta, ds.n_rows = {}, row
    split = rng.choice(4, row, p=[0.3, 0.15, 0.45, 0.10])
    masks = {k: split == i for i, k in enumerate(("fit", "val", "cal", "test"))}
    masks.update(keep=np.ones(row, bool), threshold=21.886,
                 n_objects={"all": row, "fit": int(masks["fit"].sum()), "val": int(masks["val"].sum()),
                            "cal": int(masks["cal"].sum()), "test": int(masks["test"].sum())})
    return ds, masks


def test_tiny_run_end_to_end(tmp_path):
    ds, masks = _synthetic()
    dev = torch.device("cpu")
    cache = tp.build_cache(ds, masks, dev, keep_conj=False)
    # the device cache holds no test row at all
    cached = np.concatenate([c.rows for c in cache])
    assert not masks["test"][cached].any()
    assert len(cached) == int((masks["fit"] | masks["val"] | masks["cal"]).sum())
    hp = {**tp.BASE_HP, "max_epochs": 1, "chunk": 200}
    scale = np.array([0.3, 5.0, 0.3])
    art = tp.run_one("A4_s0", "A4", 0, hp, ds, masks, scale, dev, tmp_path, cache)
    assert art is not None and (tmp_path / "A4_s0.json").exists()
    assert not (tmp_path / "A4_s0.ckpt.pt").exists()
    for k in tp.PROD_KEYS:
        assert k in art
    assert set(art["conformal_isolated"]) == {"uncorrected", "corrected"}
    net = pn.PigatNet(art, pf.NODE_FEATURES, pf.EDGE_FEATURES, pf.QUERY_PHYSICS)
    assert max(v["max_rel"] for v in net.check_golden().values()) < 1e-9
    # second call skips (resumable), the same spec is recognised
    assert tp.run_one("A4_s0", "A4", 0, hp, ds, masks, scale, dev, tmp_path, cache) is None


# ------------------------------------------------ audit regressions -----
def test_partial_fallback_regime_is_served_what_val_measured():
    # audit (conformal F1): a regime with 50 <= n < 333 cal rows keeps its own
    # quantiles below 0.997 and holds _global at 0.997. `fallbacks` used to be
    # the union over levels, so serving read _global at *every* level for it
    # while the val metrics used its own values.
    from types import SimpleNamespace

    from app.ml import pigat as pg
    o = _outputs()
    reg = o["regime"].copy()
    reg[:86] = "meo"                                   # like the real cal split's 86 meo rows
    o["regime"] = reg
    t = tp.conformal_tables(o)
    snap = SimpleNamespace(mode=pg.MODE_GRAPH)
    for name, blk in t.items():
        assert "meo" not in blk["fallbacks"] and "geo" in blk["fallbacks"]
        assert blk["joint"]["meo"]["0.997"] == blk["joint"]["_global"]["0.997"]   # 86 < 333
        assert blk["joint"]["meo"]["0.954"] != blk["joint"]["_global"]["0.954"]   # 86 >= 50
        assert blk["joint"]["geo"] == blk["joint"]["_global"]
        srv = SimpleNamespace(art={"conformal": {name: blk}}, conformal_set=name,
                              _table_name=pg.PigatUncertaintyModel._table_name)
        for r in pf.REGIME_NAMES:
            qj, qm, _ = pg.PigatUncertaintyModel._tables(srv, snap, r)
            for lk in LEVEL_KEYS:     # the trainer's metrics read exactly what serving serves
                assert tp._lookup(blk, "joint", np.array([r]), lk)[0] == qj[lk]
                np.testing.assert_array_equal(tp._lookup(blk, "marginal", np.array([r]), lk)[0], qm[lk])
        # an artifact in the old form (union fallbacks) is measured as served: _global
        old = {**blk, "fallbacks": ["meo", "geo"]}
        assert tp._lookup(old, "joint", np.array(["meo"]), "0.5")[0] == blk["joint"]["_global"]["0.5"]
    # absent leo_high (0 rows) and geo (40 < 50) are below the threshold at every level
    assert tp.full_fallbacks(t["uncorrected"]["n"]) == ["leo_high", "geo"]


class _Stop(Exception):
    pass


def test_resume_keeps_the_rows_touched_before_it(tmp_path, monkeypatch):
    # audit (leakage F1): `touched` was not checkpointed, so a resumed run's
    # end-of-run test check skipped every epoch before the resume
    ds, masks = _synthetic()
    dev = torch.device("cpu")
    cache = tp.build_cache(ds, masks, dev, keep_conj=False)
    hp = {**tp.BASE_HP, "max_epochs": 2, "chunk": 200}
    scale = np.array([0.3, 5.0, 0.3])
    real = tp.train_epoch

    def stop_at_epoch_1(*a, **k):
        if k.get("epoch", 0) >= 1:
            raise _Stop
        return real(*a, **k)

    monkeypatch.setattr(tp, "train_epoch", stop_at_epoch_1)
    with pytest.raises(_Stop):
        tp.run_one("A4_s0", "A4", 0, hp, ds, masks, scale, dev, tmp_path, cache)
    monkeypatch.setattr(tp, "train_epoch", real)
    ck_path = tmp_path / "A4_s0.ckpt.pt"
    clean = torch.load(ck_path, weights_only=False)
    assert clean["epoch"] == 0
    assert clean["touched"][masks["fit"]].all() and clean["touched"][masks["val"]].all()
    assert not clean["touched"][masks["test"]].any()
    # a test row touched before the resume now fails the end-of-run check
    bad = {**clean, "touched": clean["touched"].copy()}
    bad["touched"][np.flatnonzero(masks["test"])[0]] = True
    torch.save(bad, ck_path)
    with pytest.raises(RuntimeError, match="test-split"):
        tp.run_one("A4_s0", "A4", 0, hp, ds, masks, scale, dev, tmp_path, cache)
    # an older checkpoint without the mask resumes (every cached row counted as touched)
    legacy = {k: v for k, v in clean.items() if k != "touched"}
    torch.save(legacy, ck_path)
    art = tp.run_one("A4_s0", "A4", 0, hp, ds, masks, scale, dev, tmp_path, cache)
    assert art is not None and art["training"]["epochs_run"] == 2


def test_independent_test_objects_and_cache_guard(tmp_path):
    # audit (leakage F1): the cache check compared the masks with themselves
    rng = np.random.default_rng(3)
    norad = np.repeat(np.arange(1000, 1060), 3)
    manv = rng.uniform(0, 30, len(norad))
    thr = 21.886
    path = tmp_path / "err.csv"
    path.write_text("norad_id,maneuver_score\n" + "".join(f"{a},{float(b)!r}\n" for a, b in zip(norad, manv)))
    ids = tp.independent_test_norads(path, thr)
    m = gd.v2_split_masks(norad, manv, threshold=thr)
    np.testing.assert_array_equal(ids, np.unique(norad[m["test"]]))
    assert len(ids) == m["n_objects"]["test"]

    ds, masks = _synthetic()
    dev = torch.device("cpu")
    test_ids = np.unique(np.concatenate([s.q_norad for s in ds])[masks["test"]])
    cache = tp.build_cache(ds, masks, dev, keep_conj=False, test_norads=test_ids)
    assert not np.isin(np.concatenate([c.norad for c in cache]), test_ids).any()
    fit_obj = np.concatenate([s.q_norad for s in ds])[np.flatnonzero(masks["fit"])[:1]]
    with pytest.raises(RuntimeError, match="test-split objects"):
        tp.build_cache(ds, masks, dev, keep_conj=False, test_norads=np.r_[test_ids, fit_obj])


def test_no_silent_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="CUDA is not available"):
        tp.resolve_device("cuda:0")
    assert tp.resolve_device("cpu").type == "cpu"
    import inspect
    assert 'default="cuda:0"' in inspect.getsource(tp.main)
