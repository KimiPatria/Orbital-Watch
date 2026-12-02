"""PI-GAT torch model: size, numpy parity at production width, tau-derivatives,
self-loop / isolated-query behaviour, covariance construction, export."""
from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import physics_loss as pl
import pigat_model as pm
from app.ml.pigat_nn import PigatNet

F_NODE, F_EDGE = 29, 17          # the design doc's NODE_FEATURES / EDGE_FEATURES widths
LISTS = {"node_features": [f"n{i}" for i in range(F_NODE)],
         "edge_features": [f"e{i}" for i in range(F_EDGE)],
         "query_physics": list(pl.REQUIRED_PHYSICS)}


def _model(seed=0, **kw) -> pm.PigatModel:
    torch.manual_seed(seed)
    m = pm.PigatModel(pm.PigatConfig(f_node=F_NODE, f_edge=F_EDGE, **kw))
    with torch.no_grad():                         # make the head/correlations non-trivial
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m.eval()


def random_graph(seed=0, nc=400, nq=120, k=8, n_isolated=None, max_q_edges=24) -> dict:
    rng = np.random.default_rng(seed)
    n_isolated = max(1, nq // 10) if n_isolated is None else n_isolated
    src = np.concatenate([rng.choice(np.delete(np.arange(nc), t), k, replace=False)
                          for t in range(nc)])
    ctx_ei = np.stack([src, np.repeat(np.arange(nc), k)])
    qs, qd = [], []
    for q in range(n_isolated, nq):
        m = int(rng.integers(1, max_q_edges + 1))
        qs.append(rng.choice(nc, m, replace=False))
        qd.append(np.full(m, q))
    q_ei = np.stack([np.concatenate(qs), np.concatenate(qd)])
    return {"ctx_x": rng.normal(size=(nc, F_NODE)), "ctx_ei": ctx_ei,
            "ctx_ea": rng.normal(size=(ctx_ei.shape[1], F_EDGE)),
            "q_x": rng.normal(size=(nq, F_NODE)), "q_ei": q_ei,
            "q_ea": rng.normal(size=(q_ei.shape[1], F_EDGE)),
            "q_tau": np.exp(rng.uniform(np.log(0.05), np.log(12.0), nq))}


def _t(g: dict, dtype=torch.float64) -> dict:
    return {k: torch.as_tensor(v, dtype=torch.int64 if k.endswith("_ei") else dtype)
            for k, v in g.items()}


def test_param_count_is_sized_to_the_data():
    n = _model().n_params()
    assert 100_000 <= n <= 150_000, n
    assert _model(use_graph=False).n_params() < 25_000


def test_numpy_forward_matches_torch_on_large_graph():
    model = _model(1)
    art = pm.export_artifact_json(model, model.cfg, LISTS)
    json.dumps(art)                                         # plain JSON
    net = PigatNet(art, LISTS["node_features"], LISTS["edge_features"], LISTS["query_physics"])
    for rep in net.check_golden().values():
        assert rep["max_rel"] < 1e-9 and rep["max_abs"] < 1e-9
    g = random_graph(2)
    ref = pm.torch_outputs(pm.float64_copy(model, pm.rounded_state(model)), g)
    got = net.forward(**g)
    for k in ("mu", "Sigma", "chol", "C", "dT", "g_free"):
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-9, atol=1e-12, err_msg=k)
    # The shipped float32 training model vs the numpy forward: rounding to 7
    # significant digits plus float32 arithmetic, so loose but bounded.
    ref32 = pm.torch_outputs(model.float(), g)
    rel = np.abs(got["Sigma"] - ref32["Sigma"]) / np.maximum(np.abs(ref32["Sigma"]), 1e-3)
    assert rel.max() < 1e-3


def test_autograd_tau_derivatives_match_finite_differences():
    model = pm.float64_copy(_model(3))
    g = _t(random_graph(4, nc=60, nq=20))
    with torch.no_grad():
        h_q = model.encode(g["ctx_x"], g["ctx_ei"], g["ctx_ea"], g["q_x"], g["q_ei"], g["q_ea"])
    tau = torch.exp(torch.empty(20, 3, dtype=torch.float64).uniform_(np.log(0.1), np.log(10.0))).requires_grad_(True)
    mu = model.distribution(h_q, tau)["mu"]
    for comp in range(3):
        (d1,) = torch.autograd.grad(mu[..., comp].sum(), tau, create_graph=True)
        (d2,) = torch.autograd.grad(d1.sum(), tau, retain_graph=True)
        with torch.no_grad():
            def f(t):
                return model.distribution(h_q, t)["mu"][..., comp]
            h1, h2 = 1e-6, 1e-3
            fd1 = (f(tau + h1) - f(tau - h1)) / (2 * h1)
            fd2 = (f(tau + h2) - 2 * f(tau) + f(tau - h2)) / h2 ** 2
        assert torch.max(torch.abs(d1 - fd1) / (torch.abs(fd1) + 1e-3)) < 1e-6
        assert torch.max(torch.abs(d2 - fd2) / (torch.abs(fd2) + 1e-3)) < 1e-4


def test_isolated_query_is_well_defined_and_independent_of_catalog():
    model = pm.float64_copy(_model(5))
    g = random_graph(6, nc=50, nq=12, n_isolated=3)
    full = pm.torch_outputs(model, g)
    alone = dict(g, ctx_x=np.zeros((0, F_NODE)), ctx_ei=np.zeros((2, 0), np.int64),
                 ctx_ea=np.zeros((0, F_EDGE)), q_ei=np.zeros((2, 0), np.int64),
                 q_ea=np.zeros((0, F_EDGE)))
    iso = pm.torch_outputs(model, alone)
    for k in ("mu", "Sigma", "dT"):
        assert np.all(np.isfinite(iso[k]))
        np.testing.assert_allclose(full[k][:3], iso[k][:3], rtol=1e-12, atol=1e-14)
    assert np.max(np.abs(full["mu"][3:] - iso["mu"][3:])) > 1e-6   # edges do matter
    # numpy handles the empty catalog too
    art = pm.export_artifact_json(model.float(), model.cfg, LISTS)
    net = PigatNet(art, LISTS["node_features"], LISTS["edge_features"])
    assert np.all(np.isfinite(net.forward(**alone)["Sigma"]))


def test_neighbor_dropout_only_in_training_and_drops_whole_neighbourhoods():
    model = pm.float64_copy(_model(7, neighbor_dropout=1.0))
    g = _t(random_graph(8, nc=40, nq=10))
    with torch.no_grad():
        ev1, ev2 = model(**g)["mu"], model(**g)["mu"]
        assert torch.equal(ev1, ev2)
        model.train()
        dropped = model(**g)["mu"]
        model.eval()
        none = model(**dict(g, q_ei=torch.zeros((2, 0), dtype=torch.int64),
                            q_ea=torch.zeros((0, F_EDGE), dtype=torch.float64)))["mu"]
    assert torch.allclose(dropped, none, rtol=1e-12, atol=1e-14)


def test_covariance_construction_and_diag_arm():
    g = _t(random_graph(9, nc=40, nq=16))
    out = pm.float64_copy(_model(9))(**g)
    sig, chol = out["Sigma"], out["chol"]
    assert torch.allclose(sig, sig.transpose(-1, -2), atol=0)
    assert torch.all(torch.linalg.eigvalsh(sig) > 0)
    assert torch.allclose(chol @ chol.transpose(-1, -2), sig, rtol=1e-12, atol=1e-14)
    assert torch.all(torch.triu(chol, 1) == 0)
    assert torch.allclose(torch.diagonal(out["C"], dim1=-2, dim2=-1), torch.ones(16, 3, dtype=torch.float64))
    assert torch.max(torch.abs(out["C"] - torch.eye(3, dtype=torch.float64))) > 1e-3       # correlations learned-able
    dg = pm.float64_copy(_model(9, diag=True))(**g)
    assert torch.equal(dg["C"], torch.eye(3, dtype=torch.float64).expand(16, 3, 3))
    off = dg["Sigma"] * (1 - torch.eye(3, dtype=torch.float64))
    assert torch.all(off == 0)


def test_mlp_arm_ignores_the_graph():
    model = pm.float64_copy(_model(10, use_graph=False))
    g = random_graph(11, nc=30, nq=8)
    a = pm.torch_outputs(model, g)
    b = pm.torch_outputs(model, dict(g, ctx_x=np.zeros((0, F_NODE)), ctx_ei=np.zeros((2, 0)),
                                     ctx_ea=np.zeros((0, F_EDGE)), q_ei=np.zeros((2, 0)),
                                     q_ea=np.zeros((0, F_EDGE))))
    np.testing.assert_array_equal(a["mu"], b["mu"])


def test_head_reuses_cached_embedding_and_physics_backprops():
    model = _model(12).double().train()
    g = _t(random_graph(13, nc=40, nq=10))
    out = model(**g)
    again = model.distribution(out["h_q"], g["q_tau"][:, None])
    assert torch.allclose(again["mu"][:, 0], out["mu"], rtol=1e-12, atol=1e-14)
    names = list(pl.REQUIRED_PHYSICS)
    vals = {"n_rad_day": 96.0, "sma_km": 6828.0, "inc_rad": 0.9, "h_mean_km": 450.0,
            "a_drag_kmday2": 0.3, "drag_valid": 1.0, "T_now_K": 950.0, "T_fit_K": 900.0}
    phys = torch.tensor([[vals[k] for k in names]] * 10, dtype=torch.float64)
    y = torch.randn(10, 3, dtype=torch.float64)
    tau_col = pl.sample_collocation(10, 4, dtype=torch.float64)
    terms = pl.physics_terms(model.head_fn(out["h_q"]), tau_col, phys, names,
                             out["dT"], out["g_free"], lam_kep=1.0, lam_drag=1.0)
    loss = pl.gaussian_nll(y, out["mu"], out["chol"]).mean() + terms["total"]
    loss.backward()
    for name in ("head1.weight", "drag2.weight", "gat.2.att", "node_enc1.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_export_refuses_inconsistent_inputs():
    model = _model(14)
    with pytest.raises(ValueError):
        pm.export_artifact_json(model, model.cfg, dict(LISTS, node_features=["x"]))
    with pytest.raises(ValueError):
        pm.export_artifact_json(model, pm.PigatConfig(f_node=F_NODE, f_edge=F_EDGE, d=32), LISTS)
    with pytest.raises(KeyError):
        pm.export_artifact_json(model, model.cfg, LISTS, extra={"weights": 1})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_float32_training_step():
    model = _model(15).cuda().train()
    g = {k: v.cuda() for k, v in _t(random_graph(16), torch.float32).items()}
    out = model(**g)
    names = list(pl.REQUIRED_PHYSICS)
    phys = torch.tensor([[96.0, 6828.0, 0.9, 450.0, 0.3, 1.0, 950.0, 900.0]] * 120).cuda()
    terms = pl.physics_terms(model.head_fn(out["h_q"]),
                             pl.sample_collocation(120, 4, device="cuda"), phys, names,
                             out["dT"], out["g_free"], lam_kep=1.0, lam_drag=1.0)
    loss = pl.gaussian_nll(torch.zeros(120, 3, device="cuda"), out["mu"], out["chol"]).mean()
    (loss + terms["total"]).backward()
    assert torch.isfinite(loss) and torch.isfinite(terms["total"])
