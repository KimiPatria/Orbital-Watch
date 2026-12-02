"""PI-GAT network (torch, training-only) and its JSON export.

Contract: docs/pigat-design.md section 3. The backend never imports this file;
it runs `backend/app/ml/pigat_nn.py`, a numpy mirror of the same forward pass
with the same op order, over the JSON that `export_artifact_json` writes. That
JSON carries golden vectors computed here, so parity is a backend test that
needs no torch.

Shape of the network, and why
-----------------------------
* Node encoder Linear(F_node, d) -> SiLU -> Linear(d, d), edge encoder
  Linear(F_edge, 32) -> SiLU, shared by query and context nodes.
* Three edge-conditioned GATv2 layers: L1, L2 context->context, L3
  context->query. Per head `score = a^T LeakyReLU_0.2(W_s h_j + W_t h_i +
  W_e e_ij)`, softmax over the target's incoming edges **plus a self-loop**;
  message `W_v h_j + W_ev e_ij`; `h <- LN(h + W_o m)`, `h <- LN(h + FFN(h))`.
  The self-loop's encoded edge vector is exactly zero (W_e, W_ev carry no
  bias), so an isolated query -- replay, or no catalog -- is well defined: its
  attention is 1 on itself. Neighbour dropout (all of a query's incoming edges
  with probability p, training only) keeps that mode in-distribution.
* The softmax is a numerically stable scatter softmax: the per-target max is
  `scatter_reduce(amax)` over edges + self-loop (detached -- it cancels in the
  ratio, so it needs no gradient).
* Head on `[h_q, phi(tau)]`, `phi = [log1p(tau), tau/10, sqrt(tau/10)]`, MLP
  d+3 -> d -> d -> 9 with SiLU: it is C-infinity in tau for tau > 0, which the
  physics loss needs (first and second tau-derivatives by autograd). The
  9 outputs are mu (3, km), log sigma (3) and 3 correlation parameters.
* `Sigma = D C D + eps I`, `C = L_c L_c^T`, `L_c` lower-triangular with rows
  normalised to unit length -> unit diagonal and PD by construction. The
  correlation parameters are soft-bounded `p = pmax tanh(raw / pmax)` (pmax 10:
  |corr_RS|, |corr_RW| <= 10/sqrt(101) = 0.995, |corr_SW| <= sqrt(200/201) =
  0.9975, det C >= 1/(101*201) = 4.9e-5) so float32 Cholesky never meets a
  numerically singular C;
  the exported Cholesky is the closed-form 3x3 Cholesky of Sigma *including*
  eps, i.e. exactly the factor the NLL uses.
* tau-independent drag latents from h_q only: `dT = 300 tanh(u)` K and
  `g_free = 0.05 v` km/day^2 (regularised to 0 by the physics prior).

Two forward entry points matter to the trainer: `encode` runs the GNN once
per snapshot and returns h_q; `distribution(h_q, tau)` / `head_fn(h_q)`
evaluate the head at any taus (labels, or extra collocation points) reusing
that cached h_q.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARTIFACT_FORMAT = "pigat-nn-v1"
N_GAT_LAYERS = 3   # L1, L2 ctx->ctx; L3 ctx->query
LEAKY_SLOPE = 0.2


@dataclass
class PigatConfig:
    f_node: int
    f_edge: int
    d: int = 64
    heads: int = 4
    d_edge: int = 32
    d_drag: int = 32
    use_graph: bool = True          # False = the MLP arm (no L1-L3)
    diag: bool = False              # True = C = I
    neighbor_dropout: float = 0.15  # p of dropping all of a query's edges (train only)
    eps_km2: float = 1e-4           # (0.01 km)^2 added to Sigma
    corr_pmax: float = 10.0
    ln_eps: float = 1e-5
    dT_max_K: float = 300.0
    g_free_scale: float = 0.05
    # Output affine so a cold-started head is in the right units. The trainer
    # may set these from fit-split statistics; they are part of the artifact.
    mu_scale_km: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    log_sigma_bias: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PigatConfig":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


def phi_tau(tau: torch.Tensor) -> torch.Tensor:
    """[..] -> [.., 3]: log1p(tau), tau/10, sqrt(tau/10)."""
    t = tau.clamp_min(0.0)
    return torch.stack([torch.log1p(t), t / 10.0, torch.sqrt(t / 10.0)], dim=-1)


def cholesky3(s: torch.Tensor) -> torch.Tensor:
    """Closed-form Cholesky of [..., 3, 3] SPD matrices (same formula in numpy)."""
    l00 = torch.sqrt(s[..., 0, 0])
    l10 = s[..., 1, 0] / l00
    l20 = s[..., 2, 0] / l00
    l11 = torch.sqrt(s[..., 1, 1] - l10 * l10)
    l21 = (s[..., 2, 1] - l20 * l10) / l11
    l22 = torch.sqrt(s[..., 2, 2] - l20 * l20 - l21 * l21)
    z = torch.zeros_like(l00)
    return torch.stack([
        torch.stack([l00, z, z], -1),
        torch.stack([l10, l11, z], -1),
        torch.stack([l20, l21, l22], -1),
    ], -2)


def covariance_from_raw(raw: torch.Tensor, cfg: PigatConfig) -> dict:
    """raw [..., 9] -> mu, log_sigma, sigma, L_c, C, Sigma, chol."""
    mu_scale = raw.new_tensor(cfg.mu_scale_km)
    ls_bias = raw.new_tensor(cfg.log_sigma_bias)
    mu = raw[..., 0:3] * mu_scale
    log_sigma = raw[..., 3:6] + ls_bias
    sigma = torch.exp(log_sigma)
    one = torch.ones_like(raw[..., 0])
    zero = torch.zeros_like(one)
    if cfg.diag:
        p0 = p1 = p2 = zero
    else:
        pm = cfg.corr_pmax
        p = pm * torch.tanh(raw[..., 6:9] / pm)
        p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    n1 = torch.sqrt(1.0 + p0 * p0)
    n2 = torch.sqrt(1.0 + p1 * p1 + p2 * p2)
    lc = torch.stack([
        torch.stack([one, zero, zero], -1),
        torch.stack([p0 / n1, one / n1, zero], -1),
        torch.stack([p1 / n2, p2 / n2, one / n2], -1),
    ], -2)
    a = sigma[..., :, None] * lc                       # D L_c
    eye = torch.eye(3, dtype=raw.dtype, device=raw.device)
    cov = a @ a.transpose(-1, -2) + cfg.eps_km2 * eye
    corr = lc @ lc.transpose(-1, -2)
    return {"mu": mu, "log_sigma": log_sigma, "sigma": sigma, "L_c": lc,
            "C": corr, "Sigma": cov, "chol": cholesky3(cov)}


class EdgeGATv2(nn.Module):
    """One edge-conditioned GATv2 layer with self-loops, residual LN and FFN."""

    def __init__(self, d: int, heads: int, d_edge: int, ln_eps: float):
        super().__init__()
        if d % heads:
            raise ValueError("d must be divisible by heads")
        self.d, self.heads, self.dh = d, heads, d // heads
        self.w_s = nn.Linear(d, d)
        self.w_t = nn.Linear(d, d, bias=False)
        self.w_e = nn.Linear(d_edge, d, bias=False)
        self.att = nn.Parameter(torch.randn(heads, self.dh) / math.sqrt(self.dh))
        self.w_v = nn.Linear(d, d)
        self.w_ev = nn.Linear(d_edge, d, bias=False)
        self.w_o = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d, eps=ln_eps)
        self.ffn1 = nn.Linear(d, 2 * d)
        self.ffn2 = nn.Linear(2 * d, d)
        self.ln2 = nn.LayerNorm(d, eps=ln_eps)

    def forward(self, h_src: torch.Tensor, h_tgt: torch.Tensor, ei: torch.Tensor,
                e: torch.Tensor) -> torch.Tensor:
        """h_src [Ns,d], h_tgt [Nt,d], ei [2,E] (row0 into h_src, row1 into
        h_tgt), e [E, d_edge] encoded edge features -> new h_tgt [Nt,d]."""
        nt, hh, dh = h_tgt.shape[0], self.heads, self.dh
        src, dst = ei[0], ei[1]
        s_src = self.w_s(h_src)
        s_tgt = s_src if h_src is h_tgt else self.w_s(h_tgt)
        t_tgt = self.w_t(h_tgt)
        v_src = self.w_v(h_src)
        v_tgt = v_src if h_src is h_tgt else self.w_v(h_tgt)

        pre = torch.cat([s_src[src] + t_tgt[dst] + self.w_e(e), s_tgt + t_tgt], 0)
        pre = F.leaky_relu(pre, LEAKY_SLOPE).view(-1, hh, dh)
        score = (pre * self.att).sum(-1)                                  # [E+Nt, H]
        dst_all = torch.cat([dst, torch.arange(nt, device=dst.device, dtype=dst.dtype)])
        idx = dst_all[:, None].expand(-1, hh)
        mx = torch.full((nt, hh), -math.inf, dtype=score.dtype, device=score.device)
        mx = mx.scatter_reduce(0, idx, score.detach(), reduce="amax", include_self=True)
        ex = torch.exp(score - mx[dst_all])
        den = torch.zeros((nt, hh), dtype=score.dtype, device=score.device).index_add(0, dst_all, ex)
        alpha = ex / den[dst_all]

        msg = torch.cat([v_src[src] + self.w_ev(e), v_tgt], 0).view(-1, hh, dh)
        m = torch.zeros((nt, hh, dh), dtype=msg.dtype, device=msg.device)
        m = m.index_add(0, dst_all, alpha[..., None] * msg).reshape(nt, hh * dh)
        h = self.ln1(h_tgt + self.w_o(m))
        return self.ln2(h + self.ffn2(F.silu(self.ffn1(h))))


class PigatModel(nn.Module):
    def __init__(self, cfg: PigatConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.node_enc1 = nn.Linear(cfg.f_node, d)
        self.node_enc2 = nn.Linear(d, d)
        if cfg.use_graph:
            self.edge_enc = nn.Linear(cfg.f_edge, cfg.d_edge)
            self.gat = nn.ModuleList(
                [EdgeGATv2(d, cfg.heads, cfg.d_edge, cfg.ln_eps) for _ in range(N_GAT_LAYERS)])
        self.head1 = nn.Linear(d + 3, d)
        self.head2 = nn.Linear(d, d)
        self.head3 = nn.Linear(d, 9)
        self.drag1 = nn.Linear(d, cfg.d_drag)
        self.drag2 = nn.Linear(cfg.d_drag, 2)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # --------------------------------------------------------------- GNN --
    def encode_nodes(self, x: torch.Tensor) -> torch.Tensor:
        return self.node_enc2(F.silu(self.node_enc1(x)))

    def _drop_query_edges(self, q_ei: torch.Tensor, q_ea: torch.Tensor, n_query: int):
        """Neighbour dropout: with prob p a query loses *all* incoming edges
        (training only), so isolated mode is seen during training."""
        p = self.cfg.neighbor_dropout
        if not self.training or p <= 0 or q_ei.shape[1] == 0:
            return q_ei, q_ea
        keep_q = torch.rand(n_query, device=q_ei.device) >= p
        m = keep_q[q_ei[1]]
        return q_ei[:, m], q_ea[m]

    def encode(self, ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea) -> torch.Tensor:
        """Run encoders + L1-L3 once per snapshot; returns h_q [Nq, d]."""
        h_q = self.encode_nodes(q_x)
        if not self.cfg.use_graph:
            return h_q
        h_c = self.encode_nodes(ctx_x)
        e_c = F.silu(self.edge_enc(ctx_ea))
        q_ei, q_ea = self._drop_query_edges(q_ei, q_ea, q_x.shape[0])
        e_q = F.silu(self.edge_enc(q_ea))
        h_c = self.gat[0](h_c, h_c, ctx_ei, e_c)
        h_c = self.gat[1](h_c, h_c, ctx_ei, e_c)
        return self.gat[2](h_c, h_q, q_ei, e_q)

    # -------------------------------------------------------------- head --
    def head_raw(self, h_q: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """h_q [Nq,d], tau [Nq] or [Nq,K] -> raw [Nq,9] or [Nq,K,9]."""
        if tau.dim() == 1:
            z = torch.cat([h_q, phi_tau(tau)], -1)
        else:
            k = tau.shape[1]
            z = torch.cat([h_q[:, None, :].expand(-1, k, -1), phi_tau(tau)], -1)
        z = F.silu(self.head1(z))
        z = F.silu(self.head2(z))
        return self.head3(z)

    def distribution(self, h_q: torch.Tensor, tau: torch.Tensor) -> dict:
        return covariance_from_raw(self.head_raw(h_q, tau), self.cfg)

    def head_fn(self, h_q: torch.Tensor):
        """Closure tau [Nq,K] -> (mu, sigma), for physics_loss.physics_terms."""
        def fn(tau: torch.Tensor):
            out = self.distribution(h_q, tau)
            return out["mu"], out["sigma"]
        return fn

    def drag_latents(self, h_q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = self.drag2(F.silu(self.drag1(h_q)))
        return self.cfg.dT_max_K * torch.tanh(u[:, 0]), self.cfg.g_free_scale * u[:, 1]

    def forward(self, ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea, q_tau) -> dict:
        """Full pass for one snapshot batch. Returns mu [Nq,3], Sigma/chol/C
        [Nq,3,3], sigma/log_sigma [Nq,3], dT/g_free [Nq], h_q [Nq,d]."""
        h_q = self.encode(ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea)
        out = self.distribution(h_q, q_tau)
        out["dT"], out["g_free"] = self.drag_latents(h_q)
        out["h_q"] = h_q
        return out


# ---------------------------------------------------------------- export --
def _round7(a: np.ndarray):
    flat = [float(f"{v:.7g}") for v in np.asarray(a, dtype=np.float64).ravel()]
    return np.array(flat, dtype=np.float64).reshape(np.shape(a))


def rounded_state(model: PigatModel) -> dict[str, np.ndarray]:
    return {k: _round7(v.detach().cpu().double().numpy()) for k, v in model.state_dict().items()}


def golden_graph(cfg: PigatConfig, seed: int = 20260417) -> dict:
    """A small fixed graph for parity vectors.

    7 context nodes with 14 ctx->ctx edges; 4 queries: q0 isolated (zero
    incoming edges), q1 one edge, q2 an edge from every context node, q3 three
    edges. Ages span the label range.
    """
    rng = np.random.default_rng(seed)
    nc, nq = 7, 4
    pairs = set()
    while len(pairs) < 14:
        s, t = rng.integers(0, nc, 2)
        if s != t:
            pairs.add((int(s), int(t)))
    ctx_ei = np.array(sorted(pairs), dtype=np.int64).T
    q_src = [3] + list(range(nc)) + [0, 4, 6]
    q_dst = [1] + [2] * nc + [3, 3, 3]
    q_ei = np.array([q_src, q_dst], dtype=np.int64)
    return {
        "ctx_x": rng.normal(size=(nc, cfg.f_node)),
        "ctx_ei": ctx_ei,
        "ctx_ea": rng.normal(size=(ctx_ei.shape[1], cfg.f_edge)),
        "q_x": rng.normal(size=(nq, cfg.f_node)),
        "q_ei": q_ei,
        "q_ea": rng.normal(size=(q_ei.shape[1], cfg.f_edge)),
        "q_tau": np.array([0.05, 1.0, 3.5, 12.0]),
    }


def float64_copy(model: PigatModel, state: dict[str, np.ndarray] | None = None) -> PigatModel:
    """Eval-mode float64 CPU copy, optionally loaded with (rounded) weights."""
    m = copy.deepcopy(model).cpu().double().eval()
    if state is not None:
        m.load_state_dict({k: torch.from_numpy(np.asarray(v, np.float64)) for k, v in state.items()})
    return m


def torch_outputs(model: PigatModel, graph: dict) -> dict[str, np.ndarray]:
    """Run `model` (any dtype/device) on a numpy graph dict; numpy outputs."""
    p = next(model.parameters())
    def t(a, integer=False):
        return torch.as_tensor(np.asarray(a), dtype=torch.int64 if integer else p.dtype,
                               device=p.device)
    with torch.no_grad():
        out = model(t(graph["ctx_x"]), t(graph["ctx_ei"], True), t(graph["ctx_ea"]),
                    t(graph["q_x"]), t(graph["q_ei"], True), t(graph["q_ea"]),
                    t(graph["q_tau"]))
    return {k: out[k].detach().cpu().double().numpy()
            for k in ("mu", "Sigma", "chol", "C", "sigma", "dT", "g_free")}


def export_artifact_json(model: PigatModel, config: PigatConfig | dict,
                         feature_lists: dict, extra: dict | None = None) -> dict:
    """Plain-JSON artifact: config, feature lists, rounded weights, golden vectors.

    feature_lists: {"node_features": [...], "edge_features": [...],
                    "query_physics": [...]} (the pigat_features lists).
    Weights are state_dict tensors as nested lists rounded to 7 significant
    digits. Golden outputs are computed in float64 from the *rounded* weights,
    so the numpy forward can match them to ~1e-12, not merely to float32.
    `extra` (conformal tables, metrics, provenance...) is merged at top level.
    """
    cfg = config if isinstance(config, PigatConfig) else PigatConfig.from_dict(config)
    if cfg.to_dict() != model.cfg.to_dict():
        raise ValueError("config differs from model.cfg; the artifact would describe a "
                         "different network than the weights")
    nf, ef = list(feature_lists["node_features"]), list(feature_lists["edge_features"])
    if len(nf) != cfg.f_node or len(ef) != cfg.f_edge:
        raise ValueError(f"feature lists ({len(nf)}, {len(ef)}) do not match config "
                         f"({cfg.f_node}, {cfg.f_edge})")
    state = rounded_state(model)
    m64 = float64_copy(model, state)
    graph = golden_graph(cfg)
    outs = torch_outputs(m64, graph)
    art = {
        "format": ARTIFACT_FORMAT,
        "config": cfg.to_dict(),
        "n_params": int(model.n_params()),
        "node_features": nf,
        "edge_features": ef,
        "query_physics": list(feature_lists.get("query_physics", [])),
        "weights": {k: v.tolist() for k, v in state.items()},
        "golden": {
            "inputs": {k: np.asarray(v).tolist() for k, v in graph.items()},
            "outputs": {k: v.tolist() for k, v in outs.items()},
            "note": "torch float64 forward from the rounded weights, eval mode",
        },
    }
    for k, v in (extra or {}).items():
        if k in art:
            raise KeyError(f"extra key {k!r} collides with a reserved artifact key")
        art[k] = v
    return art
