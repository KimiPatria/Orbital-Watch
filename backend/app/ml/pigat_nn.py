"""PI-GAT forward pass in numpy, plus the covariance / chi^2_3 / conformal
helpers the calibrated layer needs -- inference only, no torch.

The network is trained in torch (`training/pigat_model.py`) and frozen to a
plain-JSON artifact. Running it here, rather than through ONNX, keeps the
property the rest of the repo documents: the runtime never needs a training
stack. The price is that this file must mirror the torch forward op for op
(same Linear / LayerNorm eps / LeakyReLU 0.2 / SiLU / stable scatter softmax,
same covariance construction). That is checked, not assumed: every artifact
carries golden vectors computed by torch in float64 from the rounded weights,
and `backend/tests/test_pigat_nn.py` compares against them.

Graph inputs per snapshot (dimension-agnostic; widths come from the artifact):
    ctx_x [Nc,F_node], ctx_ei [2,Ec] (row0 src ctx, row1 dst ctx), ctx_ea [Ec,F_edge],
    q_x [Nq,F_node],   q_ei [2,Eq]  (row0 src ctx, row1 dst query), q_ea [Eq,F_edge],
    q_tau [Nq] days.
A query with zero incoming edges is well defined (self-loop only): that is the
isolated / replay mode, and it was trained under neighbour dropout.

Calibration helpers (design doc section 5): `mahalanobis` for the joint
ellipsoid score, `marginal_scores` for per-component scores,
`conformal_quantile` / `mondrian_quantiles` with the same order statistic and
`min_calibration_samples` / >= 50 rule as the v2 trainer, `scale_sigma` to put
a Gaussian's `level` ellipsoid on the empirical one, and `clip_sigma` for the
v2-style floor / cap applied to D only so the learned correlation survives.
`chi2_3_cdf` is closed form; its quantile is bisected (no scipy).
"""
from __future__ import annotations

import math

import numpy as np

from .features import UNCERTAINTY_REGIMES, min_calibration_samples

ARTIFACT_FORMAT = "pigat-nn-v1"
N_GAT_LAYERS = 3
LEAKY_SLOPE = 0.2


# ----------------------------------------------------------- primitives ---
def _silu(x: np.ndarray) -> np.ndarray:
    # exp(-x) overflows to inf for x < -709 and x / inf = -0.0 is the correct
    # limit; silence the RuntimeWarning rather than change the arithmetic (the
    # golden-vector parity depends on this exact expression).
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


def _leaky(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, x, LEAKY_SLOPE * x)


def _layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def phi_tau(tau: np.ndarray) -> np.ndarray:
    t = np.maximum(np.asarray(tau, float), 0.0)
    return np.stack([np.log1p(t), t / 10.0, np.sqrt(t / 10.0)], axis=-1)


def cholesky3(s: np.ndarray) -> np.ndarray:
    """Closed-form Cholesky of [..., 3, 3] SPD matrices (same formula as torch)."""
    l00 = np.sqrt(s[..., 0, 0])
    l10 = s[..., 1, 0] / l00
    l20 = s[..., 2, 0] / l00
    l11 = np.sqrt(s[..., 1, 1] - l10 * l10)
    l21 = (s[..., 2, 1] - l20 * l10) / l11
    l22 = np.sqrt(s[..., 2, 2] - l20 * l20 - l21 * l21)
    out = np.zeros(s.shape, dtype=float)
    out[..., 0, 0], out[..., 1, 0], out[..., 1, 1] = l00, l10, l11
    out[..., 2, 0], out[..., 2, 1], out[..., 2, 2] = l20, l21, l22
    return out


def covariance_from_raw(raw: np.ndarray, cfg: dict) -> dict:
    """raw [..., 9] head output -> mu, log_sigma, sigma, L_c, C, Sigma, chol."""
    mu = raw[..., 0:3] * np.asarray(cfg["mu_scale_km"], float)
    log_sigma = raw[..., 3:6] + np.asarray(cfg["log_sigma_bias"], float)
    sigma = np.exp(log_sigma)
    if cfg["diag"]:
        p = np.zeros(raw.shape[:-1] + (3,))
    else:
        pm = float(cfg["corr_pmax"])
        p = pm * np.tanh(raw[..., 6:9] / pm)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    n1 = np.sqrt(1.0 + p0 * p0)
    n2 = np.sqrt(1.0 + p1 * p1 + p2 * p2)
    lc = np.zeros(raw.shape[:-1] + (3, 3))
    lc[..., 0, 0] = 1.0
    lc[..., 1, 0], lc[..., 1, 1] = p0 / n1, 1.0 / n1
    lc[..., 2, 0], lc[..., 2, 1], lc[..., 2, 2] = p1 / n2, p2 / n2, 1.0 / n2
    a = sigma[..., :, None] * lc
    cov = a @ np.swapaxes(a, -1, -2) + float(cfg["eps_km2"]) * np.eye(3)
    corr = lc @ np.swapaxes(lc, -1, -2)
    return {"mu": mu, "log_sigma": log_sigma, "sigma": sigma, "L_c": lc,
            "C": corr, "Sigma": cov, "chol": cholesky3(cov)}


# ------------------------------------------------------------- network ----
class PigatNet:
    """Numpy mirror of `training/pigat_model.PigatModel` (eval mode).

    Refuses an artifact whose feature lists differ from the ones the caller's
    feature code produces -- the same rule `UncertaintyModel` applies -- because
    a silently re-ordered column is a wrong prediction, not an error.
    """

    def __init__(self, artifact: dict, node_features: list[str], edge_features: list[str],
                 query_physics: list[str] | None = None):
        if artifact.get("format") != ARTIFACT_FORMAT:
            raise ValueError(f"not a {ARTIFACT_FORMAT} artifact: {artifact.get('format')!r}")
        checks = [("node_features", node_features), ("edge_features", edge_features)]
        if query_physics is not None:
            checks.append(("query_physics", query_physics))
        for key, have in checks:
            if list(artifact.get(key, [])) != list(have):
                raise ValueError(
                    f"artifact {key} do not match code -- retrain with the current "
                    "pigat_features rather than editing the artifact.")
        self.art = artifact
        self.cfg = dict(artifact["config"])
        if self.cfg["f_node"] != len(node_features) or self.cfg["f_edge"] != len(edge_features):
            raise ValueError("artifact config widths do not match its feature lists")
        self.w = {k: np.asarray(v, float) for k, v in artifact["weights"].items()}
        self.use_graph = bool(self.cfg["use_graph"])
        self.heads = int(self.cfg["heads"])
        self.d = int(self.cfg["d"])
        self.ln_eps = float(self.cfg["ln_eps"])

    def _lin(self, name: str, x: np.ndarray) -> np.ndarray:
        y = x @ self.w[name + ".weight"].T
        b = self.w.get(name + ".bias")
        return y if b is None else y + b

    def _ln(self, name: str, x: np.ndarray) -> np.ndarray:
        return _layer_norm(x, self.w[name + ".weight"], self.w[name + ".bias"], self.ln_eps)

    def _gat(self, li: int, h_src, h_tgt, ei, e, same: bool) -> np.ndarray:
        p = f"gat.{li}."
        nt, hh = h_tgt.shape[0], self.heads
        dh = self.d // hh
        src, dst = ei[0], ei[1]
        s_src = self._lin(p + "w_s", h_src)
        s_tgt = s_src if same else self._lin(p + "w_s", h_tgt)
        t_tgt = self._lin(p + "w_t", h_tgt)
        v_src = self._lin(p + "w_v", h_src)
        v_tgt = v_src if same else self._lin(p + "w_v", h_tgt)

        pre = np.concatenate([s_src[src] + t_tgt[dst] + self._lin(p + "w_e", e),
                              s_tgt + t_tgt], 0)
        pre = _leaky(pre).reshape(-1, hh, dh)
        score = (pre * self.w[p + "att"]).sum(-1)                         # [E+Nt, H]
        dst_all = np.concatenate([dst, np.arange(nt, dtype=dst.dtype)])
        mx = np.full((nt, hh), -np.inf)
        np.maximum.at(mx, dst_all, score)
        ex = np.exp(score - mx[dst_all])
        den = np.zeros((nt, hh))
        np.add.at(den, dst_all, ex)
        alpha = ex / den[dst_all]

        msg = np.concatenate([v_src[src] + self._lin(p + "w_ev", e), v_tgt], 0)
        msg = msg.reshape(-1, hh, dh)
        m = np.zeros((nt, hh, dh))
        np.add.at(m, dst_all, alpha[..., None] * msg)
        h = self._ln(p + "ln1", h_tgt + self._lin(p + "w_o", m.reshape(nt, hh * dh)))
        return self._ln(p + "ln2", h + self._lin(p + "ffn2", _silu(self._lin(p + "ffn1", h))))

    def encode_nodes(self, x: np.ndarray) -> np.ndarray:
        return self._lin("node_enc2", _silu(self._lin("node_enc1", x)))

    def encode(self, ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea) -> np.ndarray:
        """Encoders + L1-L3; returns h_q [Nq, d]."""
        if not self.use_graph:
            fn = int(self.cfg["f_node"])
            return self.encode_nodes(np.asarray(q_x, float).reshape(-1, fn))
        return self.encode_queries(self.encode_context(ctx_x, ctx_ei, ctx_ea), q_x, q_ei, q_ea)

    def encode_context(self, ctx_x, ctx_ei, ctx_ea) -> np.ndarray:
        """Context side only: node encoder + L1 + L2, h_c [Nc, d].

        Queries feed nothing, so this depends on the snapshot alone and a
        server can compute it once per snapshot day and reuse it for every
        query (`encode_queries`); `encode` is exactly the composition of the
        two. Returns the encoded nodes unchanged for an MLP-arm artifact."""
        fn, fe = int(self.cfg["f_node"]), int(self.cfg["f_edge"])
        h_c = self.encode_nodes(np.asarray(ctx_x, float).reshape(-1, fn))
        if not self.use_graph:
            return h_c
        ctx_ei = np.asarray(ctx_ei, np.int64).reshape(2, -1)
        ctx_ea = np.asarray(ctx_ea, float).reshape(-1, fe)
        e_c = _silu(self._lin("edge_enc", ctx_ea))
        h_c = self._gat(0, h_c, h_c, ctx_ei, e_c, True)
        return self._gat(1, h_c, h_c, ctx_ei, e_c, True)

    def encode_queries(self, h_c, q_x, q_ei, q_ea) -> np.ndarray:
        """Query side: node encoder + L3 (context -> query) from a cached h_c."""
        fn, fe = int(self.cfg["f_node"]), int(self.cfg["f_edge"])
        h_q = self.encode_nodes(np.asarray(q_x, float).reshape(-1, fn))
        if not self.use_graph:
            return h_q
        h_c = np.asarray(h_c, float).reshape(-1, self.d)
        q_ei = np.asarray(q_ei, np.int64).reshape(2, -1)
        q_ea = np.asarray(q_ea, float).reshape(-1, fe)
        e_q = _silu(self._lin("edge_enc", q_ea))
        return self._gat(2, h_c, h_q, q_ei, e_q, False)

    def head_raw(self, h_q: np.ndarray, tau: np.ndarray) -> np.ndarray:
        tau = np.asarray(tau, float)
        if tau.ndim == 1:
            z = np.concatenate([h_q, phi_tau(tau)], -1)
        else:
            k = tau.shape[1]
            z = np.concatenate([np.repeat(h_q[:, None, :], k, 1), phi_tau(tau)], -1)
        z = _silu(self._lin("head1", z))
        z = _silu(self._lin("head2", z))
        return self._lin("head3", z)

    def distribution(self, h_q: np.ndarray, tau: np.ndarray) -> dict:
        """mu/sigma/log_sigma [..,3], Sigma/chol/C/L_c [..,3,3] at ages tau
        ([Nq], or [Nq,K] for a growth curve) from a cached h_q."""
        return covariance_from_raw(self.head_raw(h_q, tau), self.cfg)

    def drag_latents(self, h_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u = self._lin("drag2", _silu(self._lin("drag1", h_q)))
        return (float(self.cfg["dT_max_K"]) * np.tanh(u[:, 0]),
                float(self.cfg["g_free_scale"]) * u[:, 1])

    def forward(self, ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea, q_tau) -> dict:
        h_q = self.encode(ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea)
        out = self.distribution(h_q, q_tau)
        out["dT"], out["g_free"] = self.drag_latents(h_q)
        out["h_q"] = h_q
        return out

    def check_golden(self) -> dict:
        """Max abs / rel deviation from the artifact's torch golden vectors."""
        g = self.art["golden"]
        out = self.forward(**{k: np.asarray(v) for k, v in g["inputs"].items()})
        rep = {}
        for k, ref in g["outputs"].items():
            ref = np.asarray(ref, float)
            diff = np.abs(out[k] - ref)
            rep[k] = {"max_abs": float(diff.max(initial=0.0)),
                      "max_rel": float((diff / np.maximum(np.abs(ref), 1e-12)).max(initial=0.0))}
        return rep


# ------------------------------------------------------------- chi^2_3 ----
def chi2_3_cdf(x: float) -> float:
    """CDF of chi-squared with 3 dof: erf(sqrt(x/2)) - sqrt(2x/pi) exp(-x/2)."""
    if x <= 0.0:
        return 0.0
    return math.erf(math.sqrt(x / 2.0)) - math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)


def chi2_3_quantile(level: float) -> float:
    """Inverse of `chi2_3_cdf` by bisection (200 halvings: exact to float)."""
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    lo, hi = 0.0, 16.0
    while chi2_3_cdf(hi) < level:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if chi2_3_cdf(mid) < level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------- covariance helpers ---
def mahalanobis(e: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """sqrt(e^T Sigma^-1 e) for e [...,3], Sigma [...,3,3]."""
    e = np.asarray(e, float)
    sol = np.linalg.solve(np.asarray(sigma, float), e[..., None])[..., 0]
    return np.sqrt(np.maximum(np.einsum("...i,...i->...", e, sol), 0.0))


def marginal_scores(e: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """|e_k| / sqrt(Sigma_kk) per component, [...,3]."""
    return np.abs(np.asarray(e, float)) / np.sqrt(np.diagonal(sigma, axis1=-2, axis2=-1))


def uncorrected_covariance(sigma: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Sigma + mu mu^T: the second moment about zero, for residuals e = y when
    positions stay pure SGP4 (the mean correction is not applied)."""
    mu = np.asarray(mu, float)
    return np.asarray(sigma, float) + mu[..., :, None] * mu[..., None, :]


def scale_sigma(sigma: np.ndarray, q: float, level: float) -> np.ndarray:
    """Sigma * q^2 / chi2_3(level): a Gaussian whose `level` ellipsoid has
    Mahalanobis radius q under the uncalibrated Sigma."""
    return np.asarray(sigma, float) * (float(q) ** 2 / chi2_3_quantile(level))


def clip_sigma(sigma: np.ndarray, floor_km, cap_km) -> np.ndarray:
    """Clip each component's sigma to [floor, cap] by rescaling D only, so the
    correlation matrix is unchanged."""
    sigma = np.asarray(sigma, float)
    s = np.sqrt(np.diagonal(sigma, axis1=-2, axis2=-1))
    r = np.clip(s, np.asarray(floor_km, float), np.asarray(cap_km, float)) / s
    return sigma * r[..., :, None] * r[..., None, :]


# ------------------------------------------------------------- conformal --
def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Split-conformal ceil((n+1) level)/n order statistic (as train_uncertainty)."""
    scores = np.asarray(scores, float)
    n = len(scores)
    if n < min_calibration_samples(level):
        raise ValueError(f"{n} calibration scores cannot express level {level}")
    q = min(np.ceil((n + 1) * level) / n, 1.0)
    return float(np.quantile(scores, q, method="higher"))


def mondrian_quantiles(scores: np.ndarray, regimes: np.ndarray, level: float,
                       regime_names: list[str] | None = None) -> tuple[dict, list[str]]:
    """Per-regime conformal quantiles with a `_global` entry, using the v2 rule:
    a regime gets its own quantile only with >= max(min_calibration_samples, 50)
    points; the regimes that fall back are returned so they can be recorded."""
    scores, regimes = np.asarray(scores, float), np.asarray(regimes)
    names = regime_names or [r["name"] for r in UNCERTAINTY_REGIMES]
    out = {"_global": conformal_quantile(scores, level)}
    need = max(min_calibration_samples(level), 50)
    fell_back = []
    for name in names:
        m = regimes == name
        if m.sum() >= need:
            out[name] = conformal_quantile(scores[m], level)
        else:
            fell_back.append(name)
    return out, fell_back


def conformal_table_regime(tab: dict, regime: str) -> str:
    """The entry of a 5.1 conformal set (`{joint, marginal, n, fallbacks}`)
    that a query in `regime` is calibrated with: its own entry, or `_global`
    when the regime is listed in `fallbacks` or has no entry. The single rule
    shared by serving (`pigat.PigatUncertaintyModel._tables`) and the
    trainer's validation metrics, so the val numbers describe what is served.
    A regime's own entry already holds `_global` at any level where it had
    too few calibration rows (training/train_pigat.conformal_tables)."""
    fallbacks = set(tab.get("fallbacks", []))
    if regime in fallbacks or regime not in tab["joint"] or regime not in tab["marginal"]:
        return "_global"
    return regime
