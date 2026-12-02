"""Physics terms and the likelihood for PI-GAT training (torch, training-only).

What the physics actually constrains
------------------------------------
The label is the SGP4 position *error* `y = r_pred - r_ref` in RSW (km) as a
function of TLE age `tau` (days). Linearised about the reference orbit, an
error obeys relative-motion dynamics. Orbit-averaged (secular) and with the
Schweighart-Sedwick J2 correction `c = sqrt(1 + s)`,
`s = (3 J2 R_E^2 / (8 a^2)) (1 + 3 cos 2i)`, the equations

    R'' - 2 n c S' - (5c^2 - 2) n^2 R = f_R
    S'' + 2 n c R'                    = f_S

have, for a constant tangential forcing `g` and `f_R = 0`, the secular solution

    S'  = -kappa n R_mean,      kappa = (5c^2 - 2) / (2c)       (3/2 at c = 1)
    S'' = -beta g,              beta  = (5c^2 - 2) / (2 - c^2)  (3   at c = 1)

(derivation: integrate the S equation once, substitute into R, take the
particular solution; `training/tests/test_physics_loss.py` checks both by RK4
integration of the full linear equations). The design doc wrote `S'' = -3 g`,
which is the c = 1 value; using `beta(c)` keeps J2 entering "as c != 1 in both
equations", which is the doc's own rule. The difference is O(s) ~ 1e-3.

These constrain the **mean** `mu(tau)` only. A TLE's instantaneous radial error
also carries short-period and eccentricity-phase terms with zero orbit-average;
those belong in `Sigma`, not `mu`, and nothing here touches `Sigma` except
through the stop-gradient scales.

The drag forcing `g` is the extra tangential deceleration the *truth* feels
relative to what SGP4's frozen B* assumed:

    g_i = a_drag_i * (rho(h; T_now + dT_i) / rho(h; T_fit) - 1) + g_free_i

Sign chain: density up -> truth decelerates more -> truth moves *ahead* ->
error (pred - truth) along-track goes negative -> `S'' = -beta g < 0` with
`g > 0`. With `dT = 0` and `g_free = 0` this is exactly the space-weather prior.

Density is a torch port of `app.astro.atmosphere.density_kg_m3`, but
parameterised by exospheric temperature instead of (F10.7, F10.7_81, Ap) so
gradients reach the learned `dT`. It reuses that module's layer table, base
altitude and reference temperature (imported, not copied), and keeps the same
top-layer extrapolation and `m >= 0.2` clamp. Parity with the numpy function is
a test, not a hope. The drag forcing evaluates it at `h_mean` clipped to
`pigat_features.RHO_ALT_CAP_KM` (1500 km), the same clip the `rho_ratio_log`
feature uses; see `drag_forcing`.

Units throughout: km, days, `n` in rad/day, `a_drag` in km/day^2.
"""
from __future__ import annotations

import math
from typing import Callable

import _common  # noqa: F401  (puts backend/ on sys.path)
import torch
import torch.nn.functional as F

from app.astro import atmosphere as _atm
from app.astro.tle import R_EARTH
from app.ml.features import J2
from app.ml.pigat_features import RHO_ALT_CAP_KM

# The query-physics columns this module reads, looked up by name so the column
# order is Track A's (pigat_features.QUERY_PHYSICS) and never hard-coded here.
REQUIRED_PHYSICS = (
    "n_rad_day", "sma_km", "inc_rad", "h_mean_km",
    "a_drag_kmday2", "drag_valid", "T_now_K", "T_fit_K",
)

DT_PRIOR_K = 150.0       # prior scale on the learned exospheric temperature offset
G_FREE_PRIOR = 0.05      # km/day^2, prior scale on the unexplained tangential forcing
COLLOCATION_RANGE = (0.05, 12.0)  # days; same span as the label ages

_LOG_2PI = math.log(2.0 * math.pi)


# ------------------------------------------------------------- density ----
def _tables(ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    alt = torch.as_tensor(_atm._ALT, dtype=ref.dtype, device=ref.device)
    logr = torch.as_tensor(_atm._LOG_RHO, dtype=ref.dtype, device=ref.device)
    return alt, logr


def log_base_density_t(alt_km: torch.Tensor) -> torch.Tensor:
    """log of `atmosphere._base_density` (reference-activity profile).

    Same three branches: constant below the table, log-linear inside it,
    top-layer scale-height extrapolation above it.
    """
    alt_tab, logr = _tables(alt_km)
    n = alt_tab.shape[0]
    x = alt_km.clamp(float(_atm._ALT[0]), float(_atm._ALT[-1]))
    idx = (torch.searchsorted(alt_tab, x.detach().contiguous(), right=True) - 1).clamp(0, n - 2)
    x0, x1 = alt_tab[idx], alt_tab[idx + 1]
    y0, y1 = logr[idx], logr[idx + 1]
    inside = y0 + (x - x0) * ((y1 - y0) / (x1 - x0))
    h_scale = float((_atm._ALT[-1] - _atm._ALT[-2]) / (_atm._LOG_RHO[-2] - _atm._LOG_RHO[-1]))
    top = logr[-1] - (alt_km - float(_atm._ALT[-1])) / h_scale
    out = torch.where(alt_km >= float(_atm._ALT[-1]), top, inside)
    return torch.where(alt_km <= float(_atm._ALT[0]), logr[0].expand_as(out), out)


def log_density_t(alt_km: torch.Tensor, t_inf_k: torch.Tensor) -> torch.Tensor:
    """log rho(h, T_inf), kg/m^3 -- the torch port of `density_kg_m3`.

    `density_kg_m3(h, f107, f107_81, ap)` equals `exp(log_density_t(h, T))` with
    `T = atmosphere._exospheric_temperature(f107, f107_81, ap)`.
    """
    m = t_inf_k / float(_atm._T_REFERENCE)
    alt_eff = _atm._H_BASE_KM + (alt_km - _atm._H_BASE_KM) / m.clamp_min(0.2)
    return torch.where(alt_km <= _atm._H_BASE_KM,
                       log_base_density_t(alt_km), log_base_density_t(alt_eff))


def density_t(alt_km: torch.Tensor, t_inf_k: torch.Tensor) -> torch.Tensor:
    return torch.exp(log_density_t(alt_km, t_inf_k))


# ------------------------------------------------- relative-motion terms ---
def ss_coefficients(sma_km: torch.Tensor, inc_rad: torch.Tensor, use_j2: bool = True,
                    j2: float = J2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Schweighart-Sedwick `c`, and the secular coefficients `kappa`, `beta`.

    `use_j2=False` is the "kep-only" ablation: c = 1, kappa = 3/2, beta = 3.
    """
    if not use_j2:
        one = torch.ones_like(sma_km)
        return one, 1.5 * one, 3.0 * one
    s = (3.0 * j2 * R_EARTH ** 2 / (8.0 * sma_km ** 2)) * (1.0 + 3.0 * torch.cos(2.0 * inc_rad))
    c = torch.sqrt(1.0 + s)
    kappa, beta = secular_coefficients(c)
    return c, kappa, beta


def secular_coefficients(c):
    """(kappa, beta) of the secular solution for a given SS `c` (tensor or float):
    S' = -kappa n R_mean, S'' = -beta g. Requires c^2 < 2 (always true: |s| ~ 1e-3)."""
    c2 = c * c
    return (5.0 * c2 - 2.0) / (2.0 * c), (5.0 * c2 - 2.0) / (2.0 - c2)


def physics_column(phys: torch.Tensor, names: list[str], name: str) -> torch.Tensor:
    """One QUERY_PHYSICS column by name ([Nq])."""
    try:
        return phys[:, list(names).index(name)]
    except ValueError:
        raise KeyError(f"query-physics column {name!r} missing from {list(names)}") from None


def drag_forcing(phys: torch.Tensor, names: list[str], dT: torch.Tensor,
                 g_free: torch.Tensor) -> torch.Tensor:
    """g_i (km/day^2): extra tangential deceleration of the truth vs SGP4's fit.

    The density ratio is taken in log space so a high-perigee object (density
    ~1e-19 at 2500 km) cannot underflow float32.

    `h_mean_km` is clipped to `[0, pigat_features.RHO_ALT_CAP_KM]` exactly as
    `WeatherTerms.density_ratio` (the `rho_ratio_log` node feature) does. This
    is load-bearing, not cosmetic: the top-layer extrapolation makes
    log(ratio) grow linearly with (h - 120 km) / m, so without the clip a GEO
    object with any valid SGP4 drag accel got g ~ 6e24 km/day^2 at
    dT = +300 K (measured, float32) -- a non-finite loss / gradient, and a
    forcing that disagrees with the ratio the network is shown as a feature.
    """
    h = physics_column(phys, names, "h_mean_km").clamp(0.0, RHO_ALT_CAP_KM)
    a = physics_column(phys, names, "a_drag_kmday2") * physics_column(phys, names, "drag_valid")
    t_now = physics_column(phys, names, "T_now_K")
    t_fit = physics_column(phys, names, "T_fit_K")
    ratio = torch.exp(log_density_t(h, t_now + dT) - log_density_t(h, t_fit))
    return a * (ratio - 1.0) + g_free


def sample_collocation(n_query: int, k: int = 4, lo: float = COLLOCATION_RANGE[0],
                       hi: float = COLLOCATION_RANGE[1], *, device=None,
                       dtype=torch.float32, generator: torch.Generator | None = None) -> torch.Tensor:
    """Collocation ages [Nq, k], log-uniform on [lo, hi] days. No labels needed."""
    u = torch.rand(n_query, k, device=device, dtype=dtype, generator=generator)
    return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def _d_dtau(y: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """Elementwise dy/dtau (each y[i,k] depends only on tau[i,k]), keeping the
    graph so the loss trains the head. A y with no tau-dependence (e.g. the
    derivative of an exactly linear mean) has derivative zero."""
    if not y.requires_grad:
        return torch.zeros_like(tau)
    (g,) = torch.autograd.grad(y.sum(), tau, create_graph=True, allow_unused=True)
    return torch.zeros_like(tau) if g is None else g


def physics_terms(
    head_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    tau_col: torch.Tensor,
    phys: torch.Tensor,
    phys_names: list[str],
    dT: torch.Tensor,
    g_free: torch.Tensor,
    *,
    lam_kep: float = 1.0,
    lam_drag: float = 1.0,
    lam_prior: float = 1.0,
    use_j2: bool = True,
    huber_delta: float = 1.0,
) -> dict:
    """All physics terms in one call, so the trainer toggles arms by lambdas.

    head_fn(tau [Nq,K]) -> (mu [Nq,K,3] km, sigma [Nq,K,3] km), e.g.
    `PigatModel.head_fn(h_q)`; it must be C^2 in tau (it is: SiLU MLP).

    Ablations: kep only with c = 1 -> `use_j2=False, lam_drag=0`; kep + J2 ->
    `use_j2=True, lam_drag=0`; full -> `lam_drag > 0`.

    Residuals (autograd w.r.t. tau, `create_graph=True` so the loss trains the
    head):
        r_kep  = dmu_S/dtau + kappa n mu_R,       scale sg(sigma_S/tau + kappa n sigma_R)
        r_drag = d2mu_S/dtau2 + beta g,            scale sg(sigma_S/tau^2)
    each divided by its stop-gradient scale and Huber-ised (delta = huber_delta).
    Priors: mean((dT/150 K)^2 + (g_free/0.05)^2), always on (weight lam_prior).

    Returns a dict of scalar tensors: total, kep, drag, prior, plus detached
    diagnostics r_kep_abs_med / r_drag_abs_med (dimensionless medians) and g
    (the forcing, [Nq], detached).
    """
    for name in REQUIRED_PHYSICS:
        if name not in phys_names:
            raise KeyError(f"query-physics column {name!r} missing from {list(phys_names)}")
    zero = phys.new_zeros(())
    prior = ((dT / DT_PRIOR_K) ** 2 + (g_free / G_FREE_PRIOR) ** 2).mean() if dT.numel() else zero
    out = {"kep": zero, "drag": zero, "prior": prior,
           "r_kep_abs_med": zero, "r_drag_abs_med": zero, "g": None}
    if (lam_kep <= 0 and lam_drag <= 0) or tau_col.numel() == 0:
        out["total"] = lam_prior * prior
        return out

    with torch.enable_grad():
        tau = tau_col.detach().clone().requires_grad_(True)
        mu, sigma = head_fn(tau)
        n = physics_column(phys, phys_names, "n_rad_day")[:, None]
        _, kappa, beta = ss_coefficients(physics_column(phys, phys_names, "sma_km"),
                                         physics_column(phys, phys_names, "inc_rad"), use_j2)
        kappa, beta = kappa[:, None], beta[:, None]
        mu_r, mu_s = mu[..., 0], mu[..., 1]
        d_s = _d_dtau(mu_s, tau)

        total = lam_prior * prior
        if lam_kep > 0:
            r_kep = d_s + kappa * n * mu_r
            scale = (sigma[..., 1] / tau + kappa * n * sigma[..., 0]).detach()
            x = r_kep / scale
            out["kep"] = F.huber_loss(x, torch.zeros_like(x), delta=huber_delta)
            out["r_kep_abs_med"] = x.detach().abs().median()
            total = total + lam_kep * out["kep"]
        if lam_drag > 0:
            d2_s = _d_dtau(d_s, tau)
            g = drag_forcing(phys, phys_names, dT, g_free)
            r_drag = d2_s + beta * g[:, None]
            scale = (sigma[..., 1] / tau ** 2).detach()
            x = r_drag / scale
            out["drag"] = F.huber_loss(x, torch.zeros_like(x), delta=huber_delta)
            out["r_drag_abs_med"] = x.detach().abs().median()
            out["g"] = g.detach()
            total = total + lam_drag * out["drag"]
    out["total"] = total
    return out


# ------------------------------------------------------------ likelihood ---
def _forward_sub(chol: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """z = L^-1 e for a lower-triangular 3x3 L, explicit (batch-friendly)."""
    l00, l10, l11 = chol[..., 0, 0], chol[..., 1, 0], chol[..., 1, 1]
    l20, l21, l22 = chol[..., 2, 0], chol[..., 2, 1], chol[..., 2, 2]
    z0 = e[..., 0] / l00
    z1 = (e[..., 1] - l10 * z0) / l11
    z2 = (e[..., 2] - l20 * z0 - l21 * z1) / l22
    return torch.stack([z0, z1, z2], dim=-1)


def mahalanobis_sq(y: torch.Tensor, mu: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    z = _forward_sub(chol, y - mu)
    return (z * z).sum(-1)


def gaussian_nll(y: torch.Tensor, mu: torch.Tensor, chol: torch.Tensor,
                 huber_delta: float | None = None) -> torch.Tensor:
    """Per-sample multivariate Gaussian NLL of y [...,3] under N(mu, L L^T).

    With `huber_delta` set, the quadratic `0.5 m^2` (m = Mahalanobis distance)
    becomes Huber in m: quadratic up to `delta`, linear beyond -- the
    "Huber-capped Mahalanobis" variant the design allows if the plain NLL is
    unstable on validation. The log-determinant is unchanged in both.
    """
    m2 = mahalanobis_sq(y, mu, chol)
    half_logdet = (torch.log(chol[..., 0, 0]) + torch.log(chol[..., 1, 1])
                   + torch.log(chol[..., 2, 2]))
    if huber_delta is None:
        quad = 0.5 * m2
    else:
        m = torch.sqrt(m2 + 1e-12)
        quad = torch.where(m <= huber_delta, 0.5 * m2, huber_delta * (m - 0.5 * huber_delta))
    return quad + half_logdet + 1.5 * _LOG_2PI
