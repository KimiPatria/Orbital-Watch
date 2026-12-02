"""Physics-loss correctness: the density port, the secular relative-motion
solution the residuals encode, the drag sign chain, and the likelihood.

The relative-motion checks integrate the *full* linear equations (CW, and the
Schweighart-Sedwick form) by RK4 from random initial conditions and then
orbit-average numerically, so they test the closed-form secular solution the
loss assumes instead of restating it.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import physics_loss as pl
from app.astro import atmosphere as atm



@pytest.fixture(autouse=True)
def _float64():
    """float64 for this module only (residual checks go to ~1e-12)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


# ------------------------------------------------------------- density ----
def _weather_grid():
    for f107 in (65.0, 90.0, 140.0, 200.0, 280.0):
        for f81 in (68.0, 120.0, 180.0, 250.0):
            for ap in (0.0, 4.0, 15.0, 48.0, 207.0):
                yield f107, f81, ap


def test_density_port_matches_numpy():
    h = np.concatenate([np.linspace(100.0, 2500.0, 2401), atm._ALT, [119.999, 120.0, 120.001]])
    worst = 0.0
    temps = []
    for f107, f81, ap in _weather_grid():
        t_inf = atm._exospheric_temperature(f107, f81, ap)
        temps.append(t_inf)
        ref = np.array([atm.density_kg_m3(x, f107, f81, ap) for x in h])
        got = pl.density_t(torch.tensor(h), torch.full((len(h),), t_inf)).numpy()
        worst = max(worst, float(np.max(np.abs(got / ref - 1.0))))
    assert 550.0 < min(temps) and max(temps) < 1800.0  # the realistic T range was covered
    assert worst < 1e-6, worst


def test_density_hotter_is_denser_above_base_and_grad_reaches_T():
    h = torch.tensor([200.0, 450.0, 800.0, 1500.0])
    t = torch.full((4,), 900.0, requires_grad=True)
    pl.log_density_t(h, t).sum().backward()
    assert torch.all(t.grad > 0)
    # Below the thermosphere base the profile is activity-independent.
    t2 = torch.tensor([600.0, 1400.0])
    lo = pl.log_density_t(torch.tensor([110.0, 110.0]), t2)
    assert lo[0] == lo[1]


# -------------------------------------------- secular relative motion ----
def _rk4_ss(n, c, f_s, x0, t_end, steps):
    """Integrate R'' = 2nc S' + (5c^2-2) n^2 R,  S'' = -2nc R' + f_s."""
    k2 = (5.0 * c * c - 2.0) * n * n

    def deriv(s):
        x, y, xd, yd = s
        return np.array([xd, yd, 2.0 * n * c * yd + k2 * x, -2.0 * n * c * xd + f_s])

    dt = t_end / steps
    out = np.empty((steps + 1, 4))
    s = np.asarray(x0, float)
    out[0] = s
    for i in range(steps):
        a = deriv(s)
        b = deriv(s + 0.5 * dt * a)
        cc = deriv(s + 0.5 * dt * b)
        d = deriv(s + dt * cc)
        s = s + dt / 6.0 * (a + 2 * b + 2 * cc + d)
        out[i + 1] = s
    return out, dt


def _orbit_average(x, per):
    """Trapezoid mean over a centred window of exactly `per` samples-intervals."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    h = per // 2
    i = np.arange(h, len(x) - h)
    s = cs[i + h + 1] - cs[i - h]
    return i, (s - 0.5 * (x[i - h] + x[i + h])) / per


def _secular_residuals(c, f_s, seed):
    rng = np.random.default_rng(seed)
    n = 2.0 * math.pi * 15.2                         # rad/day, ~470 km LEO
    omega = n * math.sqrt(2.0 - c * c)
    per = 400                                        # samples per oscillation period
    periods = 16
    x0 = [rng.normal(0, 0.5), rng.normal(0, 2.0), rng.normal(0, 5.0), rng.normal(0, 5.0)]
    traj, dt = _rk4_ss(n, c, f_s, x0, periods * 2.0 * math.pi / omega, periods * per)
    i, r_bar = _orbit_average(traj[:, 0], per)
    _, s_bar = _orbit_average(traj[:, 1], per)
    # Central differences with a one-period stride: exact for the secular
    # (linear R, quadratic S) part, and the averaging removed the rest.
    j = np.arange(per, len(i) - per)
    ds = (s_bar[j + per] - s_bar[j - per]) / (2 * per * dt)
    d2s = (s_bar[j + per] - 2 * s_bar[j] + s_bar[j - per]) / (per * dt) ** 2
    return n, r_bar[j], ds, d2s


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cw_orbit_average_satisfies_secular_solution(seed):
    f = 0.08                                         # km/day^2, constant tangential
    n, r_bar, ds, d2s = _secular_residuals(1.0, f, seed)
    kep = np.max(np.abs(ds + 1.5 * n * r_bar)) / np.max(np.abs(ds))
    drag = np.max(np.abs(d2s + 3.0 * f)) / (3.0 * f)
    assert kep < 1e-6, kep
    assert drag < 1e-5, drag


def test_ss_orbit_average_uses_kappa_and_beta_of_c():
    c, f = 1.1, 0.08                                 # exaggerated J2 so the c-terms are visible
    kappa, beta = pl.secular_coefficients(c)
    n, r_bar, ds, d2s = _secular_residuals(c, f, 7)
    scale = np.max(np.abs(ds))
    assert np.max(np.abs(ds + kappa * n * r_bar)) / scale < 1e-6
    assert np.max(np.abs(d2s + beta * f)) / (beta * f) < 1e-5
    # ...and the c = 1 coefficients are measurably wrong there.
    assert np.max(np.abs(ds + 1.5 * n * r_bar)) / scale > 0.05
    assert abs(np.median(d2s) + 3.0 * f) / (3.0 * f) > 0.5


def test_ss_kappa_tends_to_three_halves_as_j2_vanishes():
    a = torch.tensor([6778.0, 7200.0, 42164.0])
    i = torch.tensor([0.0, 0.9, 1.7])
    for j2 in (1e-6, 1e-9, 1e-12):
        _, kappa, beta = pl.ss_coefficients(a, i, use_j2=True, j2=j2)
        assert torch.all(torch.abs(kappa - 1.5) < 10 * j2)
        assert torch.all(torch.abs(beta - 3.0) < 50 * j2)
    c, kappa, beta = pl.ss_coefficients(a, i, use_j2=False)
    assert torch.all(c == 1) and torch.all(kappa == 1.5) and torch.all(beta == 3.0)
    # Real J2 at LEO: a ~1e-3 relative effect, as the design doc expects.
    _, kappa, _ = pl.ss_coefficients(torch.tensor([6778.0]), torch.tensor([0.0]))
    assert 1e-4 < float(kappa - 1.5) < 1e-2


# ----------------------------------------------------------- sign chain ---
NAMES = ["regime", "T_fit_K", "ecc", "n_rad_day", "h_mean_km", "inc_rad",
         "a_drag_kmday2", "sma_km", "drag_valid", "T_now_K"]   # shuffled on purpose


def _phys(rows):
    return torch.tensor([[r[k] for k in NAMES] for r in rows])


def _leo(t_now, t_fit, a_drag=0.4, valid=1.0):
    return {"regime": 0.0, "T_fit_K": t_fit, "ecc": 1e-3, "n_rad_day": 2 * math.pi * 15.3,
            "h_mean_km": 450.0, "inc_rad": 0.9, "a_drag_kmday2": a_drag, "sma_km": 6828.0,
            "drag_valid": valid, "T_now_K": t_now}


def test_sign_chain_density_up_gives_negative_along_track_curvature():
    phys = _phys([_leo(1000.0, 900.0)])
    g = pl.drag_forcing(phys, NAMES, torch.zeros(1), torch.zeros(1))
    assert float(g) > 0                              # hotter -> denser -> extra deceleration
    # Truth decelerates by g relative to the prediction; error = pred - truth.
    n = float(phys[0, NAMES.index("n_rad_day")])
    _, _, _, d2s_truth = _secular_residuals(1.0, -float(g), 3)
    assert np.median(-d2s_truth) < 0                 # error S'' < 0
    assert abs(np.median(-d2s_truth) + 3.0 * float(g)) < 1e-4 * float(g)
    # The loss is minimised at mu_S'' = -beta g < 0, not at +beta g.
    _, _, beta = pl.ss_coefficients(phys[:, NAMES.index("sma_km")], phys[:, NAMES.index("inc_rad")])
    losses = {}
    for sign in (-1.0, 1.0):
        def head(tau, sign=sign):
            s = 0.5 * sign * beta[:, None] * g[:, None] * tau ** 2
            mu = torch.stack([torch.zeros_like(tau), s, torch.zeros_like(tau)], -1)
            return mu, torch.ones_like(mu)
        out = pl.physics_terms(head, torch.tensor([[0.5, 2.0, 5.0]]), phys, NAMES,
                               torch.zeros(1), torch.zeros(1), lam_kep=0.0, lam_drag=1.0)
        losses[sign] = float(out["drag"].detach())
    assert losses[-1.0] < 1e-20 < losses[1.0]
    assert n > 0


def test_drag_forcing_uses_the_feature_altitude_cap():
    """g must use the same clipped density ratio as the rho_ratio_log feature
    (WeatherTerms.density_ratio), and stay finite/bounded at MEO/GEO. Before
    the clip a GEO object with a valid drag accel gave g ~ 6e24 km/day^2."""
    from app.ml.pigat_features import RHO_ALT_CAP_KM, WeatherTerms

    w = WeatherTerms(day=0, f107=210.0, f107_trail81=160.0, ap=40.0, ap_prior=8.0,
                     f107_fit=150.0, f107_trail81_fit=150.0, ap_fit=10.0,
                     t_now_k=atm._exospheric_temperature(210.0, 160.0, 40.0),
                     t_fit_k=atm._exospheric_temperature(150.0, 150.0, 10.0),
                     defaulted=False, trail_days=81)
    h = np.array([90.0, 300.0, 800.0, 1400.0, RHO_ALT_CAP_KM, 2500.0, 20200.0, 35786.0])
    rows = [dict(_leo(w.t_now_k, w.t_fit_k, a_drag=1.0), h_mean_km=float(x)) for x in h]
    g = pl.drag_forcing(_phys(rows), NAMES, torch.zeros(len(h)), torch.zeros(len(h)))
    np.testing.assert_allclose(g.numpy() + 1.0, w.density_ratio(h), rtol=1e-12)
    assert g[-1] == g[-3] == g[-4]                   # constant above the cap
    rows32 = [dict(r, h_mean_km=35786.0) for r in rows[:1]]
    g32 = pl.drag_forcing(_phys(rows32).float(), NAMES, torch.full((1,), 300.0),
                          torch.zeros(1))
    assert torch.isfinite(g32).all() and float(g32) < 100.0


def test_no_drag_signal_without_a_drag_or_validity():
    phys = _phys([_leo(1200.0, 800.0, a_drag=0.0), _leo(1200.0, 800.0, valid=0.0)])
    g = pl.drag_forcing(phys, NAMES, torch.zeros(2), torch.zeros(2))
    assert torch.all(g == 0)


# ------------------------------------------------- residual behaviour -----
def _secular_head(phys, g, r0, s0, sigma, violate=False):
    """mu(tau) on the secular solution: R = R0 + R1 tau, S = S0 - kappa n INT R."""
    c, kappa, beta = pl.ss_coefficients(phys[:, NAMES.index("sma_km")],
                                        phys[:, NAMES.index("inc_rad")])
    n = phys[:, NAMES.index("n_rad_day")]
    r1 = 2.0 * c * g / ((2.0 - c * c) * n)

    def head(tau):
        rr = r0[:, None] + r1[:, None] * tau
        ss = s0[:, None] - kappa[:, None] * n[:, None] * (r0[:, None] * tau
                                                          + 0.5 * r1[:, None] * tau ** 2)
        if violate:
            ss = s0[:, None] + kappa[:, None] * n[:, None] * r0[:, None] * tau
        mu = torch.stack([rr, ss, torch.zeros_like(tau)], -1)
        return mu, sigma.expand(mu.shape)
    return head


def test_secular_mean_has_zero_residual_and_violation_is_large():
    phys = _phys([_leo(1000.0, 900.0), _leo(850.0, 950.0, a_drag=1.1), _leo(900, 900, 0.0)])
    dT = torch.tensor([40.0, -25.0, 0.0])
    g_free = torch.tensor([0.01, 0.0, -0.02])
    g = pl.drag_forcing(phys, NAMES, dT, g_free)
    r0, s0 = torch.tensor([0.8, -0.4, 0.2]), torch.tensor([1.0, -3.0, 0.0])
    sigma = torch.tensor([0.5, 5.0, 0.3])
    tau = pl.sample_collocation(3, 4, generator=torch.Generator().manual_seed(0),
                                dtype=torch.float64)
    good = pl.physics_terms(_secular_head(phys, g, r0, s0, sigma), tau, phys, NAMES,
                            dT, g_free, lam_kep=1.0, lam_drag=1.0, lam_prior=0.0)
    bad = pl.physics_terms(_secular_head(phys, g, r0, s0, sigma, violate=True), tau, phys,
                           NAMES, dT, g_free, lam_kep=1.0, lam_drag=1.0, lam_prior=0.0)
    assert good["r_kep_abs_med"].item() < 1e-9
    assert good["r_drag_abs_med"].item() < 1e-9
    assert good["total"].item() < 1e-18
    assert bad["r_kep_abs_med"].item() > 1.0
    assert bad["kep"].item() > 0.5 and bad["drag"].item() > 0.01


def test_lambdas_toggle_terms_and_gradients_reach_drag_latent():
    phys = _phys([_leo(1000.0, 900.0)] * 2)
    dT = torch.tensor([10.0, -10.0], requires_grad=True)
    g_free = torch.zeros(2, requires_grad=True)
    w = torch.tensor(0.3, requires_grad=True)

    def head(tau):
        mu = torch.stack([w * tau, w * tau ** 2, torch.zeros_like(tau)], -1)
        return mu, torch.ones_like(mu)
    tau = torch.tensor([[0.3, 3.0], [1.0, 9.0]])
    kep_only = pl.physics_terms(head, tau, phys, NAMES, dT, g_free, lam_kep=1.0,
                                lam_drag=0.0, use_j2=False)
    assert kep_only["drag"].item() == 0.0 and kep_only["g"] is None
    full = pl.physics_terms(head, tau, phys, NAMES, dT, g_free, lam_kep=1.0, lam_drag=1.0)
    full["total"].backward()
    assert dT.grad is not None and torch.all(dT.grad != 0)
    assert w.grad is not None and float(w.grad) != 0
    with pytest.raises(KeyError):
        pl.physics_terms(head, tau, phys[:, :5], NAMES[:5], dT, g_free)


# ------------------------------------------------------------ likelihood --
def test_gaussian_nll_matches_torch_mvn_and_huber_variant():
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(64, 3, 3, generator=gen)
    cov = a @ a.transpose(-1, -2) + 0.1 * torch.eye(3)
    chol = torch.linalg.cholesky(cov)
    mu = torch.randn(64, 3, generator=gen)
    y = mu + 3.0 * torch.randn(64, 3, generator=gen)
    ref = -torch.distributions.MultivariateNormal(mu, scale_tril=chol).log_prob(y)
    got = pl.gaussian_nll(y, mu, chol)
    assert torch.max(torch.abs(got - ref)) < 1e-10
    hub = pl.gaussian_nll(y, mu, chol, huber_delta=3.0)
    m = torch.sqrt(pl.mahalanobis_sq(y, mu, chol))
    assert torch.allclose(hub[m <= 3.0], got[m <= 3.0])
    assert torch.all(hub[m > 3.0] < got[m > 3.0])
