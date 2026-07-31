"""Thermospheric density as a function of altitude and space weather.

**Why not NRLMSISE-00.** The full empirical model is ~1500 lines of
coefficient tables, needs local solar time and geodetic latitude, and buys
accuracy this pipeline cannot use: the surrounding numbers are already
order-of-magnitude (public TLEs carry no covariance, the uncertainty model
is fitted to TLE-vs-TLE differences, and the solar-flux *forecast* driving
any multi-day plan is itself good only to tens of percent). A layered
exponential whose scale height responds to solar and geomagnetic activity
reproduces the profile to well inside that error budget, in numpy, with no
new dependency. The residual model error is not swept under the rug —
`density_uncertainty_factor` returns it and the campaign planner folds it
into the displacement error bars that gate certification.

**How activity enters.** Not as a multiplier on density. Solar EUV and
geomagnetic heating raise the exhaust temperature of the thermosphere,
which *inflates* it — the density profile stretches upward rather than
scaling uniformly. So the correction is applied in altitude:

    rho(h, F10.7, Ap) = rho_ref( h_base + (h - h_base) / m )
    m = T_inf(F10.7, Ap) / T_inf(reference)

with `h_base` the base of the thermosphere, where density is nearly
activity-independent. This costs the same as a multiplier and gets the
*asymmetry* right for free: at 400 km the model gives ~3.5x the reference
density at solar maximum but ~1/8 at solar minimum, matching the observed
lopsidedness that a symmetric exponential-in-flux correction cannot
reproduce.

**Calibration check.** SGP4's B* for the archived ISS TLE (416 km,
December 2019, F10.7 ~ 70) implies a drag acceleration of 8.94e-8 m/s^2,
which for Cd*A/m ~ 0.0079 m^2/kg back-solves to rho = 3.9e-13 kg/m^3. This
model returns 4.1e-13 there — agreement to under 10% against an anchor
derived from real tracking data, not from another model.
"""
from __future__ import annotations

import math

import numpy as np

# Reference profile at moderate solar activity (F10.7 = 140, Ap = 9):
# altitude (km), mass density (kg/m^3). Log-linear interpolation between
# rows is exactly an exponential atmosphere with that layer's scale height.
_LAYERS: list[tuple[float, float]] = [
    (100.0, 5.60e-07),
    (120.0, 2.20e-08),
    (150.0, 2.00e-09),
    (180.0, 5.30e-10),
    (200.0, 2.70e-10),
    (250.0, 6.50e-11),
    (300.0, 2.20e-11),
    (350.0, 8.30e-12),
    (400.0, 3.30e-12),
    (450.0, 1.40e-12),
    (500.0, 6.20e-13),
    (550.0, 2.90e-13),
    (600.0, 1.40e-13),
    (700.0, 3.80e-14),
    (800.0, 1.20e-14),
    (900.0, 5.20e-15),
    (1000.0, 2.60e-15),
]

_ALT = np.array([h for h, _ in _LAYERS])
_LOG_RHO = np.array([math.log(r) for _, r in _LAYERS])

REFERENCE_F107 = 140.0
REFERENCE_AP = 9.0

# Base of the thermosphere: below this, density barely responds to solar
# activity, so the inflation is anchored here.
_H_BASE_KM = 120.0


def _exospheric_temperature(f107: float, f107_81: float, ap: float) -> float:
    """Exospheric temperature (K), Jacchia-style.

    The 81-day mean sets the cycle-scale level; the daily value adds the
    27-day solar-rotation ripple. Geomagnetic heating saturates, so a
    moderate storm buys most of the effect a severe one does.
    """
    t = 379.0 + 3.24 * f107_81 + 1.30 * (f107 - f107_81)
    t += 1.0 * ap + 100.0 * (1.0 - math.exp(-0.08 * max(ap, 0.0)))
    return t


_T_REFERENCE = _exospheric_temperature(REFERENCE_F107, REFERENCE_F107, REFERENCE_AP)


def _base_density(alt_km: float) -> float:
    """Reference-activity density (kg/m^3) by log-linear interpolation."""
    if alt_km <= _ALT[0]:
        # Below the table nothing survives long enough to be screened, but
        # stay monotone rather than returning something non-physical.
        return float(math.exp(_LOG_RHO[0]))
    if alt_km >= _ALT[-1]:
        # Extrapolate on the top layer's scale height rather than clamping,
        # so the model stays smooth for high-perigee objects.
        h_scale = (_ALT[-1] - _ALT[-2]) / (_LOG_RHO[-2] - _LOG_RHO[-1])
        return float(math.exp(_LOG_RHO[-1] - (alt_km - _ALT[-1]) / h_scale))
    return float(math.exp(np.interp(alt_km, _ALT, _LOG_RHO)))


def density_kg_m3(
    alt_km: float,
    f107: float = REFERENCE_F107,
    f107_81: float | None = None,
    ap: float = REFERENCE_AP,
) -> float:
    """Thermospheric mass density (kg/m^3).

    f107     — daily 10.7 cm solar flux (sfu)
    f107_81  — 81-day centered mean (defaults to the daily value)
    ap       — daily average planetary geomagnetic index
    """
    if f107_81 is None:
        f107_81 = f107
    if alt_km <= _H_BASE_KM:
        return _base_density(alt_km)
    m = _exospheric_temperature(f107, f107_81, ap) / _T_REFERENCE
    # Hotter thermosphere -> inflated -> the density found at h under
    # reference conditions is now found higher up.
    alt_eff = _H_BASE_KM + (alt_km - _H_BASE_KM) / max(m, 0.2)
    return _base_density(alt_eff)


def scale_height_km(
    alt_km: float,
    f107: float = REFERENCE_F107,
    f107_81: float | None = None,
    ap: float = REFERENCE_AP,
) -> float:
    """Local density scale height H = -rho / (d rho/dh), in km.

    The campaign planner uses this as the yardstick for its own validity:
    the drag model treats nominal drag acceleration as constant, which
    stops being true once a campaign has moved the orbit by an appreciable
    fraction of H.
    """
    dh = 1.0
    lo = density_kg_m3(alt_km - dh, f107, f107_81, ap)
    hi = density_kg_m3(alt_km + dh, f107, f107_81, ap)
    slope = (math.log(hi) - math.log(lo)) / (2.0 * dh)
    if slope >= -1e-9:
        return 100.0
    return float(-1.0 / slope)


def density_uncertainty_factor(alt_km: float, forecast_lead_days: float = 0.0) -> float:
    """Fractional 1-sigma error on the modeled density.

    Two terms. The static one is this model's error against a full
    empirical model — ~25% in the well-tabulated 300-600 km band, worse
    above and below where the layer spacing is coarser. The second grows
    with forecast lead: a plan days out runs on *predicted* flux and cannot
    anticipate a geomagnetic storm at all.
    """
    if 300.0 <= alt_km <= 600.0:
        static = 0.25
    elif alt_km < 300.0:
        static = 0.35
    else:
        static = 0.40
    return float(math.hypot(static, 0.06 * max(forecast_lead_days, 0.0)))


def drag_acceleration(
    alt_km: float,
    speed_m_s: float,
    cd_area_over_mass: float,
    f107: float = REFERENCE_F107,
    f107_81: float | None = None,
    ap: float = REFERENCE_AP,
) -> float:
    """Drag deceleration magnitude (m/s^2): a = 1/2 * rho * (Cd*A/m) * v^2."""
    rho = density_kg_m3(alt_km, f107, f107_81, ap)
    return 0.5 * rho * cd_area_over_mass * speed_m_s * speed_m_s
