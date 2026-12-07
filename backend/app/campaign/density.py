"""Density for drag-campaign planning: the app model, corrected by the learned model
where it was shown to be better (docs/density.md).

The learned correction is used when all of these hold: the setting is on
(`settings.density_model == "learned"`), the artifact loads, the asset flies inside
the altitudes it was trained on, and the day has real space weather (not the
defaults). Otherwise the app model (`atmosphere.density_kg_m3`) is used. Inside the
trained altitudes, that fallback reports its own *measured* error instead of the
assumed one. Every result says which it was and why.

Only the planner calls this. `atmosphere.density_kg_m3` itself is unchanged, because
PI-GAT's features were trained on it.
"""
from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone

from ..astro import atmosphere
from ..astro.drag import mean_altitude_km
from ..astro.frames import gmst_rad
from ..astro.tle import ParsedTLE
from ..core.config import settings
from ..ml.density_features import feature_rows
from ..ml.density_model import load_density_model
from ..services import spaceweather

FORECAST_TERM_PER_DAY = 0.06      # as in atmosphere.density_uncertainty_factor


def lst_ascending_node_h(tle: ParsedTLE, when: datetime) -> float:
    """Local (mean) solar time of the orbit's ascending node, hours: UT plus the node's
    longitude / 15. RAAN is taken at the TLE epoch; its drift over a campaign
    (under 1 degree a day for these orbits) moves this by minutes."""
    lon_deg = math.degrees(math.radians(tle.raan_deg) - gmst_rad(when))
    ut_h = when.hour + when.minute / 60.0 + when.second / 3600.0
    return (ut_h + lon_deg / 15.0) % 24.0


def _day(conditions: dict, fallback: datetime) -> date:
    d = conditions.get("day")
    return date.fromisoformat(d) if d else fallback.date()


def density(tle: ParsedTLE, conditions: dict, when: datetime | None = None, conn=None) -> dict:
    """Density (kg/m^3) at the asset's mean altitude for one day's space weather.

    `conditions` is a `spaceweather.conditions_for` row. Returns the density, the app
    model's value, the measured 1-sigma fractional error if known (None outside the
    trained altitudes), the source, and the reason when the learned model is not used.
    """
    alt = mean_altitude_km(tle)
    when = when or tle.epoch
    f107, c81, ap = conditions["f107"], conditions["f107_81"], conditions["ap"]
    rho_app = atmosphere.density_kg_m3(alt, f107, c81, ap)
    out = {"rho": rho_app, "rho_app": rho_app, "alt_km": alt, "source": "atmosphere_model",
           "sigma_frac": None, "log_correction": 0.0, "reason": None}
    model = load_density_model()
    if model is None:
        out["reason"] = "no density_model.json artifact"
        return out
    if not model.covers(alt):
        out["reason"] = (f"{alt:.0f} km is outside the {model.alt_lo:.0f}-{model.alt_hi:.0f} km "
                         "the learned correction was trained and tested on")
        return out
    out["sigma_frac"] = model.sigma(ap, "app")           # measured, even for the fallback
    if conditions.get("data_type") == "DEFAULT":
        out["reason"] = "no space weather cached; the defaults are not a real day"
        return out
    if str(settings.density_model).lower() != "learned":
        out["reason"] = f"settings.density_model is {settings.density_model!r}"
        return out

    day = _day(conditions, when)
    prev = [spaceweather.conditions_for(day - timedelta(days=k), conn) or conditions for k in (1, 2)]
    noon = datetime.combine(day, time(12), tzinfo=timezone.utc)
    doy = (noon - datetime(day.year, 1, 1, tzinfo=timezone.utc)).total_seconds() / 86400.0
    X = feature_rows(alt, doy, lst_ascending_node_h(tle, noon), f107, prev[0]["f107"], c81,
                     ap, prev[0]["ap"], prev[1]["ap"])
    corr = float(model.predict(X)[0])
    out.update(rho=rho_app * math.exp(corr), source="learned_correction", log_correction=corr,
               sigma_frac=model.sigma(ap, "learned"))
    return out


def uncertainty_factor(tle: ParsedTLE, conditions: dict, forecast_lead_days: float,
                       when: datetime | None = None, conn=None) -> float:
    """Fractional 1-sigma density error for the displacement budget: the measured error
    of whichever density is in use, plus the forecast-lead term. Falls back to
    `atmosphere.density_uncertainty_factor` where nothing was measured."""
    d = density(tle, conditions, when, conn)
    if d["sigma_frac"] is None:
        return atmosphere.density_uncertainty_factor(d["alt_km"], forecast_lead_days)
    return float(math.hypot(d["sigma_frac"], FORECAST_TERM_PER_DAY * max(forecast_lead_days, 0.0)))
