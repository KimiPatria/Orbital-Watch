"""Differential-drag avoidance campaign planner.

Given a flagged conjunction against a propulsion-less asset with known
vehicle properties, search for a drag-area schedule that pushes the
recomputed collision probability back below the alert gate — and refuse,
explicitly, when no such schedule exists.

How it reuses the screening chain
---------------------------------
It does not reimplement anything. A candidate schedule becomes a phase
shifted `ParsedTLE` (`astro.drag.apply_schedule`), and that goes straight
into `screening._refine_window` and `screening._build_event`, imported
unmodified. The campaign is a new *trajectory input* to the same
refine -> uncertainty -> Pc code path, exactly as historical replay is a new
*ingestion source* to it. No Pc math is copied here; if it were, the two
could drift apart, which is the whole thing this seam prevents.

The campaign's own uncertainty enters through `_CampaignUncertainty`, which
decorates the frozen uncertainty model rather than replacing it: the
asset's along-track sigma gains the campaign's prediction error in
quadrature, and `_build_event` computes the covariance and Pc from that
without knowing anything happened.

Why an exhaustive grid search
-----------------------------
The space is tiny — at most `campaign_max_segments` segments over a few
days, each at one of three drag settings, so at most 81 schedules per start
time. An exhaustive search is fast enough, always returns the same answer
for the same inputs, and can be explained line by line. An optimiser would
be harder to defend and no better here.

Note that more displacement is *not* automatically better: a pure
along-track shift changes the miss distance by an amount that depends
entirely on the encounter geometry, and for a near-co-orbital pass it may
barely change it at all. That is precisely why every candidate is scored by
running it through the real screening chain rather than by assuming
displacement translates into safety.

Certification
-------------
Evaluated at both `+k*sigma` and `-k*sigma` of the predicted displacement,
because over-shooting past the object is a failure mode too. A plan is
certified only if all of these hold (see `_certification_failure`):

1. the displacement exceeds its own `k*sigma` error bar — a 2 km shift with
   a 3 km uncertainty has achieved nothing;
2. the displacement exceeds the pair's combined *along-track position
   uncertainty*, or the asset is only being slid around inside its own error
   ellipse;
3. the recomputed Pc and miss clear the alert gate in the worst case;
4. Pc is not *worse* than doing nothing — adding the campaign's own
   uncertainty widens the covariance, and in the near-deterministic tail a
   wider covariance raises collision probability.

Plus a domain check: the campaign must stay inside the linearised drag
model's validity, i.e. not move the orbit by more than one density scale
height (`_validity_error`).

"No feasible plan" is a first-class result with a reason attached, not an
error — and for this feature it is the common one.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import product
from typing import Callable

import numpy as np

from ..astro import atmosphere
from ..astro.drag import (
    RADIAL_NEGLECT_FRACTION, DragAuthority, DragSchedule, DragSegment,
    apply_schedule, mean_altitude_km, measure_sgp4_drag_accel, orbital_speed_m_s,
)
from ..astro.propagate import propagate_one, time_grid
from ..astro.tle import ParsedTLE, parse_tle
from ..core import events
from ..core.config import settings
from ..core.db import get_conn, tx
from ..ml.uncertainty import UncertaintyModel
from . import density as campaign_density
# Same code path as live screening and replay — imported, not copied, so a
# planned trajectory is scored by exactly the physics that flagged the event.
from ..services.screening import _build_event, _refine_window
from ..services import spaceweather
from . import vehicles
from .contract import (
    MAX_SEGMENTS, MIN_SEGMENT_S, UplinkPlan, UplinkSegment,
)

ProgressCb = Callable[[str], None]

DATA_SOURCE = "campaign_plan"

# Half-width of the coarse scan used to relocate TCA after the asset has
# been displaced. A large along-track shift moves the closest approach in
# time as well as in space, by roughly displacement / relative speed —
# seconds for a crossing pass, but potentially minutes for a slow,
# near-co-orbital one. Wide enough to hold both.
TCA_SEARCH_HALF_S = 15 * 60.0
TCA_SEARCH_STEP_S = 5.0

_run_lock = threading.Lock()


def is_running() -> bool:
    return _run_lock.locked()


# ------------------------------------------------------- uncertainty ---

class _CampaignUncertainty:
    """Decorates the frozen uncertainty model with the campaign's own
    prediction error.

    The trained model already supplies each object's TLE-age position
    uncertainty. A planned trajectory carries an *additional*, independent
    error — the displacement might not be delivered as predicted — and it
    lands entirely along-track, because that is the only axis differential
    drag moves. So it is added in quadrature to the asset's S component and
    nothing else.

    Presented with the same interface `_build_event` already expects — both
    the point sigma and the calibrated band — so the screening code stays
    untouched.
    """

    def __init__(self, base: UncertaintyModel, asset_norad: int, sigma_along_km: float):
        self._base = base
        self._asset_norad = asset_norad
        self._sigma_along_km = max(sigma_along_km, 0.0)

    def _inflate(self, sigma: np.ndarray, norad_id: int) -> np.ndarray:
        sigma = np.array(sigma, dtype=float)
        if norad_id == self._asset_norad and self._sigma_along_km > 0:
            sigma[1] = math.hypot(sigma[1], self._sigma_along_km)
        return sigma

    def sigma_for_tle(self, tle: ParsedTLE, at) -> np.ndarray:
        return self._inflate(self._base.sigma_for_tle(tle, at), tle.norad_id)

    def _inflate_cov(self, cov, norad_id: int) -> np.ndarray:
        """The same inflation on a full RSW covariance (km^2): the campaign
        error is independent of the TLE error and lies on S alone, so it adds
        sigma_along^2 to the S-S entry and leaves every correlation term as the
        model gave it. Matches `_inflate` on the diagonal exactly."""
        cov = np.array(cov, dtype=float)
        if norad_id == self._asset_norad and self._sigma_along_km > 0:
            cov[1, 1] += self._sigma_along_km ** 2
        return cov

    def sigma_band_for_tle(self, tle: ParsedTLE, at) -> dict:
        """The same inflation applied at every end of the calibrated band.

        The campaign's displacement error is independent of the TLE-age error,
        so it adds in quadrature at each level rather than being folded in once
        at the nominal and left out of the band's ends — which would make the
        band narrower than the thing it is supposed to bracket.

        Everything else the model put in the band is passed through, so the
        planner scores a schedule with exactly the uncertainty screening uses
        for the same event. For PI-GAT that is the full correlated covariance
        at each end (`cov_<end>`, inflated on S like the sigmas) and, when the
        mean correction is on, `mean_rsw_km`. Before 2026-12-02 the band was
        rebuilt from the sigma vectors alone: the planner's Pc was a diagonal
        approximation that differed from the screening row by 0.1x to 4e3x,
        and with the mean correction on, its sigmas came from the "corrected"
        conformal set without the shift that set assumes. A v2 band has no
        `cov_*` or mean, so for v2 nothing changes.
        """
        band = self._base.sigma_band_for_tle(tle, at)
        out = dict(band)
        out["spread"] = band.get("spread", False)
        for end in ("lo", "nominal", "hi"):
            if end in band:
                out[end] = self._inflate(band[end], tle.norad_id)
            cov = band.get(f"cov_{end}")
            if cov is not None:
                out[f"cov_{end}"] = self._inflate_cov(cov, tle.norad_id)
        return out

    @property
    def provenance(self) -> dict:
        return {
            **self._base.provenance,
            "campaign_sigma_along_km": self._sigma_along_km,
            "data_source": DATA_SOURCE,
            "note": (
                "asset along-track sigma inflated by the campaign's own "
                "displacement uncertainty; the underlying model is unchanged "
                "and was not retrained"
            ),
        }


@dataclass(frozen=True)
class UncertaintyBudget:
    """Fractional 1-sigma error on predicted displacement, itemised."""

    density: float
    execution: float
    model_disagreement: float
    altitude_feedback: float

    @property
    def total(self) -> float:
        return math.sqrt(
            self.density**2 + self.execution**2
            + self.model_disagreement**2 + self.altitude_feedback**2
        )

    def to_dict(self) -> dict:
        return {
            "density_model": self.density,
            "execution": self.execution,
            "sgp4_vs_physical_disagreement": self.model_disagreement,
            "altitude_feedback": self.altitude_feedback,
            "total_fractional": self.total,
        }


# ------------------------------------------------------------ helpers ---

def _as_utc(raw: str) -> datetime:
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _get_tle(conn, norad_id: int) -> ParsedTLE | None:
    row = conn.execute("SELECT * FROM tle_current WHERE norad_id=?", (norad_id,)).fetchone()
    if row is None:
        return None
    try:
        return parse_tle(row["line1"], row["line2"], row["name"] or "")
    except Exception:
        return None


def _locate_tca(asset: ParsedTLE, cand: ParsedTLE, around: datetime) -> datetime | None:
    """Find the pair's closest approach near `around`, coarse then refined.

    Needed because displacing the asset moves the encounter in time as well
    as in space. Delegates the sub-second fit to the screening chain's own
    `_refine_window`.
    """
    start = around - timedelta(seconds=TCA_SEARCH_HALF_S)
    jd, fr, dts = time_grid(start, 2 * TCA_SEARCH_HALF_S, TCA_SEARCH_STEP_S)
    e1, r1, _ = propagate_one(asset.satrec, jd, fr)
    e2, r2, _ = propagate_one(cand.satrec, jd, fr)
    ok = (e1 == 0) & (e2 == 0)
    if not ok.any():
        return None
    d = np.linalg.norm(r2 - r1, axis=1)
    d[~ok] = np.inf
    i = int(np.argmin(d))
    if not np.isfinite(d[i]):
        return None
    refined = _refine_window(asset, cand, dts[i])
    return refined[0] if refined else None


def measure_authority(tle: ParsedTLE, vehicle: vehicles.VehicleProperties,
                      conditions: dict) -> DragAuthority:
    """Drag authority for one object: the SGP4 B* measurement as primary,
    the physical density model as an independent cross-check.

    B* is fitted to the object's *observed* decay, so the acceleration it
    produces is calibrated to reality even though B* itself is not a
    physical ballistic coefficient. When B* is unusable (zero or negative,
    which happens on bad fits and high orbits) the physical model takes
    over and the provenance says so.
    """
    speed = orbital_speed_m_s(tle)
    # the learned correction where valid (campaign/density.py, docs/density.md)
    rho = campaign_density.density(tle, conditions)["rho"]
    physical = 0.5 * rho * vehicle.cd_area_over_mass_nominal * speed * speed
    measured = measure_sgp4_drag_accel(tle)
    if measured is None:
        return DragAuthority(
            accel_nominal_m_s2=physical, source="atmosphere_model",
            sgp4_accel_m_s2=None, physical_accel_m_s2=physical, fit_residual=0.0,
            note=(f"B* is {tle.bstar:.3e} — no usable drag signal in the TLE, so "
                  "authority falls back to the density model and Cd*A/m from the "
                  "assumed vehicle properties"),
        )
    accel, residual = measured
    return DragAuthority(
        accel_nominal_m_s2=accel, source="sgp4_bstar",
        sgp4_accel_m_s2=accel, physical_accel_m_s2=physical, fit_residual=residual,
        note=("measured by finite difference in B* through SGP4 itself, so it is "
              "anchored to this object's observed decay rather than to a density model"),
    )


def _budget(tle: ParsedTLE, authority: DragAuthority, schedule: DragSchedule,
            span_s: float, forecast_lead_days: float, conditions: dict) -> UncertaintyBudget:
    alt = mean_altitude_km(tle)
    n_rad_s = tle.mean_motion_rev_day * 2.0 * math.pi / 86400.0
    dh_km = abs(schedule.altitude_change_m(span_s, authority.accel_nominal_m_s2,
                                           n_rad_s)) / 1000.0
    h_km = atmosphere.scale_height_km(alt, conditions["f107"], conditions["f107_81"],
                                      conditions["ap"])
    return UncertaintyBudget(
        density=campaign_density.uncertainty_factor(tle, conditions, forecast_lead_days),
        execution=settings.campaign_sigma_execution,
        model_disagreement=authority.model_disagreement or 0.0,
        # The campaign lowers its own orbit, which raises the density it
        # flies through, which the constant-acceleration model does not
        # follow. Charged as a fraction of a scale height.
        altitude_feedback=min(dh_km / h_km, 2.0),
    )


def _validity_error(tle: ParsedTLE, authority: DragAuthority, schedule: DragSchedule,
                    span_s: float, conditions: dict) -> str | None:
    """Reject campaigns that leave the linearised drag model's domain."""
    alt = mean_altitude_km(tle)
    n_rad_s = tle.mean_motion_rev_day * 2.0 * math.pi / 86400.0
    dh_km = abs(schedule.altitude_change_m(span_s, authority.accel_nominal_m_s2,
                                           n_rad_s)) / 1000.0
    h_km = atmosphere.scale_height_km(alt, conditions["f107"], conditions["f107_81"],
                                      conditions["ap"])
    if dh_km > h_km:
        return (
            f"the schedule would change the orbit by {dh_km:.1f} km, more than one "
            f"density scale height ({h_km:.1f} km) at {alt:.0f} km. The constant "
            "drag-acceleration model this planner is built on is no longer valid "
            "there, so the result would not be trustworthy"
        )
    return None


# ---------------------------------------------------------- evaluation ---

@dataclass
class _Evaluation:
    schedule: DragSchedule
    displacement_km: float
    sigma_km: float
    pc: float
    miss_km: float
    tca: datetime
    pc_worst: float
    miss_worst: float
    event: dict
    budget: UncertaintyBudget

    @property
    def sigma_alongtrack_combined_km(self) -> float:
        """Combined 1-sigma along-track position uncertainty of the pair.

        The number that decides whether a campaign can achieve anything: a
        displacement smaller than this moves the asset less far than the
        distance its position is unknown to.
        """
        a = json.loads(self.event["sigma_asset"])
        b = json.loads(self.event["sigma_object"])
        return math.hypot(a[1], b[1])


def _evaluate(
    conn, asset: ParsedTLE, cand: ParsedTLE, asset_row: dict, base_model: UncertaintyModel,
    schedule: DragSchedule, authority: DragAuthority, tca_nominal: datetime,
    span_s: float, forecast_lead_days: float, conditions: dict,
    margin_sigma: float,
) -> _Evaluation | None:
    """Score one candidate schedule through the unmodified screening chain."""
    displacement_m = schedule.displacement_m(span_s, authority.accel_nominal_m_s2)
    budget = _budget(asset, authority, schedule, span_s, forecast_lead_days, conditions)
    sigma_km = abs(displacement_m) / 1000.0 * budget.total

    shifted = apply_schedule(asset, schedule, authority)
    tca = _locate_tca(shifted, cand, tca_nominal)
    if tca is None:
        return None
    umodel = _CampaignUncertainty(base_model, asset.norad_id, sigma_km)
    event = _build_event(conn, umodel, asset_row, shifted, cand, tca)
    if event is None:
        return None

    # Worst case over the error bar in BOTH directions: under-delivering
    # leaves the asset short, over-delivering can carry it past the object
    # and back toward it. Displacement is linear in the drag acceleration,
    # so the excursions are just a scaled authority.
    pc_worst, miss_worst = event["pc"], event["miss_km"]
    for direction in (-1.0, 1.0):
        factor = 1.0 + direction * margin_sigma * budget.total
        if factor <= 0:
            continue
        excursion = DragAuthority(
            accel_nominal_m_s2=authority.accel_nominal_m_s2 * factor,
            source=authority.source, sgp4_accel_m_s2=authority.sgp4_accel_m_s2,
            physical_accel_m_s2=authority.physical_accel_m_s2,
            fit_residual=authority.fit_residual,
        )
        alt_shift = apply_schedule(asset, schedule, excursion)
        alt_tca = _locate_tca(alt_shift, cand, tca_nominal)
        if alt_tca is None:
            continue
        alt_event = _build_event(conn, umodel, asset_row, alt_shift, cand, alt_tca)
        if alt_event is None:
            continue
        pc_worst = max(pc_worst, alt_event["pc"])
        miss_worst = min(miss_worst, alt_event["miss_km"])

    return _Evaluation(
        schedule=schedule, displacement_km=displacement_m / 1000.0, sigma_km=sigma_km,
        pc=event["pc"], miss_km=event["miss_km"], tca=tca,
        pc_worst=pc_worst, miss_worst=miss_worst, event=event, budget=budget,
    )


def _clears_gate(pc: float, miss_km: float) -> bool:
    return pc < settings.pc_alert_threshold and miss_km > settings.miss_alert_km


def _certification_failure(baseline: "_Evaluation", cand: "_Evaluation",
                           margin: float) -> str | None:
    """Which certification test a candidate fails, or None if it passes.

    Four tests, in the order they are worth explaining:

    1. **Distinguishable from doing nothing.** The displacement must exceed
       its own error bar. Because that error is multiplicative
       (sigma = frac * displacement) this is really a gate on how well drag
       is predicted, not on plan size — it reduces to `frac < 1/margin`.

    2. **Larger than what is already unknown.** The displacement must exceed
       the pair's combined along-track position uncertainty. Below that the
       asset is only being slid around inside its own error ellipse: Pc is
       approximately HBR^2 / (2*sigma_x*sigma_y) in that regime and barely
       depends on where the predicted miss sits, so a schedule can raise the
       miss well past the gate while the actual risk is unchanged. This
       replaces what would otherwise be an arbitrary "Pc must fall by Nx"
       constant with a physical statement.

    3. **The event no longer crosses the alert gate**, in the worst case over
       the displacement error bar in both directions.

    4. **Not worse than doing nothing.** Adding the campaign's own
       uncertainty widens the covariance, and in the near-deterministic tail
       a wider covariance *raises* Pc. A plan that displaces the asset but
       increases collision probability is refused.
    """
    if abs(cand.displacement_km) < margin * cand.sigma_km:
        return "inside_own_error_bars"
    if abs(cand.displacement_km) < cand.sigma_alongtrack_combined_km:
        return "smaller_than_position_uncertainty"
    if not _clears_gate(cand.pc_worst, cand.miss_worst):
        return "gate_not_cleared"
    if baseline.pc and cand.pc_worst > baseline.pc:
        return "pc_increased"
    return None


def _candidate_schedules(
    t0: datetime, window_s: float, vehicle: vehicles.VehicleProperties,
    density_scales: Callable[[float, float], float],
) -> list[DragSchedule]:
    """Every schedule on the grid: `n` equal segments, each at one of the
    configured drag levels. Small by construction, enumerated exhaustively."""
    n = int(min(MAX_SEGMENTS, settings.campaign_max_segments,
                max(1, window_s // (settings.campaign_min_segment_h * 3600.0))))
    seg_s = window_s / n
    if seg_s < MIN_SEGMENT_S:
        return []
    levels = settings.campaign_area_levels
    out = []
    for combo in product(levels, repeat=n):
        segs, scales = [], []
        for i, level in enumerate(combo):
            start, end = i * seg_s, (i + 1) * seg_s
            segs.append(DragSegment(start, end, vehicle.area_for_level(level)))
            scales.append(density_scales(start, end))
        sched = DragSchedule(t0, vehicle.area_nominal_m2, tuple(segs), tuple(scales))
        if sched.is_null():
            continue        # the do-nothing case is the baseline, not a plan
        out.append(sched)
    return out


# -------------------------------------------------------------- planning ---

def _baseline_dict(baseline: _Evaluation, screening_row, drift_km: float) -> dict:
    """The do-nothing trajectory as scored right now, alongside what the
    screening run originally recorded.

    These differ whenever a fresher TLE has arrived since the event was
    found. Surfaced rather than reconciled: a campaign is evaluated against
    the current baseline, and a large drift means the event itself should be
    re-screened before anyone acts on the plan.
    """
    return {
        "source": "recomputed_from_current_tles",
        "pc": baseline.pc,
        "miss_km": baseline.miss_km,
        "tca": baseline.tca.isoformat(),
        "sigma_alongtrack_combined_km": baseline.sigma_alongtrack_combined_km,
        "screening_row": {
            "pc": screening_row["pc"],
            "miss_km": screening_row["miss_km"],
            "tca": screening_row["tca"],
        },
        "miss_drift_km": drift_km,
        "stale": drift_km > 1.0,
        "note": (
            "Both the before and after figures are computed from the TLEs current "
            "at planning time, through the same screening chain, so the comparison "
            "is like for like. The screening row is shown for reference; when "
            "miss_drift_km is large, a newer TLE arrived after the event was found."
        ),
    }


def _refusal(conjunction_id: int, asset_norad: int, status: str, reason: str,
             **extra) -> dict:
    return {
        "conjunction_id": conjunction_id, "asset_norad": asset_norad,
        "status": status, "reason": reason, "data_source": DATA_SOURCE,
        "schedule": None, "displacement_km": None, "displacement_sigma_km": None,
        "pc_after": None, "pc_after_pessimistic": None, "miss_after_km": None,
        "decision_by": None, **extra,
    }


def plan_campaign(conjunction_id: int, now: datetime | None = None,
                  progress: ProgressCb = lambda m: None) -> dict:
    """Plan a differential-drag avoidance campaign for one conjunction.

    Always returns a result dict. `status` is one of:
      certified      — a schedule that clears the alert gate in the worst case
      infeasible     — no schedule on the grid does, with the reason why
      not_steerable  — the asset has no vehicle properties
    """
    conn = get_conn()
    ev = conn.execute("SELECT * FROM conjunctions WHERE id=?", (conjunction_id,)).fetchone()
    if ev is None:
        raise LookupError(f"conjunction {conjunction_id} not found")

    asset_norad = ev["asset_norad"]
    vehicle = vehicles.for_asset(asset_norad)
    if vehicle is None:
        return _refusal(conjunction_id, asset_norad, "not_steerable",
                        vehicles.reason_not_steerable(asset_norad))

    tca = _as_utc(ev["tca"])
    now = now or datetime.now(timezone.utc)
    lead_s = (tca - now).total_seconds()
    if lead_s <= 0:
        return _refusal(conjunction_id, asset_norad, "infeasible",
                        "the close approach is already in the past",
                        lead_hours=lead_s / 3600.0)
    if lead_s < settings.campaign_min_segment_h * 3600.0:
        return _refusal(
            conjunction_id, asset_norad, "infeasible",
            f"only {lead_s / 3600.0:.1f} h of lead time remains, less than one "
            f"{settings.campaign_min_segment_h:.0f} h schedule segment. Differential "
            "drag needs days: displacement grows as the square of lead time, so "
            "there is no longer enough of it to matter.",
            lead_hours=lead_s / 3600.0)
    lead_s = min(lead_s, settings.campaign_max_lead_days * 86400.0)

    asset = _get_tle(conn, asset_norad)
    cand = _get_tle(conn, ev["object_norad"])
    if asset is None or cand is None:
        return _refusal(conjunction_id, asset_norad, "infeasible",
                        "no current TLE for the asset or the secondary object")

    # --- space weather over the campaign window ---
    window = spaceweather.window_conditions(now, tca, conn)
    conditions = window[0] if window else spaceweather.default_conditions()
    forecast_days = sum(1 for w in window if not w["observed"])
    alt = mean_altitude_km(asset)

    def density_scale(start_s: float, end_s: float) -> float:
        """Density at a segment's midpoint relative to the window's start —
        this is how the solar/geomagnetic forecast actually reaches the
        displacement calculation."""
        mid = now + timedelta(seconds=(start_s + end_s) / 2.0)
        c = spaceweather.conditions_for(mid.date(), conn) or conditions
        ref = campaign_density.density(asset, conditions, now, conn)["rho"]
        cur = campaign_density.density(asset, c, mid, conn)["rho"]
        return cur / ref if ref > 0 else 1.0

    authority = measure_authority(asset, vehicle, conditions)
    progress(
        f"drag authority {authority.accel_nominal_m_s2:.3e} m/s^2 "
        f"({authority.source}) at {alt:.0f} km"
    )

    base_model = UncertaintyModel()

    def null_schedule(start: datetime, span_s: float) -> DragSchedule:
        return DragSchedule(start, vehicle.area_nominal_m2,
                            (DragSegment(0.0, span_s, vehicle.area_nominal_m2),), (1.0,))

    watch = conn.execute(
        "SELECT label, hbr_m FROM watchlist WHERE norad_id=?", (asset_norad,)
    ).fetchone()
    asset_row = {
        "norad_id": asset_norad,
        "label": watch["label"] if watch else vehicle.label,
        # Reuse the hard-body radius the event was screened with, so the
        # before/after Pc comparison changes only because of the campaign.
        "hbr_m": (watch["hbr_m"] if watch and watch["hbr_m"] else None),
    }
    margin = settings.campaign_margin_sigma

    # --- baseline: the do-nothing trajectory, scored by the same chain ---
    # Not the stored screening row. That was computed against whatever TLEs
    # were current when the event was found, and a fresher TLE may have
    # arrived since — comparing a stale pc_before against a freshly computed
    # pc_after is meaningless and can look like a spectacular improvement
    # that is really just a TLE update. Everything below is measured against
    # this baseline; the stored values are reported separately so the drift
    # is visible rather than hidden.
    total_span = (tca - now).total_seconds()
    baseline = _evaluate(conn, asset, cand, asset_row, base_model,
                         null_schedule(now, total_span), authority, tca, total_span,
                         forecast_days, conditions, margin)
    if baseline is None:
        return _refusal(
            conjunction_id, asset_norad, "infeasible",
            "the current TLEs do not reproduce a usable encounter for this event — "
            "it may have been screened against TLEs that have since been replaced",
            lead_hours=total_span / 3600.0)

    screening_drift_km = abs(baseline.miss_km - ev["miss_km"])
    progress(
        f"baseline from current TLEs: miss {baseline.miss_km:.3f} km, "
        f"Pc {baseline.pc:.2e} (screening row said {ev['miss_km']:.3f} km)"
    )

    def search(start: datetime) -> _Evaluation | None:
        """Best certified schedule if the campaign starts at `start`."""
        window_s = (tca - start).total_seconds()
        if window_s < settings.campaign_min_segment_h * 3600.0:
            return None
        best: _Evaluation | None = None
        for sched in _candidate_schedules(start, window_s, vehicle, density_scale):
            if _validity_error(asset, authority, sched, window_s, conditions):
                continue
            span = (tca - sched.t0).total_seconds()
            ev_i = _evaluate(conn, asset, cand, asset_row, base_model, sched, authority,
                             tca, span, forecast_days, conditions, margin)
            if ev_i is None:
                continue
            if _certification_failure(baseline, ev_i, margin) is not None:
                continue
            if best is None or ev_i.pc_worst < best.pc_worst:
                best = ev_i
        return best

    progress("searching drag schedules from now")
    best = search(now)

    if best is None:
        # Say *why*: report the best the grid could do, unconstrained.
        diag = _diagnose(conn, asset, cand, asset_row, base_model, authority, tca, now,
                         vehicle, density_scale, forecast_days, conditions, margin,
                         baseline.pc)
        return _refusal(conjunction_id, asset_norad, "infeasible", diag["reason"],
                        lead_hours=(tca - now).total_seconds() / 3600.0,
                        pc_before=baseline.pc, miss_before_km=baseline.miss_km,
                        tca_before=baseline.tca.isoformat(),
                        drag_authority=authority.to_dict(),
                        density=campaign_density.density(asset, conditions, now, conn),
                        vehicle=vehicle.to_dict(),
                        baseline=_baseline_dict(baseline, ev, screening_drift_km),
                        detail=diag["detail"])

    # --- decision deadline: the latest start that still certifies ---
    progress("locating the decision deadline")
    deadline: datetime | None = now
    decision_curve = []
    steps = 12
    total_s = (tca - now).total_seconds()
    for k in range(steps + 1):
        start = now + timedelta(seconds=total_s * k / steps)
        found = search(start)
        decision_curve.append({
            "start_utc": start.isoformat(),
            "lead_hours": (tca - start).total_seconds() / 3600.0,
            "certified": found is not None,
            "pc": found.pc if found else None,
            "displacement_km": found.displacement_km if found else None,
        })
        if found is not None:
            deadline = start

    # --- execution timeline: Pc falling as the schedule runs ---
    timeline = _timeline(conn, asset, cand, asset_row, base_model, best, authority,
                         tca, forecast_days, conditions, baseline.pc)

    n_rad_s = asset.mean_motion_rev_day * 2.0 * math.pi / 86400.0
    span_s = (tca - best.schedule.t0).total_seconds()
    dh_km = best.schedule.altitude_change_m(span_s, authority.accel_nominal_m_s2,
                                            n_rad_s) / 1000.0

    return {
        "conjunction_id": conjunction_id,
        "asset_norad": asset_norad,
        "status": "certified",
        "reason": (
            f"a {span_s / 3600.0:.0f} h schedule displaces the asset "
            f"{best.displacement_km:+.2f} km along-track (1-sigma "
            f"{best.sigma_km:.2f} km), which beats the pair's combined along-track "
            f"position uncertainty of {best.sigma_alongtrack_combined_km:.2f} km. "
            f"Miss distance goes from {baseline.miss_km:.2f} km to "
            f"{best.miss_km:.2f} km and Pc from {baseline.pc:.2e} to {best.pc:.2e}. "
            f"The gate is still cleared at {margin:g} sigma in both directions."
        ),
        "data_source": DATA_SOURCE,
        "lead_hours": (tca - now).total_seconds() / 3600.0,
        "decision_by": deadline.isoformat() if deadline else None,
        "decision_curve": decision_curve,
        "schedule": best.schedule.to_dict(),
        "displacement_km": best.displacement_km,
        "displacement_sigma_km": best.sigma_km,
        # The number that decides whether a campaign can achieve anything:
        # displacement must beat the distance the pair's position is unknown to.
        "sigma_alongtrack_combined_km": best.sigma_alongtrack_combined_km,
        # before/after are BOTH from the current TLEs, via the same chain.
        "pc_before": baseline.pc,
        "pc_after": best.pc,
        "pc_after_pessimistic": best.pc_worst,
        "miss_before_km": baseline.miss_km,
        "miss_after_km": best.miss_km,
        "miss_after_pessimistic_km": best.miss_worst,
        "tca_before": baseline.tca.isoformat(),
        "tca_after": best.tca.isoformat(),
        "baseline": _baseline_dict(baseline, ev, screening_drift_km),
        # Both encounter-plane geometries, so the UI can draw the planned
        # crossing against the unmitigated one using each one's OWN
        # covariance — the planned ellipse is wider, because it carries the
        # campaign's displacement uncertainty, and that difference is most of
        # the point of the picture.
        "geometry_before": json.loads(baseline.event["geometry"]),
        "geometry_after": json.loads(best.event["geometry"]),
        "timeline": timeline,
        "uncertainty_budget": best.budget.to_dict(),
        "drag_authority": authority.to_dict(),
        "vehicle": vehicle.to_dict(),
        "density": campaign_density.density(asset, conditions, now, conn),
        "space_weather": {
            "at_start": conditions,
            "forecast_days_in_window": forecast_days,
            "window_days": len(window),
        },
        "model_validity": {
            "altitude_change_km": dh_km,
            "scale_height_km": atmosphere.scale_height_km(
                alt, conditions["f107"], conditions["f107_81"], conditions["ap"]),
            "radial_term_neglected_km": abs(best.displacement_km) * RADIAL_NEGLECT_FRACTION,
            "note": (
                "The trajectory model represents the campaign as an along-track "
                "phase shift of the unmodified SGP4 ephemeris. The radial "
                "component of the drag perturbation is not modelled; it is "
                "0.7% of the along-track displacement, shown above in km."
            ),
        },
        "thresholds": {
            "pc_alert": settings.pc_alert_threshold,
            "miss_alert_km": settings.miss_alert_km,
            "margin_sigma": margin,
        },
    }


def _certification_failure_name(cand: "_Evaluation", sigma_along: float, d: float,
                                s: float, margin: float,
                                pc_before: float | None) -> str:
    """Machine-readable name of the test that rejected the best candidate,
    matching the branches in `_certification_failure`."""
    if d < margin * s:
        return "inside_own_error_bars"
    if d < sigma_along:
        return "smaller_than_position_uncertainty"
    if pc_before and cand.pc_worst > pc_before:
        return "pc_increased"
    return "gate_not_cleared"


def _diagnose(conn, asset, cand, asset_row, base_model, authority, tca, now, vehicle,
              density_scale, forecast_days, conditions, margin, pc_nominal) -> dict:
    """Explain an infeasible result: what the most aggressive schedule on the
    grid achieves, and which certification test it fails."""
    window_s = (tca - now).total_seconds()
    scheds = _candidate_schedules(now, window_s, vehicle, density_scale)
    best_disp: _Evaluation | None = None
    validity: str | None = None
    for sched in scheds:
        err = _validity_error(asset, authority, sched, window_s, conditions)
        if err:
            validity = err
            continue
        ev_i = _evaluate(conn, asset, cand, asset_row, base_model, sched, authority,
                         tca, window_s, forecast_days, conditions, margin)
        if ev_i is None:
            continue
        if best_disp is None or abs(ev_i.displacement_km) > abs(best_disp.displacement_km):
            best_disp = ev_i

    if best_disp is None:
        return {
            "reason": validity or (
                "no schedule on the grid could be evaluated — the displaced "
                "trajectory did not produce a usable encounter geometry"
            ),
            "detail": {"validity_error": validity},
        }

    d, s = abs(best_disp.displacement_km), best_disp.sigma_km
    sigma_along = best_disp.sigma_alongtrack_combined_km
    pc_before = pc_nominal if pc_nominal else None

    if d < margin * s:
        reason = (
            f"the most that {vehicle.label} can achieve in the remaining "
            f"{window_s / 3600.0:.1f} h is {d:.2f} km of along-track displacement, "
            f"against a 1-sigma prediction error of {s:.2f} km. At {margin:g} sigma "
            f"the plan cannot be distinguished from doing nothing, so it is not "
            f"certified. Drag authority is the binding constraint, not the search."
        )
    elif d < sigma_along:
        # The dominant failure mode, and the honest one.
        geom = json.loads(best_disp.event["geometry"])
        reason = (
            f"the best schedule displaces the asset {d:.2f} km, but the pair's "
            f"combined along-track position uncertainty at TCA is {sigma_along:.1f} km "
            f"(asset TLE {geom['asset_tle_age_days']:.1f} d old, secondary "
            f"{geom['object_tle_age_days']:.1f} d old). Moving the asset less far "
            f"than its own position is known to does not reduce collision "
            f"probability: Pc is dominated by the size of the error ellipse, not by "
            f"where the predicted miss sits inside it, so it only went from "
            f"{pc_before:.2e} to {best_disp.pc_worst:.2e}. Fresher tracking data, "
            f"not a better schedule, is what this event needs."
        )
    elif pc_before and best_disp.pc_worst > pc_before:
        reason = (
            f"the best schedule displaces the asset {d:.2f} km and raises the "
            f"predicted miss to {best_disp.miss_km:.2f} km, but worst-case Pc goes "
            f"*up*, from {pc_before:.2e} to {best_disp.pc_worst:.2e}. The campaign's "
            f"own displacement uncertainty ({s:.2f} km, 1-sigma) widens the combined "
            f"covariance, and in this near-deterministic regime a wider covariance "
            f"raises collision probability faster than the extra separation lowers "
            f"it. Acting would make the event worse, not better."
        )
    else:
        reason = (
            f"the best schedule displaces the asset {d:.2f} km, but the recomputed "
            f"worst-case Pc is {best_disp.pc_worst:.2e} and miss "
            f"{best_disp.miss_worst:.2f} km, which does not clear the alert gate "
            f"(Pc < {settings.pc_alert_threshold:.0e} and miss > "
            f"{settings.miss_alert_km} km). Along-track displacement does not "
            f"translate into miss distance for this encounter geometry."
        )
    return {
        "reason": reason,
        "detail": {
            "best_displacement_km": best_disp.displacement_km,
            "displacement_sigma_km": s,
            "sigma_alongtrack_combined_km": sigma_along,
            "best_pc": best_disp.pc,
            "worst_case_pc": best_disp.pc_worst,
            "best_miss_km": best_disp.miss_km,
            "failing_test": _certification_failure_name(best_disp, sigma_along, d, s,
                                                       margin, pc_nominal),
            "uncertainty_budget": best_disp.budget.to_dict(),
            "drag_authority": authority.to_dict(),
            "validity_error": validity,
        },
    }


def _timeline(conn, asset, cand, asset_row, base_model, best: _Evaluation,
              authority, tca, forecast_days, conditions, pc_baseline: float,
              points: int = 10) -> list[dict]:
    """Displacement accumulating and Pc falling as the schedule executes.

    Each point truncates the schedule at time t and scores the result, so it
    answers a real operational question: what has been bought so far, and
    what would be left if the campaign were aborted here.
    """
    sched = best.schedule
    span_s = (tca - sched.t0).total_seconds()
    out = []
    for k in range(points + 1):
        t = span_s * k / points
        truncated = DragSchedule(
            sched.t0, sched.nominal_area_m2,
            tuple(DragSegment(s.start_s, min(s.end_s, t), s.area_m2)
                  for s in sched.segments if s.start_s < t),
            tuple(sc for s, sc in zip(sched.segments, sched.resolved_density_scales()) if s.start_s < t),
        )
        row = {
            "t_utc": (sched.t0 + timedelta(seconds=t)).isoformat(),
            "hours": t / 3600.0,
            "displacement_km": sched.displacement_m(t, authority.accel_nominal_m_s2) / 1000.0,
            "final_displacement_km": (
                truncated.displacement_m(span_s, authority.accel_nominal_m_s2) / 1000.0
            ),
        }
        ev_i = None
        if not truncated.is_null():
            ev_i = _evaluate(conn, asset, cand, asset_row, base_model, truncated,
                             authority, tca, span_s, forecast_days, conditions,
                             settings.campaign_margin_sigma)
        # t = 0 has nothing commanded yet, so the honest value there is the
        # unmitigated baseline.
        row["pc_if_stopped_here"] = ev_i.pc if ev_i else (None if k else pc_baseline)
        row["miss_if_stopped_here_km"] = ev_i.miss_km if ev_i else None
        row["sigma_km"] = ev_i.sigma_km if ev_i else 0.0
        out.append(row)
    return out


# ------------------------------------------------------- uplink builder ---

def build_uplink(plan: dict, plan_id: int) -> UplinkPlan:
    """Turn a certified plan into the wire-format command for the vehicle."""
    vehicle = vehicles.for_asset(plan["asset_norad"])
    if vehicle is None:
        raise ValueError("cannot build an uplink for a non-steerable asset")
    sched = plan["schedule"]
    # Truncate to a whole second: every segment offset on the wire is an
    # integer number of seconds, so a sub-second epoch cannot survive the
    # round trip and would make an encoded plan compare unequal to its own
    # decoding. Sub-second start error is millimetres of displacement.
    t0 = _as_utc(sched["t0"]).replace(microsecond=0)
    raw = sched["segments"]
    # Derive every boundary from one shared list of integers so consecutive
    # segments stay exactly contiguous. Rounding each segment's start and
    # duration independently lets the boundaries drift a second apart, which
    # the contract validator (correctly) rejects as overlapping.
    bounds = [int(round(s["start_s"])) for s in raw]
    bounds.append(int(round(raw[-1]["end_s"])) if raw else 0)
    segments = tuple(
        UplinkSegment(
            start_s=bounds[i],
            duration_s=bounds[i + 1] - bounds[i],
            area_m2=vehicle.clamp_area(s["area_m2"]),
        )
        for i, s in enumerate(raw)
        if bounds[i + 1] - bounds[i] >= MIN_SEGMENT_S
    )
    if not segments:
        raise ValueError("schedule has no segment long enough to command")
    end_s = max(s.end_s for s in segments)
    return UplinkPlan(
        satellite_id=plan["asset_norad"], plan_id=plan_id, epoch=t0,
        valid_from_s=0,
        # Deadman: the campaign expires shortly after its last segment, so a
        # lost link reverts the vehicle to its safe attitude by itself.
        valid_until_s=end_s + 3600,
        area_min_m2=vehicle.area_min_m2, area_max_m2=vehicle.area_max_m2,
        safe_area_m2=vehicle.safe_area_m2, segments=segments,
    )


# ------------------------------------------------------------ persistence ---

def _next_plan_id(conn, asset_norad: int) -> int:
    row = conn.execute(
        "SELECT MAX(plan_id) m FROM campaigns WHERE asset_norad=?", (asset_norad,)
    ).fetchone()
    return (row["m"] or 0) + 1


def save_campaign(plan: dict) -> int:
    conn = get_conn()
    plan_id = _next_plan_id(conn, plan["asset_norad"])
    detail = {k: plan.get(k) for k in (
        "decision_curve", "timeline", "uncertainty_budget", "drag_authority", "density",
        "vehicle", "space_weather", "model_validity", "thresholds",
        "geometry_after", "geometry_before", "miss_after_pessimistic_km",
        "tca_before", "detail",
        # the recomputed do-nothing comparison and the number certification
        # actually turns on — both are read by the API and the UI
        "baseline", "sigma_alongtrack_combined_km",
    ) if plan.get(k) is not None}
    with tx() as c:
        cur = c.execute(
            """INSERT INTO campaigns
               (conjunction_id, asset_norad, plan_id, status, reason, planned_at,
                decision_by, lead_hours, schedule, displacement_km,
                displacement_sigma_km, pc_before, pc_after, pc_after_pessimistic,
                miss_before_km, miss_after_km, tca_after, detail, data_source)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                plan["conjunction_id"], plan["asset_norad"], plan_id, plan["status"],
                plan["reason"], datetime.now(timezone.utc).isoformat(),
                plan.get("decision_by"), plan.get("lead_hours"),
                json.dumps(plan["schedule"]) if plan.get("schedule") else None,
                plan.get("displacement_km"), plan.get("displacement_sigma_km"),
                plan.get("pc_before"), plan.get("pc_after"),
                plan.get("pc_after_pessimistic"), plan.get("miss_before_km"),
                plan.get("miss_after_km"), plan.get("tca_after"),
                json.dumps(detail), DATA_SOURCE,
            ),
        )
        return cur.lastrowid


def plan_and_save(conjunction_id: int, progress: ProgressCb = lambda m: None) -> dict:
    plan = plan_campaign(conjunction_id, progress=progress)
    row_id = save_campaign(plan)
    return {**plan, "id": row_id}


def run_campaigns(progress: ProgressCb = lambda m: None) -> dict:
    """Pipeline stage: plan for every upcoming alert-crossing conjunction
    that involves a steerable asset."""
    conn = get_conn()
    steerable = vehicles.steerable_ids()
    if not steerable:
        progress("no steerable assets configured — nothing to plan")
        return {"candidates": 0, "certified": 0, "infeasible": 0}

    # Only events from the most recent completed screening run. Older rows
    # were scored against TLEs that have since been replaced (conjunctions
    # are INSERT OR IGNORE on (asset, object, tca), so they are never
    # rewritten), and planning against a stale baseline produces comparisons
    # that are not like for like.
    latest = conn.execute(
        "SELECT id FROM screening_runs WHERE status='done' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    if latest is None:
        progress("no completed screening run yet — nothing to plan")
        return {"candidates": 0, "certified": 0, "infeasible": 0}

    marks = ",".join("?" * len(steerable))
    rows = conn.execute(
        f"""SELECT id, pc, miss_km FROM conjunctions
            WHERE run_id = ? AND asset_norad IN ({marks}) AND tca > datetime('now')
              AND (pc >= ? OR miss_km <= ?)
            ORDER BY pc DESC""",
        (latest["id"], *steerable, settings.pc_alert_threshold, settings.miss_alert_km),
    ).fetchall()

    certified = infeasible = 0
    for r in rows:
        progress(f"planning campaign for conjunction {r['id']}")
        try:
            plan = plan_and_save(r["id"])
        except Exception as exc:
            progress(f"conjunction {r['id']}: planning failed: {exc}")
            continue
        if plan["status"] == "certified":
            certified += 1
        else:
            infeasible += 1
    return {"candidates": len(rows), "certified": certified, "infeasible": infeasible}


def run_campaign_published(conjunction_id: int) -> None:
    """Background-thread entry point, narrating on the shared event bus."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("a campaign plan is already running")
    try:
        pub = lambda m, **kw: events.publish("campaign", m, **kw)  # noqa: E731
        pub(f"planning drag campaign for conjunction {conjunction_id}")
        result = plan_and_save(conjunction_id, progress=pub)
        events.publish("idle", f"campaign {result['status']}", result={
            "status": result["status"], "conjunction_id": conjunction_id,
        })
    except Exception as exc:
        events.publish("campaign", f"FAILED: {exc}", error=True)
        events.publish("idle", "campaign planning failed")
    finally:
        _run_lock.release()
