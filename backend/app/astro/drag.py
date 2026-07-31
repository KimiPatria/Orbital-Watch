"""Differential-drag trajectory modelling: how a drag-area schedule moves a
spacecraft along its own orbit, expressed so the *unmodified* screening
chain can evaluate the result.

The physics, and why it is shaped this way
------------------------------------------
Atmospheric drag removes energy, which lowers the orbit, which *raises*
mean motion. A satellite holding extra frontal area therefore ends up
**ahead** of where it would otherwise have been — counterintuitive, but it
is what both the analytic derivation and SGP4 agree on, and it is the
effect Planet Labs uses to phase its Dove constellation.

For a near-circular orbit under a small extra deceleration `da`:

    a_dot = -2*da/n     ->    n_dot = 3*da/a    ->    s = 1.5 * da * t^2

so along-track displacement grows with the *square* of lead time. Screening
gives days of warning, and t^2 over days is kilometres — which is why this
is worth doing at all against a miss distance of hundreds of metres.

Generalised to a piecewise schedule, the drift *rate* accumulates and the
displacement integrates the rate:

    rate(t) = 3 * INT_0^t  da(tau) dtau
    s(t)    =     INT_0^t  rate(tau) dtau

Note what that second integral says: when a segment ends, the accumulated
rate does **not** go away. The vehicle keeps drifting. Acting early is
doubly rewarded, and that is what makes the decision deadline sharp.

Representation: why a time shift, not a modified propagation
------------------------------------------------------------
SGP4 already carries a drag term — B* is proportional to the ballistic
coefficient — so the obvious route is a piecewise time-varying B*. It was
evaluated first (see README, "Propagation: what was chosen and rejected").
Measured behaviour of a B*-scaled SGP4 propagation, ISS TLE over 3 days:

  * the perturbation is 99.4% along-track (S = 9.03 km, R = -0.06 km,
    W = 0.004 km at a 2x area ratio),
  * it grows as t^2.001,
  * and it is linear in the area ratio to 0.07% across 1.1x - 5x.

A pure along-track offset *is* a phase shift, so the campaign trajectory is
the nominal ephemeris evaluated at a shifted time:

    r_plan(t) = r_nom(t + s(t)/|v|)

This needs no state-to-mean-element inversion (which piecewise B* would
require at every segment boundary, injecting fit noise into every planner
output), and it reproduces the nominal trajectory *bit-identically* when the
schedule commands no modulation. Validated against the B*-scaled SGP4
trajectory to 43 m on a 9 km displacement over 3 days; the residual is the
neglected radial decay term, bounded by `RADIAL_NEGLECT_FRACTION` below.

Nothing in this module touches the Pc math or the screening chain. It
produces a `ParsedTLE` whose satrec is shimmed, and `screening.py` is
imported unchanged — the same seam historical replay uses.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

import numpy as np
from sgp4.api import WGS72, Satrec

from .tle import MU_EARTH, ParsedTLE, datetime_to_jd

# Fraction of the along-track displacement that shows up as neglected
# radial offset in the B* reference trajectory. Measured, not assumed:
# 0.057 km radial against 9.03 km along-track at 3 days. Reported by the
# planner so the approximation is visible rather than implicit.
RADIAL_NEGLECT_FRACTION = 0.007

# Julian date of 1949 December 31 00:00 UT — sgp4init's epoch reference.
_JD_1949 = 2433281.5


# --------------------------------------------------------------- authority ---

@dataclass(frozen=True)
class DragAuthority:
    """How much drag deceleration this object experiences in its nominal
    configuration. Everything the campaign can do is a multiple of this."""

    accel_nominal_m_s2: float     # drag deceleration at nominal frontal area
    source: str                   # sgp4_bstar | atmosphere_model
    sgp4_accel_m_s2: float | None  # SGP4 B* finite-difference estimate
    physical_accel_m_s2: float | None  # independent rho * Cd*A/m estimate
    fit_residual: float           # t^2 fit quality of the SGP4 measurement
    note: str = ""

    @property
    def model_disagreement(self) -> float | None:
        """|log ratio| between the two independent estimates, as a fraction.

        This is a real, per-object measurement of how much the drag
        prediction can be trusted, and it feeds the displacement error bars
        rather than being reported and forgotten."""
        a, b = self.sgp4_accel_m_s2, self.physical_accel_m_s2
        if not a or not b or a <= 0 or b <= 0:
            return None
        return abs(math.log(a / b))

    def to_dict(self) -> dict:
        return {
            "accel_nominal_m_s2": self.accel_nominal_m_s2,
            "source": self.source,
            "sgp4_accel_m_s2": self.sgp4_accel_m_s2,
            "physical_accel_m_s2": self.physical_accel_m_s2,
            "model_disagreement": self.model_disagreement,
            "fit_residual": self.fit_residual,
            "note": self.note,
        }


def _scaled_bstar_satrec(sat: Satrec, factor: float) -> Satrec:
    """Clone a satrec with B* multiplied by `factor`, everything else equal.

    Scaling B* by an area *ratio* is legitimate even though B* itself is not
    a physical ballistic coefficient: whatever model error the TLE fit
    absorbed into B* is common to both, and cancels in the ratio. Deriving
    Cd*A/m *from* B* is not legitimate — for the ISS TLE the textbook
    rho0 conversion returns 3.33 m^2/kg against a true value near 0.008.
    """
    out = Satrec()
    out.sgp4init(
        WGS72, "i", sat.satnum,
        (sat.jdsatepoch + sat.jdsatepochF) - _JD_1949,
        sat.bstar * factor, sat.ndot, sat.nddot,
        sat.ecco, sat.argpo, sat.inclo, sat.mo, sat.no_kozai, sat.nodeo,
    )
    return out


def _along_track(r_nom: np.ndarray, v_nom: np.ndarray, r_pert: np.ndarray) -> np.ndarray:
    """Component of (r_pert - r_nom) along the nominal velocity direction."""
    r_hat = r_nom / np.linalg.norm(r_nom, axis=1)[:, None]
    w = np.cross(r_nom, v_nom)
    w_hat = w / np.linalg.norm(w, axis=1)[:, None]
    s_hat = np.cross(w_hat, r_hat)
    return np.einsum("ij,ij->i", r_pert - r_nom, s_hat)


def measure_sgp4_drag_accel(
    tle: ParsedTLE, arc_hours: float = 12.0, samples: int = 64, ratio: float = 2.0
) -> tuple[float, float] | None:
    """Measure nominal drag deceleration by finite difference in B*.

    Propagates the object twice — with its own B* and with B* scaled by
    `ratio` — and fits `s = 1.5 * da * t^2` to the along-track divergence.
    Since the perturbation is exactly linear in the ratio, the acceleration
    at the nominal configuration follows by dividing by (ratio - 1).

    This anchors the campaign to the object's *observed* decay: B* is fitted
    to real tracking data, so the acceleration it produces is calibrated
    even though B* itself is not physically meaningful. Returns
    (accel_m_s2, fractional t^2 fit residual), or None if unusable.
    """
    if tle.bstar <= 0:
        # Negative or zero B* happens (bad fits, high-altitude objects).
        # There is no drag signal to measure; the caller falls back.
        return None

    minutes = np.linspace(0.0, arc_hours * 60.0, samples)
    jd = np.full(samples, float(tle.satrec.jdsatepoch))
    fr = tle.satrec.jdsatepochF + minutes / 1440.0
    e0, r0, v0 = tle.satrec.sgp4_array(jd, fr)
    pert = _scaled_bstar_satrec(tle.satrec, ratio)
    e1, r1, _ = pert.sgp4_array(jd, fr)
    if np.any(e0 != 0) or np.any(e1 != 0):
        return None

    s_m = _along_track(r0, v0, r1) * 1000.0
    t_s = minutes * 60.0
    denom = float(np.sum(t_s**4))
    if denom <= 0:
        return None
    # Least squares of s = c*t^2 through the origin, then a = c / 1.5.
    c = float(np.sum(s_m * t_s**2) / denom)
    accel = c / 1.5 / (ratio - 1.0)
    if not math.isfinite(accel) or accel <= 0:
        return None

    scale = max(abs(s_m[-1]), 1e-9)
    residual = float(np.max(np.abs(c * t_s**2 - s_m)) / scale)
    return accel, residual


def orbital_speed_m_s(tle: ParsedTLE) -> float:
    """Circular-equivalent orbital speed. Used only to convert an
    along-track distance into a phase shift, where an eccentricity-level
    (~0.1%) error contributes metres to a kilometre-scale displacement."""
    return math.sqrt(MU_EARTH / tle.sma_km) * 1000.0


def mean_altitude_km(tle: ParsedTLE) -> float:
    return 0.5 * (tle.perigee_alt_km + tle.apogee_alt_km)


# ---------------------------------------------------------------- schedule ---

@dataclass(frozen=True)
class DragSegment:
    """One held attitude: a constant commanded frontal area over a window."""

    start_s: float          # seconds from campaign t0
    end_s: float
    area_m2: float

    @property
    def duration_s(self) -> float:
        return max(self.end_s - self.start_s, 0.0)


@dataclass(frozen=True)
class DragSchedule:
    """A campaign: contiguous segments plus the reference the drag
    differential is taken against."""

    t0: datetime
    nominal_area_m2: float
    segments: tuple[DragSegment, ...] = ()
    # Per-segment density scaling from the space-weather model, relative to
    # conditions at the TLE epoch that B* was fitted over. Length matches
    # `segments`; 1.0 means "same conditions as the fit".
    density_scale: tuple[float, ...] = ()

    @property
    def end_s(self) -> float:
        return max((s.end_s for s in self.segments), default=0.0)

    def is_null(self) -> bool:
        """True when nothing is commanded away from the nominal area, so the
        campaign trajectory must equal the nominal one exactly."""
        return all(
            seg.area_m2 == self.nominal_area_m2 or seg.duration_s <= 0
            for seg in self.segments
        )

    def resolved_density_scales(self) -> tuple[float, ...]:
        """Per-segment density scaling, defaulting to 1.0 when unset."""
        if len(self.density_scale) == len(self.segments):
            return self.density_scale
        return tuple(1.0 for _ in self.segments)

    def displacement_m(self, t_s: float | np.ndarray, accel_nominal_m_s2: float):
        """Along-track displacement (m, positive = ahead of nominal) at time
        `t_s` after t0, from the piecewise double integral.

        Exact for a piecewise-constant schedule — no numerical integration.
        After the last segment the rate persists and displacement keeps
        growing linearly, which is the physically correct behaviour and the
        reason early action is worth so much more than late action.
        """
        t = np.atleast_1d(np.asarray(t_s, dtype=float))
        out = np.zeros_like(t)
        scales = self.resolved_density_scales()

        # Flatten the schedule into contiguous constant-acceleration
        # intervals, inserting coasting gaps (da = 0) where segments don't
        # abut. Differential deceleration: extra area -> extra drag -> ahead.
        intervals: list[tuple[float, float, float]] = []
        cursor = 0.0
        for seg, scale in zip(self.segments, scales):
            if seg.duration_s <= 0:
                continue
            if seg.start_s > cursor:
                intervals.append((cursor, seg.start_s, 0.0))
            da = accel_nominal_m_s2 * scale * (seg.area_m2 / self.nominal_area_m2 - 1.0)
            intervals.append((seg.start_s, seg.end_s, da))
            cursor = seg.end_s

        rate = 0.0   # m/s of along-track drift accumulated so far
        disp = 0.0   # m of along-track displacement accumulated so far
        for start, end, da in intervals:
            dur = end - start
            # Assignment, not accumulation: a sample past this interval is
            # overwritten by the next one, and the clip leaves it holding the
            # interval's end value until then.
            live = t > start
            dt = np.clip(t - start, 0.0, dur)
            out[live] = disp + rate * dt[live] + 1.5 * da * dt[live] ** 2
            disp += rate * dur + 1.5 * da * dur * dur
            rate += 3.0 * da * dur

        # Tail: past the end of the schedule the accumulated rate persists —
        # the vehicle keeps drifting after the campaign stops commanding.
        live = t > cursor
        out[live] = disp + rate * (t[live] - cursor)

        return out if np.ndim(t_s) else float(out[0])

    def drift_rate_m_s(self, t_s: float, accel_nominal_m_s2: float) -> float:
        """Along-track drift *rate* at time t: rate = 3 * INT da dt.

        Also fixes the orbit-lowering: `da/dt = -2*da/n`, so the semi-major
        axis change is `-2*rate/(3n)`. That is what bounds the model — once
        the altitude has moved by an appreciable fraction of a scale height,
        the nominal drag acceleration is no longer the constant this
        formulation assumes.
        """
        scales = self.resolved_density_scales()
        rate = 0.0
        for seg, scale in zip(self.segments, scales):
            if seg.duration_s <= 0 or t_s <= seg.start_s:
                continue
            dur = min(t_s, seg.end_s) - seg.start_s
            da = accel_nominal_m_s2 * scale * (seg.area_m2 / self.nominal_area_m2 - 1.0)
            rate += 3.0 * da * dur
        return rate

    def altitude_change_m(self, t_s: float, accel_nominal_m_s2: float,
                          mean_motion_rad_s: float) -> float:
        """Semi-major axis change at time t (m, negative = lower)."""
        rate = self.drift_rate_m_s(t_s, accel_nominal_m_s2)
        return -2.0 * rate / (3.0 * mean_motion_rad_s)

    def to_dict(self) -> dict:
        scales = self.resolved_density_scales()
        return {
            "t0": self.t0.isoformat(),
            "nominal_area_m2": self.nominal_area_m2,
            "segments": [
                {
                    "start_s": s.start_s,
                    "end_s": s.end_s,
                    "start_utc": (self.t0 + timedelta(seconds=s.start_s)).isoformat(),
                    "end_utc": (self.t0 + timedelta(seconds=s.end_s)).isoformat(),
                    "duration_h": s.duration_s / 3600.0,
                    "area_m2": s.area_m2,
                    "area_ratio": s.area_m2 / self.nominal_area_m2,
                    "density_scale": sc,
                }
                for s, sc in zip(self.segments, scales)
            ],
        }


# ------------------------------------------------------------------- shim ---

class _PhaseShiftedSatrec:
    """Satrec-shaped adapter: evaluates the base satrec at a shifted time.

    Exposes only what the screening chain calls — `sgp4` and `sgp4_array` —
    plus the handful of attributes read off a satrec elsewhere. It is
    deliberately *not* a Satrec subclass: the point is that the underlying
    SGP4 propagation is untouched and the campaign enters purely as the time
    at which it is sampled.
    """

    __slots__ = ("_base", "_t0_jd", "_t0_fr", "_schedule", "_accel", "_inv_speed")

    def __init__(self, base: Satrec, schedule: DragSchedule, accel_m_s2: float,
                 speed_m_s: float):
        self._base = base
        self._t0_jd, self._t0_fr = datetime_to_jd(schedule.t0)
        self._schedule = schedule
        self._accel = accel_m_s2
        self._inv_speed = 1.0 / speed_m_s

    # -- attributes the rest of the stack reads straight off a satrec --
    @property
    def satnum(self) -> int:
        return self._base.satnum

    @property
    def jdsatepoch(self) -> float:
        return self._base.jdsatepoch

    @property
    def jdsatepochF(self) -> float:
        return self._base.jdsatepochF

    @property
    def bstar(self) -> float:
        return self._base.bstar

    def _shift_days(self, jd, fr):
        """Time offset (days) to add, from the displacement at each sample."""
        t_s = ((np.asarray(jd, float) - self._t0_jd)
               + (np.asarray(fr, float) - self._t0_fr)) * 86400.0
        s_m = self._schedule.displacement_m(t_s, self._accel)
        # Ahead by s metres == at the position the nominal orbit reaches
        # s/|v| seconds later.
        return np.asarray(s_m) * self._inv_speed / 86400.0

    def sgp4_array(self, jd, fr):
        return self._base.sgp4_array(jd, np.asarray(fr, float) + self._shift_days(jd, fr))

    def sgp4(self, jd, fr):
        shift = float(np.atleast_1d(self._shift_days(np.array([jd]), np.array([fr])))[0])
        return self._base.sgp4(jd, fr + shift)


def apply_schedule(
    tle: ParsedTLE, schedule: DragSchedule, authority: DragAuthority
) -> ParsedTLE:
    """Return a `ParsedTLE` that propagates the campaign trajectory.

    Identical to the input in every element — the TLE, its epoch, and the
    features the uncertainty model reads are all unchanged, because the plan
    does not alter what is *known* about the orbit, only where the vehicle
    will be. Only the satrec is swapped for the phase-shifting shim, so
    `screening._refine_window` and `screening._build_event` operate on it
    without modification.

    A schedule that commands no modulation returns the object unchanged, so
    the nominal trajectory is reproduced exactly rather than to tolerance.
    """
    if schedule.is_null():
        return tle
    shim = _PhaseShiftedSatrec(
        tle.satrec, schedule, authority.accel_nominal_m_s2, orbital_speed_m_s(tle)
    )
    return replace(tle, satrec=shim)
