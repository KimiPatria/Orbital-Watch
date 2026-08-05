//! Campaign manager: executing a drag schedule, and refusing one it cannot.
//!
//! Consumes a `DRGC` uplink from the ground segment, sequences its commanded
//! areas against absolute time, drives the pointing solver, tracks achieved
//! against planned area-time, and reports the difference.
//!
//! # Feasibility is a real answer
//!
//! The interesting failure is not "the drag physics do not work". It is that
//! **holding maximum drag for eighteen hours may be impossible for reasons
//! that have nothing to do with drag**: a high-area attitude is an extreme
//! attitude, gravity-gradient torque scales with how far the vehicle's
//! principal axes are from the local vertical, and magnetorquers have no
//! authority about **B**. The wheels can therefore fill before the orbit
//! offers a window to empty them.
//!
//! When that happens the manager **degrades the plan and says so**. It does
//! not keep commanding an attitude it cannot hold and let the achieved area
//! quietly fall short — that would show up on the ground as a campaign that
//! mysteriously under-delivered, days later, with no explanation aboard.
//!
//! # Divergence is measured on the integral
//!
//! Along-track displacement depends on the integral of area over time and on
//! nothing else, so that integral is what gets accumulated and downlinked —
//! matching `evaluate_divergence` on the ground side exactly. The counter is
//! `u32` centimetres-squared-seconds and is *allowed to wrap*, because the
//! ground only ever differences two of them.

use crate::attitude::Quat;
use crate::pointing::{AreaSolver, PointingContext, PointingOutcome, PointingSolution};
use crate::real::Real;
use fsw_proto::uplink::{accepts_plan, UplinkPlan};
use fsw_proto::{STATUS_DEGRADED, STATUS_NOMINAL, STATUS_NO_PLAN, STATUS_REVERTED};

/// Why an uplinked plan was refused.
///
/// Every one of these is reported rather than silently ignored: a plan that
/// vanishes without explanation is indistinguishable from a lost radio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CampaignRejection {
    /// Addressed to a different satellite.
    WrongSatellite,
    /// Plan id not greater than the one already held — a replay, or an
    /// out-of-order delivery.
    StalePlanId,
    /// The validity window has already closed.
    AlreadyExpired,
    /// A segment commands an area **no attitude of this vehicle can produce**.
    ///
    /// Distinct from the contract's own bounds check, which only compares
    /// against the numbers in the message header. This compares against the
    /// vehicle's actual projected-area geometry, so a plan built from wrong
    /// vehicle properties is caught here rather than flown badly.
    AreaUnreachable { segment: u8, requested_cm2: u16 },
}

impl CampaignRejection {
    /// Stable identifier for telemetry and logs.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::WrongSatellite => "wrong_satellite",
            Self::StalePlanId => "stale_plan_id",
            Self::AlreadyExpired => "already_expired",
            Self::AreaUnreachable { .. } => "area_unreachable",
        }
    }
}

/// Thresholds governing degradation.
#[derive(Debug, Clone, Copy)]
pub struct CampaignConfig<T> {
    /// Above this fraction of wheel storage the plan is degraded.
    pub degrade_above: T,
    /// Below this fraction the plan is resumed. Hysteresis, so a vehicle
    /// hovering at the threshold does not oscillate between commanded and
    /// degraded areas — which would be worse for momentum than either.
    pub resume_below: T,
    /// Area to fall back to while degraded, as a fraction of the way from the
    /// commanded area toward the vehicle's minimum.
    pub degrade_fraction: T,
    /// How far ahead to project momentum before deciding, seconds. Zero
    /// disables the projection entirely and restores the purely reactive
    /// behaviour, which is what the phase 3 acceptance numbers were measured
    /// against.
    ///
    /// See [`MomentumForecast`] for why looking ahead is worth the trouble.
    pub lookahead_s: T,
    /// Ignore a projection built from less accumulated evidence than this.
    /// A rate estimated from two samples is noise, and acting on it would
    /// degrade a plan that was never in trouble.
    pub forecast_min_samples: u32,
}

impl<T: Real> Default for CampaignConfig<T> {
    fn default() -> Self {
        Self {
            degrade_above: T::lit(0.75),
            resume_below: T::lit(0.55),
            degrade_fraction: T::lit(0.7),
            // One segment of a typical drag plan is hours long, but the
            // useful question is whether the wheels survive the next several
            // minutes, because that is the timescale a degrade can still
            // change the outcome on.
            lookahead_s: T::lit(600.0),
            forecast_min_samples: 5,
        }
    }
}

/// Projects wheel momentum forward so a segment can be refused *before* it
/// saturates rather than after.
///
/// # Why reactive degradation is not enough
///
/// The manager's original rule was: if momentum is above 75% of storage,
/// degrade. That is a thermostat, and it works when the disturbance is slow
/// relative to the response. Here it is not always. Holding a high-drag
/// attitude loads the wheels through gravity-gradient and aerodynamic torque,
/// and once they saturate the vehicle stops holding the commanded area
/// *whatever* the manager then decides — the authority is gone. By the time
/// 75% has been crossed the remaining margin may be less than one solve
/// interval.
///
/// So this tracks the rate momentum is actually accumulating at and asks a
/// different question: at this rate, will the wheels still have authority in
/// `lookahead_s`? If not, degrade now, while degrading still helps.
///
/// # Why a measured rate and not a model
///
/// The honest input is the vehicle's own recent behaviour. Predicting the
/// torque would need the attitude, the density, the field geometry and the
/// dumping opportunity over the horizon — every one of which is modelled with
/// error the flight software cannot check. The observed rate of change already
/// contains all of it, including whatever dumping has actually been achieving,
/// which is the term a geometric prediction would get most wrong.
///
/// The cost is that it cannot see a change coming that has not started yet.
/// That is stated rather than engineered around: this turns a late reaction
/// into an early one, not a prediction into a certainty.
#[derive(Debug, Clone, Copy)]
pub struct MomentumForecast<T> {
    /// Exponentially weighted rate of change of momentum fraction, per second.
    rate_per_s: T,
    last_fraction: Option<T>,
    last_t_ms: Option<u64>,
    samples: u32,
    /// Smoothing factor. Long enough that a single noisy cycle cannot trigger
    /// a degrade, short enough to catch a real trend inside one solve budget.
    alpha: T,
}

impl<T: Real> Default for MomentumForecast<T> {
    fn default() -> Self {
        Self {
            rate_per_s: T::zero(),
            last_fraction: None,
            last_t_ms: None,
            samples: 0,
            alpha: T::lit(0.05),
        }
    }
}

impl<T: Real> MomentumForecast<T> {
    /// Fold in this cycle's momentum fraction.
    pub fn observe(&mut self, t_ms: u64, fraction: T) {
        if let (Some(prev_f), Some(prev_t)) = (self.last_fraction, self.last_t_ms) {
            let dt_s = T::lit((t_ms.saturating_sub(prev_t)) as f64 / 1000.0);
            if dt_s > T::zero() {
                let instantaneous = (fraction - prev_f) / dt_s;
                self.rate_per_s = self.rate_per_s + (instantaneous - self.rate_per_s) * self.alpha;
                self.samples = self.samples.saturating_add(1);
            }
        }
        self.last_fraction = Some(fraction);
        self.last_t_ms = Some(t_ms);
    }

    /// Momentum fraction expected after `horizon_s`, at the current rate.
    pub fn project(&self, horizon_s: T) -> T {
        match self.last_fraction {
            Some(f) => f + self.rate_per_s * horizon_s,
            None => T::zero(),
        }
    }

    /// Seconds until saturation at the current rate, if it is rising.
    pub fn seconds_to_saturation(&self, limit_fraction: T) -> Option<T> {
        let f = self.last_fraction?;
        if self.rate_per_s <= T::zero() || f >= limit_fraction {
            return None;
        }
        Some((limit_fraction - f) / self.rate_per_s)
    }

    pub fn rate_per_s(&self) -> T {
        self.rate_per_s
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Discard the trend. Called when the plan changes, because a rate
    /// measured while flying one segment says nothing about the next.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// What the manager decided this cycle.
#[derive(Debug, Clone, Copy)]
pub struct CampaignOutput<T> {
    pub q_cmd: Quat<T>,
    /// The solution in velocity-frame terms, so the caller can rebuild
    /// `q_cmd` against the current velocity direction on every control cycle
    /// rather than holding a stale inertial attitude between solves.
    pub solution: PointingSolution<T>,
    /// Area the plan asked for, m^2.
    pub planned_area_m2: T,
    /// Area actually commanded, after any degradation or power override.
    pub commanded_area_m2: T,
    /// Area the current attitude is producing, m^2.
    pub achieved_area_m2: T,
    /// Index into the plan's segments, or 255 when not executing one.
    pub segment_index: u8,
    /// `fsw_proto` status code, ready for the telemetry frame.
    pub status: u8,
    pub pointing: PointingOutcome,
    /// Cumulative integral of achieved area, cm^2 s, wrapping.
    pub area_time_cm2_s: u32,
    /// True while the manager is deliberately not flying the plan.
    pub degraded: bool,
    /// True when the degrade was decided from the *projection* rather than
    /// from momentum already being high. Reported separately because "we ran
    /// out of wheels" and "we could see we were going to" are different
    /// operational stories, and the ground segment should be able to tell
    /// them apart in the downlink.
    pub degraded_predictively: bool,
    /// Momentum fraction expected at the end of the lookahead horizon.
    pub projected_momentum_fraction: T,
}

/// Executes one campaign at a time.
pub struct CampaignManager<T: Real> {
    pub solver: AreaSolver<T>,
    pub config: CampaignConfig<T>,
    satellite_id: u32,
    plan: Option<UplinkPlan>,
    last_plan_id: Option<u32>,
    last_rejection: Option<CampaignRejection>,
    area_time_cm2_s: u32,
    last_t_ms: Option<u64>,
    degraded: bool,
    degraded_predictively: bool,
    forecast: MomentumForecast<T>,
    /// Safe area, held when there is no plan or the deadman has fired.
    safe_area_m2: T,
}

impl<T: Real> CampaignManager<T> {
    pub fn new(satellite_id: u32, solver: AreaSolver<T>, safe_area_m2: T) -> Self {
        Self {
            solver,
            config: CampaignConfig::default(),
            satellite_id,
            plan: None,
            last_plan_id: None,
            last_rejection: None,
            area_time_cm2_s: 0,
            last_t_ms: None,
            degraded: false,
            degraded_predictively: false,
            forecast: MomentumForecast::default(),
            safe_area_m2,
        }
    }

    pub fn plan(&self) -> Option<&UplinkPlan> {
        self.plan.as_ref()
    }

    pub fn last_rejection(&self) -> Option<CampaignRejection> {
        self.last_rejection
    }

    pub fn area_time_cm2_s(&self) -> u32 {
        self.area_time_cm2_s
    }

    /// Accept an uplinked plan, or refuse it with a reason.
    ///
    /// The message has already passed `UplinkPlan::decode`, so it is
    /// structurally valid and internally consistent. What is checked here is
    /// whether *this vehicle* can fly it.
    pub fn accept(&mut self, plan: UplinkPlan, now_ms: u64) -> Result<(), CampaignRejection> {
        let reject = |m: &mut Self, r: CampaignRejection| {
            m.last_rejection = Some(r);
            Err(r)
        };

        if plan.satellite_id != self.satellite_id {
            return reject(self, CampaignRejection::WrongSatellite);
        }
        if !accepts_plan(self.last_plan_id, &plan) {
            return reject(self, CampaignRejection::StalePlanId);
        }

        let end_ms = plan
            .epoch_ms
            .saturating_add(plan.valid_until_s as u64 * 1000);
        if end_ms <= now_ms {
            return reject(self, CampaignRejection::AlreadyExpired);
        }

        // The check the contract cannot make: the header's area bounds come
        // from `vehicles.json` on the ground, which is an *assumption* about
        // this vehicle. The projected-area geometry is what the vehicle
        // actually has. If they disagree, this is where it surfaces.
        for (i, seg) in plan.segments().iter().enumerate() {
            let area = T::lit(seg.area_cm2 as f64 / 10_000.0);
            if !self.solver.geometry.is_achievable(area) {
                return reject(
                    self,
                    CampaignRejection::AreaUnreachable {
                        segment: i as u8,
                        requested_cm2: seg.area_cm2,
                    },
                );
            }
        }

        self.last_plan_id = Some(plan.plan_id);
        self.plan = Some(plan);
        self.last_rejection = None;
        self.degraded = false;
        self.degraded_predictively = false;
        // A momentum trend measured while flying the previous plan says
        // nothing about this one, and carrying it over would let an old
        // segment's disturbance degrade a new segment's first minutes.
        self.forecast.reset();
        Ok(())
    }

    /// Cancel whatever is running and revert to the safe area.
    pub fn cancel(&mut self) {
        self.forecast.reset();
        self.plan = None;
        self.degraded = false;
    }

    /// Accumulate area-time. **Call this every control cycle.**
    ///
    /// Deliberately separate from [`CampaignManager::update`], which solves
    /// the pointing problem and is budgeted at once per minute. The integral
    /// is not: displacement depends on the area the vehicle *actually held*,
    /// continuously, and sampling it at the solver's cadence would miss
    /// everything that happened in between — including the slews.
    ///
    /// Folding the two together is a mistake worth naming, because it fails
    /// silently: the counter simply reads low, and on the ground that is
    /// indistinguishable from a campaign that under-delivered.
    pub fn accumulate(&mut self, t_ms: u64, achieved_area_m2: T) {
        if let Some(prev) = self.last_t_ms {
            let dt_ms = t_ms.saturating_sub(prev);
            // A gap means a reset or a mode change; integrating across it
            // would invent area-time the vehicle never flew.
            if dt_ms > 0 && dt_ms <= 10_000 {
                let dt_s = T::lit(dt_ms as f64 / 1000.0);
                let contribution = achieved_area_m2 * dt_s * T::lit(10_000.0);
                let counts = contribution.to_f64().unwrap_or(0.0).max(0.0) as u32;
                self.area_time_cm2_s = self.area_time_cm2_s.wrapping_add(counts);
            }
        }
        self.last_t_ms = Some(t_ms);
    }

    /// Solve for the commanded attitude.
    ///
    /// Budgeted at once per minute; [`CampaignManager::accumulate`] runs every
    /// cycle. `momentum_fraction` is the worst-axis fraction of wheel storage
    /// in use, and is what drives degradation.
    pub fn update(
        &mut self,
        t_ms: u64,
        ctx: &PointingContext<T>,
        momentum_fraction: T,
    ) -> CampaignOutput<T> {
        // Segment lookup and the deadman, both against the plan's own epoch.
        let (planned_area, segment_index, expired) = match &self.plan {
            None => (self.safe_area_m2, 0xFF, false),
            Some(p) => {
                let elapsed_ms = t_ms.saturating_sub(p.epoch_ms);
                let t_s = (elapsed_ms / 1000) as u32;
                if p.is_expired(t_s) {
                    // A campaign that is never cancelled expires safely on its
                    // own. This is the property that stops a lost link
                    // stranding the vehicle in a high-drag attitude.
                    (self.safe_area_m2, 0xFF, true)
                } else {
                    match p.segment_at(t_s) {
                        Some((i, seg)) => (T::lit(seg.area_cm2 as f64 / 10_000.0), i as u8, false),
                        // Between segments, or before the first: hold safe.
                        None => (self.safe_area_m2, 0xFF, false),
                    }
                }
            }
        };

        // --- degradation, with hysteresis and a look ahead -----------------
        self.forecast.observe(t_ms, momentum_fraction);
        let projected = self.forecast.project(self.config.lookahead_s);

        // Only trust a projection built from enough evidence, and only when a
        // lookahead was asked for. Both guards matter: a rate estimated from a
        // couple of cycles is noise, and acting on noise degrades plans that
        // were never in trouble, which costs area-time for nothing.
        let forecast_usable = self.config.lookahead_s > T::zero()
            && self.forecast.samples() >= self.config.forecast_min_samples;
        let predicted_trouble = forecast_usable && projected > self.config.degrade_above;

        if momentum_fraction > self.config.degrade_above {
            self.degraded = true;
            self.degraded_predictively = false;
        } else if predicted_trouble {
            // Still inside budget, but not for long enough to matter. Degrade
            // while degrading can still change the outcome.
            self.degraded = true;
            self.degraded_predictively = true;
        } else if momentum_fraction < self.config.resume_below && !predicted_trouble {
            // Resume needs *both*: low now and not heading back up. Without the
            // second condition a vehicle whose momentum is falling through the
            // resume threshold on its way to saturating again would resume,
            // re-load the wheels, and oscillate.
            self.degraded = false;
            self.degraded_predictively = false;
        }

        let commanded_area = if self.degraded && segment_index != 0xFF {
            // Back off toward the minimum-area attitude. Less extreme
            // attitude, less gravity-gradient torque, and the wheels get a
            // chance to be emptied.
            let lo = self.solver.geometry.min_area();
            planned_area + (lo - planned_area) * self.config.degrade_fraction
        } else {
            planned_area
        };

        let solution = self.solver.solve(commanded_area, ctx);

        // --- achieved area, from the attitude actually held ----------------
        // Uses the *estimated* attitude, because that is all flight software
        // has. The simulator compares against truth separately; the difference
        // between the two is the estimator's contribution to campaign error.
        let achieved = self
            .solver
            .geometry
            .area_body(ctx.q_current.rotate_inv(ctx.v_hat_teme));

        let status = if self.plan.is_none() {
            STATUS_NO_PLAN
        } else if expired {
            STATUS_REVERTED
        } else if self.degraded || solution.outcome == PointingOutcome::AreaOverriddenForPower {
            STATUS_DEGRADED
        } else {
            STATUS_NOMINAL
        };

        CampaignOutput {
            q_cmd: solution.q_cmd,
            solution,
            planned_area_m2: planned_area,
            commanded_area_m2: commanded_area,
            achieved_area_m2: achieved,
            segment_index,
            status,
            pointing: solution.outcome,
            area_time_cm2_s: self.area_time_cm2_s,
            degraded: self.degraded,
            degraded_predictively: self.degraded_predictively,
            projected_momentum_fraction: projected,
        }
    }

    /// Read-only view of the momentum trend, for telemetry and tests.
    pub fn forecast(&self) -> &MomentumForecast<T> {
        &self.forecast
    }

    /// Planned area-time over the whole campaign, cm^2 s — what the ground
    /// will compare the downlinked counter against.
    pub fn planned_area_time_cm2_s(&self) -> u64 {
        self.plan
            .as_ref()
            .map(|p| p.planned_area_time_cm2_s())
            .unwrap_or(0)
    }

    /// Last solved pointing solution's diagnostics, for callers that want more
    /// than [`CampaignOutput`] carries.
    pub fn resolve(&self, area: T, ctx: &PointingContext<T>) -> PointingSolution<T> {
        self.solver.solve(area, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::AreaModel;
    use crate::linalg::Vec3;
    use fsw_proto::uplink::UplinkSegment;
    use fsw_proto::MODE_HOLD_AREA;

    const SAT: u32 = 62678;
    const EPOCH: u64 = 1_772_323_200_000;

    fn manager() -> CampaignManager<f64> {
        let solver = AreaSolver::new(
            AreaModel::<f64>::superdove_3u(),
            Vec3::new(0.041, 0.053, 0.019),
        );
        CampaignManager::new(SAT, solver, 0.038)
    }

    fn ctx() -> PointingContext<f64> {
        PointingContext {
            v_hat_teme: Vec3::new(0.0, 1.0, 0.0),
            sun_teme: Vec3::new(1.0, 0.0, 0.0),
            eclipsed: false,
            station_teme: None,
            wheel_momentum: Vec3::zero(),
            q_current: Quat::identity(),
            nadir_teme: Vec3::new(-1.0, 0.0, 0.0),
            radius_m: 6.878e6,
            battery_soc: 1.0,
        }
    }

    fn plan_with(segments: &[UplinkSegment], plan_id: u32) -> UplinkPlan {
        let end = segments
            .iter()
            .map(|s| s.start_s + s.duration_s)
            .max()
            .unwrap_or(0);
        UplinkPlan::from_parts(
            SAT,
            plan_id,
            EPOCH,
            0,
            end + 3600,
            200,
            1000,
            380,
            0,
            0,
            segments,
        )
        .expect("valid plan")
    }

    #[test]
    fn accepts_a_well_formed_plan() {
        let mut m = manager();
        let p = plan_with(
            &[UplinkSegment {
                start_s: 0,
                duration_s: 3600,
                area_cm2: 1000,
                mode: MODE_HOLD_AREA,
            }],
            1,
        );
        assert!(m.accept(p, EPOCH).is_ok());
        assert!(m.plan().is_some());
    }

    #[test]
    fn refuses_a_replayed_plan_id() {
        let mut m = manager();
        let seg = [UplinkSegment {
            start_s: 0,
            duration_s: 3600,
            area_cm2: 1000,
            mode: MODE_HOLD_AREA,
        }];
        m.accept(plan_with(&seg, 5), EPOCH).expect("first accepted");
        assert_eq!(
            m.accept(plan_with(&seg, 5), EPOCH),
            Err(CampaignRejection::StalePlanId)
        );
        assert_eq!(
            m.accept(plan_with(&seg, 4), EPOCH),
            Err(CampaignRejection::StalePlanId)
        );
    }

    #[test]
    fn refuses_a_plan_for_another_satellite() {
        let mut m = manager();
        let p = UplinkPlan::from_parts(
            99999,
            1,
            EPOCH,
            0,
            7200,
            200,
            1000,
            380,
            0,
            0,
            &[UplinkSegment {
                start_s: 0,
                duration_s: 3600,
                area_cm2: 1000,
                mode: MODE_HOLD_AREA,
            }],
        )
        .expect("valid");
        assert_eq!(m.accept(p, EPOCH), Err(CampaignRejection::WrongSatellite));
    }

    #[test]
    fn refuses_a_plan_whose_window_has_closed() {
        let mut m = manager();
        let p = plan_with(
            &[UplinkSegment {
                start_s: 0,
                duration_s: 3600,
                area_cm2: 1000,
                mode: MODE_HOLD_AREA,
            }],
            1,
        );
        let long_after = EPOCH + 100 * 86_400_000;
        assert_eq!(
            m.accept(p, long_after),
            Err(CampaignRejection::AlreadyExpired)
        );
    }

    /// The refusal the contract cannot make. A plan built from wrong vehicle
    /// properties passes every check in the message and is still unflyable.
    #[test]
    fn refuses_an_area_no_attitude_can_produce() {
        let mut m = manager();
        // 0.4 m^2: inside a u16, and the header says the bounds allow it, but
        // this vehicle's geometry tops out near 0.100 m^2.
        let p = UplinkPlan::from_parts(
            SAT,
            1,
            EPOCH,
            0,
            7200,
            100,
            4000,
            380,
            0,
            0,
            &[UplinkSegment {
                start_s: 0,
                duration_s: 3600,
                area_cm2: 4000,
                mode: MODE_HOLD_AREA,
            }],
        )
        .expect("structurally valid");
        let err = m.accept(p, EPOCH).expect_err("must refuse");
        assert_eq!(err.reason(), "area_unreachable");
        match err {
            CampaignRejection::AreaUnreachable {
                segment,
                requested_cm2,
            } => {
                assert_eq!(segment, 0);
                assert_eq!(requested_cm2, 4000);
            }
            other => panic!("wrong rejection: {other:?}"),
        }
    }

    #[test]
    fn holds_the_safe_area_with_no_plan() {
        let mut m = manager();
        let out = m.update(EPOCH, &ctx(), 0.0);
        assert_eq!(out.status, STATUS_NO_PLAN);
        assert_eq!(out.segment_index, 0xFF);
        assert!((out.commanded_area_m2 - 0.038).abs() < 1e-9);
    }

    #[test]
    fn sequences_segments_against_absolute_time() {
        let mut m = manager();
        m.accept(
            plan_with(
                &[
                    UplinkSegment {
                        start_s: 0,
                        duration_s: 3600,
                        area_cm2: 1000,
                        mode: MODE_HOLD_AREA,
                    },
                    UplinkSegment {
                        start_s: 3600,
                        duration_s: 3600,
                        area_cm2: 200,
                        mode: MODE_HOLD_AREA,
                    },
                ],
                1,
            ),
            EPOCH,
        )
        .expect("accepted");

        let c = ctx();
        let a = m.update(EPOCH + 1_000, &c, 0.0);
        assert_eq!(a.segment_index, 0);
        assert!((a.planned_area_m2 - 0.100).abs() < 1e-9);

        let b = m.update(EPOCH + 3_700_000, &c, 0.0);
        assert_eq!(b.segment_index, 1);
        assert!((b.planned_area_m2 - 0.020).abs() < 1e-9);
    }

    /// The deadman. A campaign nobody cancels must expire safely by itself.
    #[test]
    fn the_deadman_reverts_to_the_safe_area() {
        let mut m = manager();
        m.accept(
            plan_with(
                &[UplinkSegment {
                    start_s: 0,
                    duration_s: 3600,
                    area_cm2: 1000,
                    mode: MODE_HOLD_AREA,
                }],
                1,
            ),
            EPOCH,
        )
        .expect("accepted");

        let c = ctx();
        let during = m.update(EPOCH + 1_000, &c, 0.0);
        assert_eq!(during.status, STATUS_NOMINAL);

        // Past valid_until (3600 + 3600 s).
        let after = m.update(EPOCH + 8_000_000, &c, 0.0);
        assert_eq!(after.status, STATUS_REVERTED);
        assert!((after.commanded_area_m2 - 0.038).abs() < 1e-9);
    }

    /// The phase 3 headline: saturating wheels degrade the plan, visibly.
    #[test]
    fn saturating_wheels_degrade_the_plan_and_report_it() {
        let mut m = manager();
        m.accept(
            plan_with(
                &[UplinkSegment {
                    start_s: 0,
                    duration_s: 36000,
                    area_cm2: 1000,
                    mode: MODE_HOLD_AREA,
                }],
                1,
            ),
            EPOCH,
        )
        .expect("accepted");
        let c = ctx();

        let healthy = m.update(EPOCH + 1_000, &c, 0.1);
        assert_eq!(healthy.status, STATUS_NOMINAL);
        assert!(!healthy.degraded);
        assert!((healthy.commanded_area_m2 - 0.100).abs() < 1e-9);

        // Wheels nearly full.
        let saturating = m.update(EPOCH + 2_000, &c, 0.85);
        assert_eq!(saturating.status, STATUS_DEGRADED);
        assert!(saturating.degraded);
        assert!(
            saturating.commanded_area_m2 < healthy.commanded_area_m2,
            "degrading must actually reduce the commanded area"
        );
        // The plan is still reported, so the ground can see the gap.
        assert!((saturating.planned_area_m2 - 0.100).abs() < 1e-9);
    }

    #[test]
    fn degradation_has_hysteresis() {
        let mut m = manager();
        m.accept(
            plan_with(
                &[UplinkSegment {
                    start_s: 0,
                    duration_s: 36000,
                    area_cm2: 1000,
                    mode: MODE_HOLD_AREA,
                }],
                1,
            ),
            EPOCH,
        )
        .expect("accepted");
        let c = ctx();

        m.update(EPOCH + 1_000, &c, 0.85);
        // Between the two thresholds: stays degraded rather than chattering.
        let between = m.update(EPOCH + 2_000, &c, 0.65);
        assert!(between.degraded, "should still be degraded at 0.65");
        // Below the resume threshold: recovers.
        let recovered = m.update(EPOCH + 3_000, &c, 0.40);
        assert!(!recovered.degraded);
        assert_eq!(recovered.status, STATUS_NOMINAL);
    }

    /// Displacement depends on the integral and nothing else, so the integral
    /// is what is accumulated.
    #[test]
    fn area_time_accumulates_the_achieved_area() {
        let mut m = manager();
        m.accept(
            plan_with(
                &[UplinkSegment {
                    start_s: 0,
                    duration_s: 3600,
                    area_cm2: 1000,
                    mode: MODE_HOLD_AREA,
                }],
                1,
            ),
            EPOCH,
        )
        .expect("accepted");

        // An attitude with a known area: velocity down +Y gives 0.095.
        let expected_area = 0.095;

        let mut t = EPOCH;
        m.accumulate(t, expected_area);
        for _ in 0..100 {
            t += 100;
            m.accumulate(t, expected_area);
        }
        // 10 s at 0.095 m^2 = 0.95 m^2 s = 9500 cm^2 s.
        let counts = m.area_time_cm2_s();
        let expected = (expected_area * 10.0 * 10_000.0) as u32;
        let err = (counts as f64 - expected as f64).abs() / expected as f64;
        assert!(
            err < 0.02,
            "accumulated {counts}, expected about {expected}"
        );
    }

    #[test]
    fn a_time_gap_does_not_invent_area_time() {
        let mut m = manager();
        m.accumulate(EPOCH, 0.095);
        // An hour later: a reset, not a control cycle.
        m.accumulate(EPOCH + 3_600_000, 0.095);
        assert_eq!(
            m.area_time_cm2_s(),
            0,
            "integrating across a gap would fabricate displacement"
        );
    }

    #[test]
    fn cancelling_reverts_to_safe() {
        let mut m = manager();
        m.accept(
            plan_with(
                &[UplinkSegment {
                    start_s: 0,
                    duration_s: 3600,
                    area_cm2: 1000,
                    mode: MODE_HOLD_AREA,
                }],
                1,
            ),
            EPOCH,
        )
        .expect("accepted");
        m.cancel();
        let out = m.update(EPOCH + 1_000, &ctx(), 0.0);
        assert_eq!(out.status, STATUS_NO_PLAN);
    }
}
