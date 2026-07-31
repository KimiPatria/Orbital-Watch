//! Attitude control: detumble, quaternion tracking, momentum management.
//!
//! # The geometry constraint, stated once
//!
//! A magnetorquer produces torque `T = m x B`. That cross product is zero for
//! any dipole parallel to **B**, so **there is always one axis about which
//! magnetic control has no authority at all**, and it is the field direction,
//! which sweeps around as the orbit progresses.
//!
//! This is not a detail to be tuned away. It is why detumble takes orbits
//! rather than minutes, why momentum dumping has good and bad windows, and —
//! in phase 3 — why "hold maximum drag for eighteen hours" can be genuinely
//! infeasible: gravity gradient torque saturates the wheels and orbital
//! geometry may not offer a dumping window before it does. Every law here
//! computes only the achievable component and reports what it could not do.

use crate::attitude::Quat;
use crate::linalg::Vec3;
use crate::real::Real;

/// Diagonal inertia and mass. Assumed, like every other vehicle property
/// here — see the README's Limitations.
#[derive(Debug, Clone, Copy)]
pub struct MassProperties<T> {
    /// Principal moments about the body axes, kg m^2.
    pub inertia: Vec3<T>,
    pub mass_kg: T,
}

impl<T: Real> Default for MassProperties<T> {
    /// 3U body plus two deployed wings, consistent with the area model in
    /// [`crate::geometry`]: a 0.1 x 0.1 x 0.3 m bus at 4 kg with two 0.5 kg
    /// panels offset along +/-X. Z is the long axis and therefore the minimum
    /// inertia axis, which is what makes gravity-gradient torque prefer to
    /// swing it toward nadir.
    fn default() -> Self {
        Self {
            inertia: Vec3::new(T::lit(0.041), T::lit(0.053), T::lit(0.019)),
            mass_kg: T::lit(5.0),
        }
    }
}

impl<T: Real> MassProperties<T> {
    #[inline]
    pub fn angular_momentum(&self, omega: Vec3<T>) -> Vec3<T> {
        Vec3::new(
            self.inertia.x * omega.x,
            self.inertia.y * omega.y,
            self.inertia.z * omega.z,
        )
    }
}

/// Reaction wheel cluster limits. Three orthogonal wheels aligned with the
/// body axes — no redundancy, because a failed-wheel study is not in scope and
/// pretending otherwise would add a pseudo-inverse that never gets exercised.
#[derive(Debug, Clone, Copy)]
pub struct WheelLimits<T> {
    /// Peak torque per axis, N m.
    pub max_torque: T,
    /// Momentum storage per axis, N m s.
    pub max_momentum: T,
}

impl<T: Real> Default for WheelLimits<T> {
    fn default() -> Self {
        Self {
            max_torque: T::lit(1.0e-3),
            max_momentum: T::lit(0.02),
        }
    }
}

impl<T: Real> WheelLimits<T> {
    /// Fraction of storage in use, on the worst axis. Phase 3's feasibility
    /// check is written against this: the plan degrades before it reaches 1.0,
    /// not after.
    pub fn saturation_fraction(&self, momentum: Vec3<T>) -> T {
        let m = momentum.abs();
        m.x.max(m.y).max(m.z) / self.max_momentum
    }
}

/// Magnetorquer limits.
#[derive(Debug, Clone, Copy)]
pub struct TorquerLimits<T> {
    /// Peak dipole per axis, A m^2.
    pub max_dipole: T,
}

impl<T: Real> Default for TorquerLimits<T> {
    fn default() -> Self {
        Self {
            max_dipole: T::lit(0.2),
        }
    }
}

// ------------------------------------------------------------- interleave ---

/// Where in the torquer duty cycle the control loop currently is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TorquerPhase {
    /// Torquers energised.
    Driving,
    /// Torquers off, field still collapsing. Nothing may be sampled.
    Settling,
    /// Torquers off and settled: the magnetometer reading is trustworthy.
    Sampling,
}

/// Magnetometer / magnetorquer interleave.
///
/// # Why this exists
///
/// A magnetorquer driven at 0.2 A m^2 produces a field at the magnetometer
/// vastly larger than the 30 microtesla it is trying to measure. Sampling
/// while the torquers are energised does not give a slightly noisy reading; it
/// gives a reading dominated by the spacecraft's own dipole, pointing wherever
/// the controller last commanded. Feeding that to the estimator closes a
/// positive feedback loop between the controller and its own attitude estimate.
///
/// So the loop interleaves: drive, cut, wait for the field to collapse,
/// sample, resume. **The cost is real and is not idealised away here** — the
/// torquers are off for 30% of every cycle, so the achievable magnetic torque
/// is 70% of the nameplate figure, and [`duty`](Self::duty) is what the
/// control laws multiply by. Detumble takes correspondingly longer.
#[derive(Debug, Clone, Copy)]
pub struct TorquerInterleave {
    pub period_ms: u32,
    pub drive_ms: u32,
    pub settle_ms: u32,
}

impl Default for TorquerInterleave {
    /// A 100 ms control period: 70 ms driving, 20 ms settling, 10 ms sampling.
    ///
    /// The settle time is set by the torquer coil's L/R time constant and the
    /// magnetometer's own recovery, both of order a few milliseconds; 20 ms is
    /// a conservative multiple. The sample window is one magnetometer
    /// conversion.
    fn default() -> Self {
        Self {
            period_ms: 100,
            drive_ms: 70,
            settle_ms: 20,
        }
    }
}

impl TorquerInterleave {
    /// Phase at `t_ms` of absolute mission time.
    pub fn phase(&self, t_ms: u64) -> TorquerPhase {
        let within = (t_ms % self.period_ms as u64) as u32;
        if within < self.drive_ms {
            TorquerPhase::Driving
        } else if within < self.drive_ms + self.settle_ms {
            TorquerPhase::Settling
        } else {
            TorquerPhase::Sampling
        }
    }

    /// Is a magnetometer sample taken now usable?
    #[inline]
    pub fn magnetometer_valid(&self, t_ms: u64) -> bool {
        self.phase(t_ms) == TorquerPhase::Sampling
    }

    /// Fraction of each period the torquers are actually energised.
    ///
    /// Control laws scale their achievable torque by this. Forgetting to would
    /// make the controller believe it has 43% more magnetic authority than it
    /// does, which shows up as a detumble that misses its deadline for no
    /// visible reason.
    #[inline]
    pub fn duty<T: Real>(&self) -> T {
        T::lit(self.drive_ms as f64 / self.period_ms as f64)
    }
}

// ---------------------------------------------------------------- detumble ---

/// B-dot detumble: magnetorquers only, no attitude knowledge required.
///
/// Commands `m = -k dB/dt / |B|`. Since the body-frame field derivative of a
/// slowly varying inertial field is `-omega x B`, the resulting torque works
/// out to `-k |B| omega_perp` — it damps whatever component of the body rate
/// is perpendicular to the field, and nothing about the parallel component.
/// Over an orbit the field direction sweeps, so every axis gets damped
/// eventually. That is why the requirement is stated in orbits.
///
/// Deliberately does not use the gyro or the estimator: this is the mode that
/// has to work when the spacecraft is tumbling too fast for the filter to have
/// converged, which is exactly when nothing else can be trusted.
#[derive(Debug, Clone, Copy)]
pub struct BDotDetumble<T> {
    pub gain: T,
    last_b: Option<Vec3<T>>,
    last_t_ms: u64,
}

impl<T: Real> Default for BDotDetumble<T> {
    fn default() -> Self {
        Self {
            gain: T::lit(4.0e4),
            last_b: None,
            last_t_ms: 0,
        }
    }
}

impl<T: Real> BDotDetumble<T> {
    pub fn new(gain: T) -> Self {
        Self {
            gain,
            last_b: None,
            last_t_ms: 0,
        }
    }

    /// Forget the previous sample. Call on mode entry so a stale field from
    /// minutes ago cannot produce an enormous spurious derivative.
    pub fn reset(&mut self) {
        self.last_b = None;
    }

    /// Commanded dipole, A m^2, from a fresh magnetometer sample.
    ///
    /// Returns zero on the first call and whenever the sample spacing is
    /// unusable, rather than differentiating against nothing.
    pub fn update(&mut self, b_body: Vec3<T>, t_ms: u64, limits: &TorquerLimits<T>) -> Vec3<T> {
        let previous = self.last_b.replace(b_body);
        let dt_ms = t_ms.saturating_sub(self.last_t_ms);
        self.last_t_ms = t_ms;

        let Some(prev) = previous else {
            return Vec3::zero();
        };
        // A gap means a missed cycle or a mode change; differentiating across
        // it would produce a large bogus command.
        if dt_ms == 0 || dt_ms > 2_000 {
            return Vec3::zero();
        }
        let dt = T::lit(dt_ms as f64 / 1000.0);
        let b_norm = b_body.norm();
        if b_norm <= T::lit(1e-12) {
            return Vec3::zero();
        }

        let b_dot = (b_body - prev) / dt;
        let m = b_dot * (-self.gain / b_norm);
        clamp_per_axis(m, limits.max_dipole)
    }
}

// ------------------------------------------------------------- wheel control ---

/// What the controller decided, including what it could not do.
#[derive(Debug, Clone, Copy)]
pub struct ControlOutput<T> {
    /// Wheel torque command, body frame, N m. Already saturated.
    pub wheel_torque: Vec3<T>,
    /// Magnetorquer dipole command, body frame, A m^2. Already saturated and
    /// already scaled by the interleave duty cycle.
    pub dipole: Vec3<T>,
    /// True if the wheel command hit its torque limit on any axis.
    pub wheel_torque_saturated: bool,
    /// Fraction of wheel momentum storage in use, worst axis.
    pub momentum_fraction: T,
    /// Angle to the commanded attitude, radians.
    pub attitude_error_rad: T,
}

/// Quaternion-tracking controller for the reaction wheels.
///
/// Proportional on the error quaternion's vector part, derivative on the rate
/// error, plus the gyroscopic feedforward `omega x (I omega + h_wheels)` that
/// would otherwise appear as a steady tracking error whenever the vehicle is
/// slewing with stored momentum.
#[derive(Debug, Clone, Copy)]
pub struct AttitudeController<T> {
    pub mass: MassProperties<T>,
    pub wheels: WheelLimits<T>,
    pub torquers: TorquerLimits<T>,
    /// Closed-loop natural frequency, rad/s.
    pub bandwidth: T,
    /// Damping ratio.
    pub damping: T,
    /// Momentum dumping gain, 1/s.
    pub dump_gain: T,
    /// Start dumping above this fraction of storage.
    pub dump_threshold: T,
}

impl<T: Real> Default for AttitudeController<T> {
    fn default() -> Self {
        Self {
            mass: MassProperties::default(),
            wheels: WheelLimits::default(),
            torquers: TorquerLimits::default(),
            // 0.06 rad/s gives a ~25 s settling time, comfortably slower than
            // the 10 Hz loop and comfortably faster than the orbit.
            bandwidth: T::lit(0.06),
            damping: T::lit(0.8),
            dump_gain: T::lit(0.4),
            dump_threshold: T::lit(0.15),
        }
    }
}

impl<T: Real> AttitudeController<T> {
    /// One control cycle.
    ///
    /// `q_est` and `omega_est` come from the estimator; `q_cmd` is the target
    /// attitude; `wheel_momentum` is the current stored momentum; `b_body` is
    /// the last *valid* magnetometer sample (see [`TorquerInterleave`]), or
    /// `None` if the current sample was taken while the torquers were live.
    /// Hold an inertially fixed attitude. Equivalent to [`Self::track`] with a
    /// zero commanded rate.
    pub fn update(
        &self,
        q_est: Quat<T>,
        omega_est: Vec3<T>,
        q_cmd: Quat<T>,
        wheel_momentum: Vec3<T>,
        b_body: Option<Vec3<T>>,
        interleave: &TorquerInterleave,
    ) -> ControlOutput<T> {
        self.track(
            q_est,
            omega_est,
            q_cmd,
            Vec3::zero(),
            wheel_momentum,
            b_body,
            interleave,
        )
    }

    /// Track a *moving* commanded attitude.
    ///
    /// # Why the feedforward rate is not optional
    ///
    /// A drag campaign's commanded attitude is defined relative to the
    /// velocity vector, which rotates at orbital rate — about 3.8 degrees per
    /// minute for this orbit. That is a **ramp** input, and proportional-
    /// derivative control has an irreducible steady-state error to a ramp:
    /// roughly `omega_cmd / (2 zeta omega_n)`, which for these gains is a few
    /// degrees of permanent lag.
    ///
    /// A few degrees sounds harmless and is not. Projected area is a
    /// stationary point at maximum drag, so an attitude error there costs
    /// almost nothing — but near *minimum* area the vehicle is on the steep
    /// part of the curve, and four degrees of lag was measured as a **30%
    /// area error** on a 0.02 m^2 command. Feeding the known commanded rate
    /// forward removes the lag rather than trying to out-gain it.
    #[allow(clippy::too_many_arguments)]
    pub fn track(
        &self,
        q_est: Quat<T>,
        omega_est: Vec3<T>,
        q_cmd: Quat<T>,
        omega_cmd_body: Vec3<T>,
        wheel_momentum: Vec3<T>,
        b_body: Option<Vec3<T>>,
        interleave: &TorquerInterleave,
    ) -> ControlOutput<T> {
        // Error rotation, canonicalised so the controller always takes the
        // short way round. Without that, a sign flip in the error quaternion
        // commands a 300-degree slew to reach an attitude 60 degrees away.
        let q_err = q_est.error_to(q_cmd);
        let err_vec = q_err.vec();
        let attitude_error_rad = q_err.to_rotation_vector().norm();

        // Gains from the inertia so all three axes get the same closed-loop
        // response despite differing by a factor of three in inertia. The
        // factor of two on kp is because the error quaternion's vector part is
        // half the rotation angle for small errors.
        let wn = self.bandwidth;
        let two = T::lit(2.0);
        let i = self.mass.inertia;
        let kp = Vec3::new(
            two * i.x * wn * wn,
            two * i.y * wn * wn,
            two * i.z * wn * wn,
        );
        let kd = Vec3::new(
            two * i.x * self.damping * wn,
            two * i.y * self.damping * wn,
            two * i.z * self.damping * wn,
        );

        // Damp the rate *error*, not the rate. With a stationary target the
        // two are the same; with a target rotating at orbital rate they differ
        // by exactly the lag this is here to remove.
        let rate_err = omega_est - omega_cmd_body;
        let mut torque = Vec3::new(
            kp.x * err_vec.x - kd.x * rate_err.x,
            kp.y * err_vec.y - kd.y * rate_err.y,
            kp.z * err_vec.z - kd.z * rate_err.z,
        );

        // Gyroscopic feedforward. `h_total` includes the wheels because the
        // stored momentum is part of the body's angular momentum whether the
        // controller acknowledges it or not.
        let h_total = self.mass.angular_momentum(omega_est) + wheel_momentum;
        torque += omega_est.cross(h_total);

        let saturated = torque.abs().x > self.wheels.max_torque
            || torque.abs().y > self.wheels.max_torque
            || torque.abs().z > self.wheels.max_torque;
        let wheel_torque = clamp_per_axis(torque, self.wheels.max_torque);

        let momentum_fraction = self.wheels.saturation_fraction(wheel_momentum);
        let dipole = match b_body {
            Some(b) if momentum_fraction > self.dump_threshold => {
                self.dump_dipole(wheel_momentum, b, interleave.duty::<T>())
            }
            _ => Vec3::zero(),
        };

        ControlOutput {
            wheel_torque,
            dipole,
            wheel_torque_saturated: saturated,
            momentum_fraction,
            attitude_error_rad,
        }
    }

    /// Cross-product momentum dumping.
    ///
    /// The torque we want is `T = -k h`. A torquer can only deliver
    /// `T = m x B`, so the dipole that gets closest is
    /// `m = (B x T) / |B|^2`, which delivers exactly the component of `T`
    /// perpendicular to **B** and nothing parallel to it.
    ///
    /// The consequence is worth stating plainly: **when the stored momentum is
    /// nearly parallel to the field, this returns almost nothing**, and the
    /// right response is to wait for the geometry to improve rather than to
    /// raise the gain. Phase 3's feasibility logic depends on that being
    /// honest.
    pub fn dump_dipole(&self, wheel_momentum: Vec3<T>, b_body: Vec3<T>, duty: T) -> Vec3<T> {
        let b2 = b_body.norm_squared();
        if b2 <= T::lit(1e-24) {
            return Vec3::zero();
        }
        let t_desired = wheel_momentum * (-self.dump_gain);
        let m = b_body.cross(t_desired) / b2;
        // The torquers are only energised for part of each cycle, so the
        // commanded dipole has to be larger to deliver the same average
        // torque -- up to the hardware limit, which is where the interleave
        // genuinely costs authority.
        let compensated = if duty > T::lit(0.01) { m / duty } else { m };
        clamp_per_axis(compensated, self.torquers.max_dipole)
    }

    /// Torque a dipole would actually produce in a given field.
    ///
    /// Useful to the campaign manager: the difference between this and the
    /// requested torque is the authority the geometry is denying right now.
    #[inline]
    pub fn achievable_torque(&self, dipole: Vec3<T>, b_body: Vec3<T>, duty: T) -> Vec3<T> {
        dipole.cross(b_body) * duty
    }
}

/// Saturate each component independently.
///
/// Per-axis rather than by magnitude because the actuators are per-axis: a
/// magnitude clamp would report a feasible command that no single wheel can
/// deliver.
#[inline]
pub fn clamp_per_axis<T: Real>(v: Vec3<T>, limit: T) -> Vec3<T> {
    Vec3::new(
        v.x.max(-limit).min(limit),
        v.y.max(-limit).min(limit),
        v.z.max(-limit).min(limit),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_phases_partition_the_period() {
        let il = TorquerInterleave::default();
        assert_eq!(il.phase(0), TorquerPhase::Driving);
        assert_eq!(il.phase(69), TorquerPhase::Driving);
        assert_eq!(il.phase(70), TorquerPhase::Settling);
        assert_eq!(il.phase(89), TorquerPhase::Settling);
        assert_eq!(il.phase(90), TorquerPhase::Sampling);
        assert_eq!(il.phase(99), TorquerPhase::Sampling);
        // And it repeats.
        assert_eq!(il.phase(100), TorquerPhase::Driving);
        assert_eq!(il.phase(1_000_190), TorquerPhase::Sampling);
    }

    #[test]
    fn magnetometer_is_only_valid_when_the_torquers_are_off_and_settled() {
        let il = TorquerInterleave::default();
        for t in 0..100u64 {
            let valid = il.magnetometer_valid(t);
            assert_eq!(valid, t >= 90, "t={t}");
        }
    }

    #[test]
    fn duty_cycle_is_the_fraction_actually_driving() {
        let il = TorquerInterleave::default();
        let d: f64 = il.duty();
        assert!((d - 0.7).abs() < 1e-12);
    }

    /// The sign that matters: B-dot must oppose the rotation, not feed it.
    #[test]
    fn bdot_produces_a_torque_opposing_the_body_rate() {
        let limits = TorquerLimits::<f64>::default();
        let mut bdot = BDotDetumble::default();
        let omega = Vec3::new(0.0, 0.0, 0.3);
        let b0 = Vec3::new(3.0e-5, 0.0, 0.0);

        // Field seen in a body frame rotating at `omega`: B_body rotates the
        // other way.
        let mut q = Quat::<f64>::identity();
        let dt = 0.1;
        let mut last_torque = Vec3::zero();
        for step in 0..5 {
            let t_ms = (step as u64) * 100;
            let b_body = q.rotate_inv(b0);
            let m = bdot.update(b_body, t_ms, &limits);
            last_torque = m.cross(b_body);
            q = q.integrate(omega, dt);
        }
        // Torque about +Z must be negative: it has to remove the rotation.
        assert!(
            last_torque.z < 0.0,
            "B-dot torque must oppose the rate, got z={}",
            last_torque.z
        );
    }

    #[test]
    fn bdot_is_silent_without_a_previous_sample_or_across_a_gap() {
        let limits = TorquerLimits::<f64>::default();
        let mut bdot = BDotDetumble::default();
        let b = Vec3::new(3.0e-5, 1.0e-5, 0.0);
        assert_eq!(bdot.update(b, 0, &limits), Vec3::zero());
        // A ten-second gap is a missed mode, not a derivative.
        assert_eq!(bdot.update(b * 2.0, 10_000, &limits), Vec3::zero());
    }

    #[test]
    fn dumping_removes_momentum_perpendicular_to_the_field_and_admits_the_rest() {
        let c = AttitudeController::<f64>::default();
        let b = Vec3::new(0.0, 0.0, 3.0e-5);

        // Momentum perpendicular to B: dumping should oppose it.
        let h_perp = Vec3::new(0.01, 0.0, 0.0);
        let m = c.dump_dipole(h_perp, b, 1.0);
        let torque = m.cross(b);
        assert!(
            torque.x < 0.0,
            "torque should oppose the stored momentum, got {torque:?}"
        );

        // Momentum parallel to B: no authority at all, and the law says so
        // rather than pretending.
        let h_par = Vec3::new(0.0, 0.0, 0.01);
        let m_par = c.dump_dipole(h_par, b, 1.0);
        assert!(
            m_par.norm() < 1e-12,
            "no dipole can torque about B; got {m_par:?}"
        );
    }

    #[test]
    fn controller_drives_toward_the_commanded_attitude() {
        let c = AttitudeController::<f64>::default();
        let il = TorquerInterleave::default();
        // 10 degrees of error about +X.
        let q_est = Quat::identity();
        let q_cmd = Quat::from_axis_angle(Vec3::unit_x(), 10.0f64.to_radians());
        let out = c.update(q_est, Vec3::zero(), q_cmd, Vec3::zero(), None, &il);
        assert!(
            out.wheel_torque.x > 0.0,
            "torque should be positive about +X to close a +X error"
        );
        assert!((out.attitude_error_rad - 10.0f64.to_radians()).abs() < 1e-9);
    }

    #[test]
    fn controller_takes_the_short_way_round() {
        let c = AttitudeController::<f64>::default();
        let il = TorquerInterleave::default();
        // 350 degrees about +X is 10 degrees about -X.
        let q_cmd = Quat::from_axis_angle(Vec3::unit_x(), 350.0f64.to_radians());
        let out = c.update(
            Quat::identity(),
            Vec3::zero(),
            q_cmd,
            Vec3::zero(),
            None,
            &il,
        );
        assert!(
            out.wheel_torque.x < 0.0,
            "should slew the short way (negative X), got {}",
            out.wheel_torque.x
        );
        assert!(out.attitude_error_rad < 11.0f64.to_radians());
    }

    /// Saturation is a rate problem, not an angle problem.
    ///
    /// At a 0.06 rad/s bandwidth even a 180-degree error only asks for about
    /// 0.4 mN m, well inside the wheels. What actually saturates them is
    /// arriving with residual body rate -- handing over from detumble before
    /// B-dot has finished, which is exactly when it happens in practice.
    #[test]
    fn wheel_torque_saturates_on_high_rate_and_reports_it() {
        let c = AttitudeController::<f64>::default();
        let il = TorquerInterleave::default();
        let omega = Vec3::new(0.0, 1.0, 0.0);
        let out = c.update(
            Quat::identity(),
            omega,
            Quat::identity(),
            Vec3::zero(),
            None,
            &il,
        );
        assert!(
            out.wheel_torque_saturated,
            "1 rad/s should exceed the wheels"
        );
        assert!(out.wheel_torque.abs().y <= c.wheels.max_torque + 1e-15);
        assert!(
            out.wheel_torque.y < 0.0,
            "torque must oppose the rate, got {}",
            out.wheel_torque.y
        );
    }

    /// The complement: a large *angle* at rest stays inside the actuators,
    /// which is what makes the slew smooth rather than bang-bang.
    #[test]
    fn a_large_angle_at_rest_does_not_saturate() {
        let c = AttitudeController::<f64>::default();
        let il = TorquerInterleave::default();
        let q_cmd = Quat::from_axis_angle(Vec3::unit_y(), 3.0);
        let out = c.update(
            Quat::identity(),
            Vec3::zero(),
            q_cmd,
            Vec3::zero(),
            None,
            &il,
        );
        assert!(!out.wheel_torque_saturated);
    }

    #[test]
    fn dumping_only_engages_above_the_threshold() {
        let c = AttitudeController::<f64>::default();
        let il = TorquerInterleave::default();
        let b = Some(Vec3::new(3.0e-5, 0.0, 0.0));
        let low = Vec3::new(0.0, 0.001, 0.0); // 5% of storage
        let high = Vec3::new(0.0, 0.015, 0.0); // 75% of storage
        let out_low = c.update(
            Quat::identity(),
            Vec3::zero(),
            Quat::identity(),
            low,
            b,
            &il,
        );
        let out_high = c.update(
            Quat::identity(),
            Vec3::zero(),
            Quat::identity(),
            high,
            b,
            &il,
        );
        assert_eq!(out_low.dipole, Vec3::zero());
        assert!(out_high.dipole.norm() > 0.0);
    }

    #[test]
    fn no_dumping_without_a_valid_magnetometer_sample() {
        let c = AttitudeController::<f64>::default();
        let il = TorquerInterleave::default();
        let high = Vec3::new(0.0, 0.015, 0.0);
        let out = c.update(
            Quat::identity(),
            Vec3::zero(),
            Quat::identity(),
            high,
            None,
            &il,
        );
        assert_eq!(
            out.dipole,
            Vec3::zero(),
            "commanding torquers from a corrupted sample is the loop this avoids"
        );
    }
}
