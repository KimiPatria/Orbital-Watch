//! The closed loop: physics, sensors, flight software, actuators.
//!
//! # Rates
//!
//! The physics integrates at 100 Hz and the flight computer runs at 10 Hz,
//! which is the rate the phase 1 plan commits to. The ten-to-one ratio is what
//! lets the magnetorquer interleave be *simulated* rather than asserted: the
//! 100 ms control period is divided into 70 ms driving, 20 ms settling and
//! 10 ms sampling, and each of those lands on a distinct integration step.
//!
//! # Sensor latency is real
//!
//! The magnetometer is sampled at the end of a cycle, in the sampling window,
//! and is therefore not available to the control law until the *next* cycle.
//! That one-cycle delay is modelled rather than elided, because pretending a
//! sample is available in the cycle it was taken is how a simulated controller
//! ends up more stable than the real one.

use crate::dynamics::{self, AttitudeState, VehicleModel};
use crate::faults::FaultInjector;
use crate::orbit::Orbit;
use crate::sensors::SensorSuite;
use fsw_core::attitude::Quat;
use fsw_core::linalg::Vec3;
use fsw_core::modes::{FlightComputer, Mode};
use fsw_core::real::Real;

/// Physics integration step, seconds.
pub const PHYSICS_DT: f64 = 0.01;
/// Flight computer period, seconds.
pub const CONTROL_DT: f64 = 0.1;
/// Physics steps per control cycle.
const SUBSTEPS: u32 = 10;

fn to_f<T: Real>(v: Vec3<f64>) -> Vec3<T> {
    Vec3::new(T::lit(v.x), T::lit(v.y), T::lit(v.z))
}

fn to_f64<T: Real>(v: Vec3<T>) -> Vec3<f64> {
    Vec3::new(
        v.x.to_f64().unwrap_or(0.0),
        v.y.to_f64().unwrap_or(0.0),
        v.z.to_f64().unwrap_or(0.0),
    )
}

fn quat_to_f64<T: Real>(q: Quat<T>) -> Quat<f64> {
    Quat::new(
        q.w.to_f64().unwrap_or(1.0),
        q.x.to_f64().unwrap_or(0.0),
        q.y.to_f64().unwrap_or(0.0),
        q.z.to_f64().unwrap_or(0.0),
    )
}

/// One recorded control cycle.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    pub t_s: f64,
    pub mode: Mode,
    /// True attitude, body -> TEME. Only the simulator knows this.
    pub q_true: Quat<f64>,
    /// What the estimator believes the attitude is.
    ///
    /// Recorded alongside the truth rather than only as the angle between
    /// them, because the *direction* of the estimator's error is what shows
    /// it converging along one axis at a time in eclipse — a scalar error
    /// cannot show that.
    pub q_est: Quat<f64>,
    /// Commanded attitude.
    pub q_cmd: Quat<f64>,
    /// True body rate vector, rad/s.
    pub omega_true: Vec3<f64>,
    /// True body rate magnitude, rad/s.
    pub rate_true: f64,
    /// Angle between the true attitude and the commanded one, radians.
    pub pointing_error_rad: f64,
    /// Angle between the estimated attitude and the true one, radians.
    pub estimator_error_rad: f64,
    /// Filter 1-sigma attitude uncertainty, radians.
    pub attitude_sigma_rad: f64,
    /// Error in the estimated gyro bias, rad/s.
    pub bias_error_rad_s: f64,
    pub wheel_momentum_fraction: f64,
    pub eclipsed: bool,
    pub magnetometer_valid: bool,
    /// Projected frontal area the vehicle is presenting, m^2.
    pub area_m2: f64,
    /// Name of the fault active this cycle, if any. Scenarios inject one
    /// fault at a time, so a single name is the whole story; a run that
    /// overlapped two would report the first.
    pub fault: Option<&'static str>,
    /// How many times the filter has been forced to re-acquire because its
    /// own state stopped agreeing with its measurements.
    pub reacquisitions: u32,
}

/// A scenario definition.
pub struct Scenario {
    pub orbit: Orbit,
    pub vehicle: VehicleModel,
    pub state: AttitudeState,
    pub sensors: SensorSuite,
    pub t_ms: u64,
    pub f107: f64,
    pub ap: f64,
    /// Commanded inertial attitude.
    pub q_cmd: Quat<f64>,
    /// Record a sample every N control cycles, to keep long runs cheap.
    pub sample_every: u32,
    /// Scheduled hardware faults. Empty by default, so every existing scenario
    /// is unchanged and a fault can never appear in a run that did not ask for
    /// one.
    pub faults: FaultInjector,
}

impl Scenario {
    /// A vehicle at the FLOCK 4G-15 orbit with the given initial body rate,
    /// starting at the TLE epoch.
    ///
    /// **The TLE epoch falls inside a 740 s eclipse.** That is a real property
    /// of this orbit, not a quirk to route around, but it means a scenario
    /// started here has no sun sensor data and therefore only one reference
    /// vector. Use [`Scenario::starting_at`] to begin in sunlight when the
    /// scenario is about acquisition; `examples/eclipse_scan.rs` prints the
    /// lit and shadowed stretches.
    pub fn new(initial_rate: Vec3<f64>, seed: u64) -> Self {
        Self::starting_at(initial_rate, seed, 0.0)
    }

    /// As [`Scenario::new`], but `offset_s` after the TLE epoch.
    pub fn starting_at(initial_rate: Vec3<f64>, seed: u64, offset_s: f64) -> Self {
        let orbit = Orbit::flock_4g15();
        let t_ms = orbit.epoch_ms() + (offset_s * 1000.0) as u64;
        Self {
            orbit,
            vehicle: VehicleModel::default(),
            state: AttitudeState {
                q: Quat::from_axis_angle(Vec3::new(0.3, -0.6, 0.74), 1.0),
                omega: initial_rate,
                wheel_momentum: Vec3::zero(),
            },
            sensors: SensorSuite::new(seed),
            t_ms,
            // Moderate solar activity, matching the ground segment's reference.
            f107: 140.0,
            ap: 9.0,
            q_cmd: Quat::identity(),
            sample_every: 10,
            faults: FaultInjector::default(),
        }
    }

    /// Run for `duration_s`, returning the recorded history.
    ///
    /// `T` is the precision the *flight computer* runs in. The physics is
    /// always `f64`.
    pub fn run<T: Real>(&mut self, fc: &mut FlightComputer<T>, duration_s: f64) -> ScenarioReport {
        let cycles = (duration_s / CONTROL_DT).round() as u64;
        let mut samples = Vec::with_capacity((cycles / self.sample_every as u64 + 1) as usize);
        let start_ms = self.t_ms;
        // Held so a gyro dropout can coast rather than propagate on zero.
        let mut last_gyro = Vec3::zero();

        for cycle in 0..cycles {
            let Some(orbit_state) = self.orbit.state_at(self.t_ms) else {
                break;
            };
            let env = dynamics::sample_environment(
                &self.state,
                &orbit_state,
                self.t_ms,
                self.f107,
                self.ap,
            );

            // --- sensors the flight computer reads at the top of the cycle ---
            let t_rel_s = (self.t_ms - start_ms) as f64 / 1000.0;
            let gyro_raw = self.sensors.read_gyro(self.state.omega, CONTROL_DT);
            // A gyro dropout has to coast on the last good sample: the
            // estimator's propagation step needs *a* rate, and holding the
            // previous one is what real flight software does while it waits.
            let gyro = match self.faults.gyro(t_rel_s, gyro_raw) {
                Some(g) => {
                    last_gyro = g;
                    g
                }
                None => last_gyro,
            };
            let sun_body_true = self.state.q.rotate_inv(env.sun_teme);
            let sun_body = self.faults.sun_sensor(
                t_rel_s,
                self.sensors.read_sun_sensor(sun_body_true, env.eclipsed),
            );

            // Onboard reference models. Same functions the simulator used to
            // build truth -- see the README's Limitations about shared models.
            let mag_ref: Vec3<T> =
                fsw_core::environment::magnetic_field_teme(to_f(orbit_state.position_m), self.t_ms);
            let sun_ref: Vec3<T> = fsw_core::environment::sun_unit_teme(self.t_ms);

            // Offer a deterministic two-vector fix until one is taken. Needs
            // sunlight, so in eclipse the filter starts cold and has to
            // converge from the magnetometer alone.
            if !fc.has_coarse_fix() {
                if let Some(s) = sun_body {
                    let raw = self.sensors.read_magnetometer(env.b_body, Vec3::zero());
                    if let Some(b_body) = self.faults.magnetometer(t_rel_s, raw) {
                        fc.coarse_initialise(mag_ref, sun_ref, to_f(b_body), to_f(s));
                    }
                }
            }

            let report = fc.step(
                self.t_ms,
                T::lit(CONTROL_DT),
                to_f(gyro),
                mag_ref,
                sun_ref,
                sun_body.map(to_f),
                quat_cmd::<T>(self.q_cmd),
            );

            let wheel_torque = to_f64(report.control.wheel_torque);

            // --- physics, ten substeps, with the interleave live -------------
            for sub in 0..SUBSTEPS {
                let sub_t_ms = self.t_ms + (sub as u64 * (PHYSICS_DT * 1000.0) as u64);

                // Torquers are only energised during the driving phase.
                let dipole = to_f64(fc.dipole_at(sub_t_ms));
                let env_sub = dynamics::sample_environment(
                    &self.state,
                    &orbit_state,
                    sub_t_ms,
                    self.f107,
                    self.ap,
                );
                let magnetic_torque = dipole.cross(env_sub.b_body);
                let disturbances = self
                    .vehicle
                    .disturbances(&self.state, &orbit_state, &env_sub);

                // Wheels cannot accept torque past their momentum limit.
                let applied_wheel_torque =
                    limit_by_momentum(wheel_torque, self.state.wheel_momentum, &fc.controller);

                self.state = dynamics::integrate(
                    &self.state,
                    &self.vehicle.mass,
                    disturbances.total() + magnetic_torque,
                    applied_wheel_torque,
                    PHYSICS_DT,
                );
                self.sensors.advance_bias(PHYSICS_DT);

                // Offer the magnetometer. The flight computer takes it only in
                // the sampling window; during driving the reading is
                // contaminated by the coil, which is exactly what the
                // interleave exists to avoid.
                let raw = self.sensors.read_magnetometer(env_sub.b_body, dipole);
                // A dropout means the flight computer is offered nothing at
                // all, which is not the same as being offered a zero field.
                if let Some(measured) = self.faults.magnetometer(t_rel_s, raw) {
                    fc.offer_magnetometer(to_f(measured), sub_t_ms);
                }
            }

            fc.wheel_momentum = to_f(self.state.wheel_momentum);
            self.t_ms += (CONTROL_DT * 1000.0) as u64;

            if cycle % self.sample_every as u64 == 0 {
                let q_est = quat_to_f64(fc.mekf.q);
                let bias_err = (to_f64(fc.mekf.bias) - self.sensors.true_bias()).norm();
                samples.push(Sample {
                    t_s: (self.t_ms - start_ms) as f64 / 1000.0,
                    mode: report.mode,
                    q_true: self.state.q,
                    q_est,
                    q_cmd: self.q_cmd,
                    omega_true: self.state.omega,
                    rate_true: self.state.omega.norm(),
                    pointing_error_rad: self.state.q.angle_to(self.q_cmd),
                    estimator_error_rad: q_est.angle_to(self.state.q),
                    attitude_sigma_rad: report.attitude_sigma.to_f64().unwrap_or(f64::NAN),
                    bias_error_rad_s: bias_err,
                    wheel_momentum_fraction: fc
                        .controller
                        .wheels
                        .saturation_fraction(to_f::<T>(self.state.wheel_momentum))
                        .to_f64()
                        .unwrap_or(f64::NAN),
                    eclipsed: env.eclipsed,
                    magnetometer_valid: report.magnetometer_valid,
                    fault: self.faults.active_names(t_rel_s).first().copied(),
                    reacquisitions: fc.reacquisitions(),
                    area_m2: self.vehicle.current_area(&self.state, &env),
                });
            }
        }

        ScenarioReport { samples }
    }
}

fn quat_cmd<T: Real>(q: Quat<f64>) -> Quat<T> {
    Quat::new(T::lit(q.w), T::lit(q.x), T::lit(q.y), T::lit(q.z))
}

/// A wheel at its momentum limit cannot absorb more in the same direction.
///
/// Without this the simulation would let the wheels store unbounded momentum
/// and phase 3's feasibility question — can the vehicle hold this drag
/// attitude, or will gravity gradient saturate the wheels first? — would have
/// no answer, because the wheels would never saturate.
fn limit_by_momentum<T: Real>(
    torque: Vec3<f64>,
    momentum: Vec3<f64>,
    controller: &fsw_core::control::AttitudeController<T>,
) -> Vec3<f64> {
    let max_h = controller.wheels.max_momentum.to_f64().unwrap_or(0.02);
    let mut out = torque;
    // Applying torque `+t` to the body drives wheel momentum toward `-t`.
    for i in 0..3 {
        let h = momentum[i];
        let t = out[i];
        if (h <= -max_h && t > 0.0) || (h >= max_h && t < 0.0) {
            out[i] = 0.0;
        }
    }
    out
}

/// Recorded history, with the summary statistics the acceptance criteria are
/// stated in.
pub struct ScenarioReport {
    pub samples: Vec<Sample>,
}

impl ScenarioReport {
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn last(&self) -> Option<&Sample> {
        self.samples.last()
    }

    /// First time the true body rate drops below `rate` and stays there.
    pub fn time_to_settle_below(&self, rate: f64) -> Option<f64> {
        let mut candidate: Option<f64> = None;
        for s in &self.samples {
            if s.rate_true < rate {
                if candidate.is_none() {
                    candidate = Some(s.t_s);
                }
            } else {
                candidate = None;
            }
        }
        candidate
    }

    /// First time the estimator error drops below `rad` and stays there.
    pub fn time_to_estimator_below(&self, rad: f64) -> Option<f64> {
        let mut candidate: Option<f64> = None;
        for s in &self.samples {
            if s.estimator_error_rad < rad {
                if candidate.is_none() {
                    candidate = Some(s.t_s);
                }
            } else {
                candidate = None;
            }
        }
        candidate
    }

    /// Percentile of a field over samples after `after_s`.
    pub fn percentile_after(
        &self,
        after_s: f64,
        pct: f64,
        f: impl Fn(&Sample) -> f64,
    ) -> Option<f64> {
        let mut v: Vec<f64> = self
            .samples
            .iter()
            .filter(|s| s.t_s >= after_s)
            .map(&f)
            .filter(|x| x.is_finite())
            .collect();
        if v.is_empty() {
            return None;
        }
        v.sort_by(|a, b| a.partial_cmp(b).expect("filtered to finite"));
        let idx = (((v.len() - 1) as f64) * pct / 100.0).round() as usize;
        Some(v[idx])
    }

    pub fn max_after(&self, after_s: f64, f: impl Fn(&Sample) -> f64) -> Option<f64> {
        self.samples
            .iter()
            .filter(|s| s.t_s >= after_s)
            .map(&f)
            .filter(|x| x.is_finite())
            .fold(None, |acc: Option<f64>, x| {
                Some(acc.map_or(x, |a| a.max(x)))
            })
    }

    pub fn reached_mode(&self, mode: Mode) -> Option<f64> {
        self.samples.iter().find(|s| s.mode == mode).map(|s| s.t_s)
    }

    pub fn eclipse_fraction(&self) -> f64 {
        if self.samples.is_empty() {
            return 0.0;
        }
        self.samples.iter().filter(|s| s.eclipsed).count() as f64 / self.samples.len() as f64
    }
}
