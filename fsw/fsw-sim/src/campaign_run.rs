//! Running a drag campaign end to end.
//!
//! Takes a real `DRGC` uplink from the ground segment, executes it against the
//! full physics, and reports what the ground would see: achieved area-time
//! against planned, momentum, power, and every degradation along the way.
//!
//! This is the closing of the loop the whole project exists for. The ground
//! segment plans a schedule of areas; this runs the flight software that turns
//! those areas into attitudes and holds them; and the comparison at the end is
//! the same one `contract.py::evaluate_divergence` makes.

use crate::dynamics::{self, AttitudeState, VehicleModel};
use crate::orbit::Orbit;
use crate::power::{Battery, PowerModel};
use crate::sensors::SensorSuite;
use fsw_core::attitude::Quat;
use fsw_core::campaign::{CampaignManager, CampaignRejection};
use fsw_core::control::{AttitudeController, TorquerInterleave, TorquerPhase};
use fsw_core::environment::GroundStation;
use fsw_core::geometry::AreaModel;
use fsw_core::linalg::Vec3;
use fsw_core::pointing::{AreaSolver, PointingContext, PointingOutcome};
use fsw_core::real::Real;
use fsw_proto::uplink::UplinkPlan;
use fsw_proto::{STATUS_DEGRADED, STATUS_NOMINAL, STATUS_REVERTED};

const PHYSICS_DT: f64 = 0.1;
const CONTROL_DT: f64 = 0.1;

/// One recorded moment of a campaign.
#[derive(Debug, Clone, Copy)]
pub struct CampaignSample {
    pub t_s: f64,
    pub segment_index: u8,
    pub planned_area_m2: f64,
    pub commanded_area_m2: f64,
    /// From the *true* attitude, which only the simulator knows.
    pub achieved_area_m2: f64,
    pub status: u8,
    pub momentum_fraction: f64,
    pub battery_soc: f64,
    pub solar_incidence: f64,
    pub eclipsed: bool,
    pub in_pass: bool,
    pub pointing_error_rad: f64,
    /// True attitude, body -> TEME.
    pub q_true: Quat<f64>,
    /// Attitude the campaign is asking for.
    pub q_cmd: Quat<f64>,
    /// Airflow direction in **body** coordinates.
    ///
    /// This is the vector the whole campaign turns on: projected area is
    /// `coeff . |v_hat_body|`, so this single unit vector explains the
    /// achieved area exactly. An inertial attitude alone does not — the same
    /// quaternion presents different areas at different points in the orbit.
    pub v_hat_body: Vec3<f64>,
    /// Sun direction in **body** coordinates; zero in eclipse.
    ///
    /// Recorded next to `v_hat_body` because the arbitration the solver makes
    /// is between these two directions competing for the same wing axis.
    pub sun_body: Vec3<f64>,
    /// Per-axis wheel momentum as a signed fraction of storage.
    ///
    /// The scalar `momentum_fraction` says the wheels are filling; this says
    /// which axis is filling them, which is what ties saturation back to the
    /// gravity-gradient torque of an extreme attitude.
    pub momentum_body: Vec3<f64>,
    /// TEME position, km.
    pub position_km: Vec3<f64>,
    /// True when this cycle's degrade came from the momentum *projection*
    /// rather than from momentum already being over the threshold. Kept
    /// separate so a film can show the difference between acting early and
    /// reacting late.
    pub degraded_predictively: bool,
    /// Momentum fraction the manager expected at the end of its lookahead.
    pub projected_momentum_fraction: f64,
}

/// What the campaign did.
pub struct CampaignReport {
    pub samples: Vec<CampaignSample>,
    /// Achieved area-time from the flight software's own counter, cm^2 s.
    pub achieved_area_time_cm2_s: u32,
    /// Planned area-time from the uplink, cm^2 s.
    pub planned_area_time_cm2_s: u64,
    /// Truth-side integral of achieved area, cm^2 s — what actually happened,
    /// as opposed to what the flight computer believed.
    pub true_area_time_cm2_s: f64,
    pub worst_momentum_fraction: f64,
    pub min_battery_soc: f64,
    pub degraded_cycles: u64,
    pub power_override_cycles: u64,
    pub reverted_cycles: u64,
    pub cycles: u64,
}

impl CampaignReport {
    /// Achieved over planned, as the ground computes it.
    pub fn ratio(&self) -> f64 {
        if self.planned_area_time_cm2_s == 0 {
            return f64::NAN;
        }
        self.achieved_area_time_cm2_s as f64 / self.planned_area_time_cm2_s as f64
    }

    /// The verdict `contract.py::evaluate_divergence` would return.
    pub fn verdict(&self, tolerance: f64) -> &'static str {
        let r = self.ratio();
        if !r.is_finite() {
            "no_data"
        } else if (r - 1.0).abs() > tolerance {
            "diverged"
        } else {
            "on_plan"
        }
    }
}

/// A campaign scenario: a plan, a vehicle, and an orbit.
pub struct CampaignScenario {
    pub orbit: Orbit,
    pub vehicle: VehicleModel,
    pub state: AttitudeState,
    pub sensors: SensorSuite,
    pub battery: Battery,
    pub station: GroundStation<f64>,
    pub interleave: TorquerInterleave,
    pub controller: AttitudeController<f64>,
    pub f107: f64,
    pub ap: f64,
    pub t_ms: u64,
    pub sample_every: u32,
    /// Solve the pointing problem once every this many control cycles.
    ///
    /// The plan budgets the solver at once per minute, so running it at 10 Hz
    /// would be both wasteful and dishonest about the cost. The commanded
    /// attitude is held between solves, which is also what a real system does.
    pub solve_every: u32,
}

impl CampaignScenario {
    pub fn new(seed: u64, start_offset_s: f64) -> Self {
        let orbit = Orbit::flock_4g15();
        let t_ms = orbit.epoch_ms() + (start_offset_s * 1000.0) as u64;
        Self {
            orbit,
            vehicle: VehicleModel::default(),
            state: AttitudeState {
                q: Quat::identity(),
                omega: Vec3::new(0.0005, -0.0004, 0.0003),
                wheel_momentum: Vec3::zero(),
            },
            sensors: SensorSuite::new(seed),
            battery: Battery::new(PowerModel::default(), 0.85),
            station: GroundStation::svalbard(),
            interleave: TorquerInterleave::default(),
            controller: AttitudeController::default(),
            f107: 140.0,
            ap: 9.0,
            t_ms,
            sample_every: 600, // once a minute
            solve_every: 600,  // once a minute, as the plan budgets
        }
    }

    /// Build a campaign manager for this vehicle.
    pub fn manager<T: Real>(&self, satellite_id: u32, safe_area_m2: T) -> CampaignManager<T> {
        let inertia = Vec3::new(
            T::lit(self.vehicle.mass.inertia.x),
            T::lit(self.vehicle.mass.inertia.y),
            T::lit(self.vehicle.mass.inertia.z),
        );
        let solver = AreaSolver::new(AreaModel::<T>::superdove_3u(), inertia);
        CampaignManager::new(satellite_id, solver, safe_area_m2)
    }

    /// Execute `plan` for `duration_s`.
    ///
    /// The manager is passed in already holding the plan, so a caller can also
    /// exercise the refusal path without running any physics.
    pub fn run(&mut self, manager: &mut CampaignManager<f64>, duration_s: f64) -> CampaignReport {
        let start_ms = self.t_ms;
        let cycles = (duration_s / CONTROL_DT).round() as u64;
        let mut samples = Vec::new();

        let mut solution: Option<fsw_core::pointing::PointingSolution<f64>> = None;
        let mut q_cmd = self.state.q;
        let mut degraded_cycles = 0u64;
        let mut power_override_cycles = 0u64;
        let mut reverted_cycles = 0u64;
        let mut worst_momentum = 0.0f64;
        let mut momentum_peak = 0.0f64;
        let mut true_area_time = 0.0f64;
        let mut last_status = STATUS_NOMINAL;
        // Carried between solves like `last_status`: the manager runs once a
        // minute but samples are taken every cycle, so a sample reports the
        // most recent decision rather than a gap.
        let mut last_degraded_predictively = false;
        let mut last_projected = 0.0_f64;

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

            let momentum_fraction = self
                .controller
                .wheels
                .saturation_fraction(self.state.wheel_momentum);
            worst_momentum = worst_momentum.max(momentum_fraction);
            // High-water mark since the last solve.
            //
            // The campaign manager runs once a minute; wheel momentum moves on
            // the timescale of the magnetic dumping cycle, which is faster.
            // Handing it the instantaneous value at the moment it happens to
            // look means it can miss saturation entirely — measured: wheels
            // pinned at 100% for minutes at a time and the manager, sampling
            // between the peaks, never degraded the plan. What it needs to
            // know is whether the wheels have been near full *at all*.
            momentum_peak = momentum_peak.max(momentum_fraction);

            // The **relative** velocity, not the inertial one.
            //
            // Drag acts along the airflow, and the atmosphere co-rotates with
            // the Earth — a few hundred m/s against 7.6 km/s, which is only a
            // couple of degrees of direction. That sounds ignorable and is
            // not: near minimum area the vehicle sits on the steep part of the
            // projected-area curve, and two degrees of pointing the wrong
            // reference was measured as a **20% area error** while the
            // attitude controller reported 0.07 degrees of error and was
            // telling the truth. Solving against inertial velocity produces an
            // attitude that is perfectly held and wrong.
            //
            // Flight software can compute this: `v - omega_earth x r`, and it
            // already has both.
            let v_hat = env.v_rel_teme.normalized().unwrap_or(Vec3::unit_x());
            let nadir = orbit_state
                .position_m
                .normalized()
                .unwrap_or(Vec3::unit_z());
            let station = self.station.look_from(orbit_state.position_m, self.t_ms);

            // Solar incidence on the illuminated wing face, from the *true*
            // attitude — this is what the battery actually receives.
            let wing_teme = self.state.q.rotate(Vec3::unit_y());
            let incidence = if env.eclipsed {
                0.0
            } else {
                wing_teme.dot(env.sun_teme).max(0.0)
            };

            // --- campaign decision, at the solver's own cadence ------------
            let out = if cycle % self.solve_every as u64 == 0 {
                let ctx = PointingContext {
                    v_hat_teme: v_hat,
                    sun_teme: env.sun_teme,
                    eclipsed: env.eclipsed,
                    station_teme: station,
                    wheel_momentum: self.state.wheel_momentum,
                    q_current: self.state.q,
                    nadir_teme: nadir,
                    radius_m: orbit_state.position_m.norm(),
                    battery_soc: self.battery.soc(),
                };
                let out = manager.update(self.t_ms, &ctx, momentum_peak);
                momentum_peak = momentum_fraction;
                solution = Some(out.solution);
                if out.pointing == PointingOutcome::AreaOverriddenForPower {
                    power_override_cycles += 1;
                }
                last_status = out.status;
                last_degraded_predictively = out.degraded_predictively;
                last_projected = out.projected_momentum_fraction;
                Some(out)
            } else {
                None
            };

            if last_status == STATUS_DEGRADED {
                degraded_cycles += 1;
            }
            if last_status == STATUS_REVERTED {
                reverted_cycles += 1;
            }

            // --- attitude control toward the commanded attitude ------------
            // The solution is rebuilt against the *current* velocity direction
            // every cycle, not held from the last solve. Holding it would mean
            // chasing an attitude that the orbit has already carried away —
            // the velocity vector sweeps a full turn every 94 minutes.
            if let Some(s) = &solution {
                q_cmd = s.attitude_for(v_hat);
            }

            // The commanded attitude is fixed relative to the orbital frame,
            // so its inertial rate is the orbital angular velocity. Feeding it
            // forward is what removes the ramp-tracking lag.
            let omega_orbit_teme = orbit_state.position_m.cross(orbit_state.velocity_m_s)
                / orbit_state.position_m.norm_squared().max(1.0);
            let omega_cmd_body = self.state.q.rotate_inv(omega_orbit_teme);

            // Truth is fed to the controller rather than an estimate: phase 3
            // is about the campaign layer, and phase 1 already established
            // what the estimator contributes. Mixing the two would make an
            // area shortfall unattributable.
            let mag_body = if self.interleave.magnetometer_valid(self.t_ms) {
                Some(env.b_body)
            } else {
                None
            };
            let control = self.controller.track(
                self.state.q,
                self.state.omega,
                q_cmd,
                omega_cmd_body,
                self.state.wheel_momentum,
                mag_body,
                &self.interleave,
            );

            // --- physics ---------------------------------------------------
            let driving = self.interleave.phase(self.t_ms) == TorquerPhase::Driving;
            let dipole = if driving {
                control.dipole
            } else {
                Vec3::zero()
            };
            let magnetic_torque = dipole.cross(env.b_body);
            let disturbances = self.vehicle.disturbances(&self.state, &orbit_state, &env);
            let applied = limit_by_momentum(
                control.wheel_torque,
                self.state.wheel_momentum,
                self.controller.wheels.max_momentum,
            );
            self.state = dynamics::integrate(
                &self.state,
                &self.vehicle.mass,
                disturbances.total() + magnetic_torque,
                applied,
                PHYSICS_DT,
            );
            self.sensors.advance_bias(PHYSICS_DT);
            self.battery
                .update(incidence, control.wheel_torque.norm() > 1e-5, PHYSICS_DT);

            // Truth-side area-time: what the vehicle actually flew.
            let true_area = self.vehicle.current_area(&self.state, &env);
            true_area_time += true_area * PHYSICS_DT * 10_000.0;

            // The flight software's own integral, every cycle rather than at
            // the solver's cadence. It integrates the area implied by its
            // attitude; here that is truth, because phase 3 isolates the
            // campaign layer from the estimator.
            manager.accumulate(self.t_ms, true_area);

            if cycle % self.sample_every as u64 == 0 {
                let o = out.as_ref();
                samples.push(CampaignSample {
                    t_s: (self.t_ms - start_ms) as f64 / 1000.0,
                    segment_index: o.map(|x| x.segment_index).unwrap_or(0xFF),
                    planned_area_m2: o.map(|x| x.planned_area_m2).unwrap_or(f64::NAN),
                    commanded_area_m2: o.map(|x| x.commanded_area_m2).unwrap_or(f64::NAN),
                    achieved_area_m2: true_area,
                    status: last_status,
                    momentum_fraction,
                    battery_soc: self.battery.soc(),
                    solar_incidence: incidence,
                    eclipsed: env.eclipsed,
                    in_pass: station.is_some(),
                    pointing_error_rad: self.state.q.angle_to(q_cmd),
                    q_true: self.state.q,
                    q_cmd,
                    v_hat_body: self.state.q.rotate_inv(v_hat),
                    sun_body: if env.eclipsed {
                        Vec3::zero()
                    } else {
                        self.state.q.rotate_inv(env.sun_teme)
                    },
                    momentum_body: self.state.wheel_momentum / self.controller.wheels.max_momentum,
                    position_km: orbit_state.position_m / 1000.0,
                    degraded_predictively: last_degraded_predictively,
                    projected_momentum_fraction: last_projected,
                });
            }

            self.t_ms += (CONTROL_DT * 1000.0) as u64;
        }

        CampaignReport {
            samples,
            achieved_area_time_cm2_s: manager.area_time_cm2_s(),
            planned_area_time_cm2_s: manager.planned_area_time_cm2_s(),
            true_area_time_cm2_s: true_area_time,
            worst_momentum_fraction: worst_momentum,
            min_battery_soc: self.battery.min_soc,
            degraded_cycles,
            power_override_cycles,
            reverted_cycles,
            cycles,
        }
    }
}

fn limit_by_momentum(torque: Vec3<f64>, momentum: Vec3<f64>, max_h: f64) -> Vec3<f64> {
    let mut out = torque;
    for i in 0..3 {
        let h = momentum[i];
        if (h <= -max_h && out[i] > 0.0) || (h >= max_h && out[i] < 0.0) {
            out[i] = 0.0;
        }
    }
    out
}

/// Load a `DRGC` uplink the ground segment produced.
///
/// These are the committed golden vectors in `backend/tests/vectors/`,
/// generated by `backend/scripts/export_vectors.py` from the same
/// `contract.py` the planner uses, at the real vehicle envelope from
/// `vehicles.json`. Decoding them here rather than constructing a plan in Rust
/// is the point: the campaign under test is one the ground segment actually
/// emitted.
pub fn load_ground_plan(name: &str) -> Result<UplinkPlan, String> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("backend")
        .join("tests")
        .join("vectors")
        .join(name);
    let bytes = std::fs::read(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    UplinkPlan::decode(&bytes).map_err(|e| format!("{name} did not decode: {}", e.reason()))
}

/// Try to accept a plan, reporting the refusal reason if any.
pub fn try_accept(
    manager: &mut CampaignManager<f64>,
    plan: UplinkPlan,
    now_ms: u64,
) -> Result<(), CampaignRejection> {
    manager.accept(plan, now_ms)
}
