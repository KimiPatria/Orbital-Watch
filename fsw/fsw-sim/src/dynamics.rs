//! Rigid-body attitude dynamics and the disturbance torques that matter at
//! 500 km.
//!
//! # Which torques, and why these
//!
//! * **Gravity gradient** — dominant for a 3U. Scales with the inertia
//!   *difference* between axes, so an elongated body feels it strongly. It is
//!   what fills the wheels during a long drag hold, and therefore what makes
//!   phase 3's feasibility question real rather than rhetorical.
//! * **Aerodynamic** — the drag force acting through a centre of pressure
//!   offset from the centre of mass. Uses the *same* projected-area model the
//!   pointing solver uses, so a high-drag attitude is also a high-torque
//!   attitude. That coupling is the point: the campaign cannot command large
//!   area without paying for it in momentum.
//! * **Residual magnetic dipole** — every spacecraft has one, from current
//!   loops and magnetised parts. Small but secular, and it biases momentum
//!   accumulation in a way that pure gravity gradient does not.
//!
//! Solar radiation pressure is omitted: at 500 km it is roughly an order of
//! magnitude below aerodynamic torque for this vehicle, and it would add a
//! third eclipse-dependent term without changing any conclusion.

use crate::atmosphere;
use crate::orbit::OrbitState;
use fsw_core::attitude::Quat;
use fsw_core::control::MassProperties;
use fsw_core::environment::{MU_EARTH, R_EARTH_M};
use fsw_core::geometry::{AreaModel, Ballistics};
use fsw_core::linalg::Vec3;

/// Attitude state of the vehicle.
#[derive(Debug, Clone, Copy)]
pub struct AttitudeState {
    /// Body -> TEME.
    pub q: Quat<f64>,
    /// Body rates relative to TEME, expressed in body, rad/s.
    pub omega: Vec3<f64>,
    /// Stored wheel momentum, body frame, N m s.
    pub wheel_momentum: Vec3<f64>,
}

impl Default for AttitudeState {
    fn default() -> Self {
        Self {
            q: Quat::identity(),
            omega: Vec3::zero(),
            wheel_momentum: Vec3::zero(),
        }
    }
}

/// Environment sampled at one instant, in the body frame where the torques
/// need it.
#[derive(Debug, Clone, Copy)]
pub struct EnvironmentSample {
    pub b_body: Vec3<f64>,
    pub b_teme: Vec3<f64>,
    pub sun_teme: Vec3<f64>,
    pub eclipsed: bool,
    pub density_kg_m3: f64,
    /// Velocity relative to the co-rotating atmosphere, TEME.
    pub v_rel_teme: Vec3<f64>,
}

/// The disturbance torques, kept separate so a scenario can report which one
/// filled the wheels rather than only that they filled.
#[derive(Debug, Clone, Copy, Default)]
pub struct DisturbanceTorques {
    pub gravity_gradient: Vec3<f64>,
    pub aerodynamic: Vec3<f64>,
    pub residual_dipole: Vec3<f64>,
}

impl DisturbanceTorques {
    pub fn total(&self) -> Vec3<f64> {
        self.gravity_gradient + self.aerodynamic + self.residual_dipole
    }
}

/// Physical properties of the simulated vehicle.
#[derive(Debug, Clone, Copy)]
pub struct VehicleModel {
    pub mass: MassProperties<f64>,
    pub area: AreaModel<f64>,
    pub ballistics: Ballistics<f64>,
    /// Residual magnetic dipole, body frame, A m^2. Assumed; a few
    /// milliamp-metres-squared is typical for a well-behaved CubeSat.
    pub residual_dipole: Vec3<f64>,
    /// Centre of pressure offset from the centre of mass, body frame, m.
    pub cop_offset: Vec3<f64>,
}

impl Default for VehicleModel {
    fn default() -> Self {
        let area = AreaModel::<f64>::superdove_3u();
        Self {
            mass: MassProperties::default(),
            area,
            ballistics: Ballistics::default(),
            residual_dipole: Vec3::new(0.002, -0.003, 0.001),
            cop_offset: area.cop_offset(),
        }
    }
}

impl VehicleModel {
    /// Gravity-gradient torque, body frame.
    ///
    /// `T = 3 mu / r^3 * (n x I n)` with `n` the nadir unit vector in body
    /// coordinates. The expression is even in the sign of `n`, so it does not
    /// matter whether nadir is taken as toward or away from the Earth — a
    /// pleasant property, given how often that sign is the bug.
    pub fn gravity_gradient(&self, state: &AttitudeState, orbit: &OrbitState) -> Vec3<f64> {
        let r = orbit.position_m.norm();
        if r <= R_EARTH_M {
            return Vec3::zero();
        }
        let Some(n_teme) = orbit.position_m.normalized() else {
            return Vec3::zero();
        };
        let n = state.q.rotate_inv(n_teme);
        let i_n = self.mass.angular_momentum(n); // reuses the diagonal multiply
        n.cross(i_n) * (3.0 * MU_EARTH / (r * r * r))
    }

    /// Aerodynamic torque, body frame.
    ///
    /// Free-molecular drag on the projected area, acting through the centre of
    /// pressure. The area comes from the same model the pointing solver reads,
    /// so the vehicle is charged for exactly the area it is commanding.
    pub fn aerodynamic(&self, state: &AttitudeState, env: &EnvironmentSample) -> Vec3<f64> {
        let v = env.v_rel_teme;
        let speed = v.norm();
        if speed <= 1.0 || env.density_kg_m3 <= 0.0 {
            return Vec3::zero();
        }
        let Some(v_hat_teme) = v.normalized() else {
            return Vec3::zero();
        };
        let v_hat_body = state.q.rotate_inv(v_hat_teme);
        let area = self.area.area_body(v_hat_body);

        // F = -1/2 rho Cd A v^2 in the direction of travel, i.e. opposing it.
        let f_mag =
            0.5 * env.density_kg_m3 * self.ballistics.drag_coefficient * area * speed * speed;
        let f_body = v_hat_body * (-f_mag);
        self.cop_offset.cross(f_body)
    }

    /// Torque from the vehicle's own residual magnetic dipole.
    pub fn residual_magnetic(&self, env: &EnvironmentSample) -> Vec3<f64> {
        self.residual_dipole.cross(env.b_body)
    }

    pub fn disturbances(
        &self,
        state: &AttitudeState,
        orbit: &OrbitState,
        env: &EnvironmentSample,
    ) -> DisturbanceTorques {
        DisturbanceTorques {
            gravity_gradient: self.gravity_gradient(state, orbit),
            aerodynamic: self.aerodynamic(state, env),
            residual_dipole: self.residual_magnetic(env),
        }
    }

    /// Projected frontal area the vehicle is currently presenting, m^2.
    pub fn current_area(&self, state: &AttitudeState, env: &EnvironmentSample) -> f64 {
        match env.v_rel_teme.normalized() {
            Some(v) => self.area.area_body(state.q.rotate_inv(v)),
            None => self.area.min_area(),
        }
    }
}

/// Advance the attitude state by `dt` under applied torques.
///
/// Euler's equation with wheels:
///
/// ```text
///     I w' = T_ext + T_wheel - w x (I w + h_w)
///     h_w' = -T_wheel
/// ```
///
/// `T_wheel` is the torque the wheels apply *to the body*, so the wheels spin
/// up in the opposite sense — which is why holding a disturbance torque
/// accumulates momentum, and why it eventually has to be dumped magnetically.
///
/// Integrated with RK4 on the rate and an exact exponential map on the
/// quaternion. Mixing the two is deliberate: RK4 on a quaternion's components
/// does not preserve unit norm, and renormalising afterwards silently changes
/// the answer. The exponential map is exact for a constant rate over the step.
pub fn integrate(
    state: &AttitudeState,
    mass: &MassProperties<f64>,
    external_torque: Vec3<f64>,
    wheel_torque: Vec3<f64>,
    dt: f64,
) -> AttitudeState {
    let inertia = mass.inertia;
    let inv_i = |v: Vec3<f64>| Vec3::new(v.x / inertia.x, v.y / inertia.y, v.z / inertia.z);

    let h_w = state.wheel_momentum;
    let omega_dot = |w: Vec3<f64>, h: Vec3<f64>| {
        let total_h = mass.angular_momentum(w) + h;
        inv_i(external_torque + wheel_torque - w.cross(total_h))
    };

    // RK4 on omega. The wheel momentum derivative is constant over the step,
    // so it is carried along analytically.
    let hw_dot = -wheel_torque;
    let k1 = omega_dot(state.omega, h_w);
    let k2 = omega_dot(state.omega + k1 * (dt * 0.5), h_w + hw_dot * (dt * 0.5));
    let k3 = omega_dot(state.omega + k2 * (dt * 0.5), h_w + hw_dot * (dt * 0.5));
    let k4 = omega_dot(state.omega + k3 * dt, h_w + hw_dot * dt);
    let omega_new = state.omega + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);

    // Midpoint rate for the attitude update: second-order accurate and cheap.
    let omega_mid = (state.omega + omega_new) * 0.5;

    AttitudeState {
        q: state.q.integrate(omega_mid, dt),
        omega: omega_new,
        wheel_momentum: h_w + hw_dot * dt,
    }
}

/// Sample the environment at a time and place.
pub fn sample_environment(
    state: &AttitudeState,
    orbit: &OrbitState,
    t_ms: u64,
    f107: f64,
    ap: f64,
) -> EnvironmentSample {
    let b_teme = fsw_core::environment::magnetic_field_teme::<f64>(orbit.position_m, t_ms);
    let sun_teme = fsw_core::environment::sun_unit_teme::<f64>(t_ms);
    let eclipsed = fsw_core::environment::in_eclipse(orbit.position_m, sun_teme);

    // The atmosphere co-rotates with the Earth, which at 500 km is a few
    // hundred m/s against 7.6 km/s -- small, but it is a systematic bias on
    // the drag direction rather than noise, so it is modelled.
    let omega_earth = Vec3::new(0.0, 0.0, fsw_core::environment::EARTH_ROTATION_RAD_S);
    let v_rel = orbit.velocity_m_s - omega_earth.cross(orbit.position_m);

    EnvironmentSample {
        b_body: state.q.rotate_inv(b_teme),
        b_teme,
        sun_teme,
        eclipsed,
        density_kg_m3: atmosphere::density_kg_m3(orbit.altitude_km(), f107, f107, ap),
        v_rel_teme: v_rel,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orbit::Orbit;

    fn a_state() -> AttitudeState {
        AttitudeState::default()
    }

    #[test]
    fn free_body_conserves_angular_momentum() {
        let mass = MassProperties::<f64>::default();
        let mut s = AttitudeState {
            omega: Vec3::new(0.05, -0.03, 0.02),
            ..Default::default()
        };
        // Inertial angular momentum is what is conserved, not the body-frame
        // vector, which rotates.
        let h0 = s.q.rotate(mass.angular_momentum(s.omega)).norm();
        for _ in 0..100_000 {
            s = integrate(&s, &mass, Vec3::zero(), Vec3::zero(), 0.01);
        }
        let h1 = s.q.rotate(mass.angular_momentum(s.omega)).norm();
        assert!(
            (h1 - h0).abs() / h0 < 1e-9,
            "angular momentum drifted from {h0} to {h1}"
        );
    }

    #[test]
    fn free_body_conserves_kinetic_energy() {
        let mass = MassProperties::<f64>::default();
        let mut s = AttitudeState {
            omega: Vec3::new(0.05, -0.03, 0.02),
            ..Default::default()
        };
        let energy = |st: &AttitudeState| 0.5 * st.omega.dot(mass.angular_momentum(st.omega));
        let e0 = energy(&s);
        for _ in 0..100_000 {
            s = integrate(&s, &mass, Vec3::zero(), Vec3::zero(), 0.01);
        }
        assert!((energy(&s) - e0).abs() / e0 < 1e-9);
    }

    #[test]
    fn wheel_torque_moves_momentum_from_wheels_to_body() {
        let mass = MassProperties::<f64>::default();
        let s = a_state();
        let tau = Vec3::new(1e-4, 0.0, 0.0);
        let next = integrate(&s, &mass, Vec3::zero(), tau, 1.0);
        // Body spins up in +X...
        assert!(next.omega.x > 0.0);
        // ...and the wheels take the equal and opposite momentum.
        assert!(next.wheel_momentum.x < 0.0);
        // Total is still conserved.
        let total = mass.angular_momentum(next.omega) + next.wheel_momentum;
        assert!(total.norm() < 1e-12, "total momentum {total:?}");
    }

    #[test]
    fn gravity_gradient_is_the_right_order_and_vanishes_at_alignment() {
        let v = VehicleModel::default();
        let orbit = Orbit::flock_4g15();
        let o = orbit.state_at(orbit.epoch_ms()).expect("propagates");

        // Worst case: a 45-degree tilt of the minimum-inertia axis off nadir.
        let mut worst: f64 = 0.0;
        for i in 0..64 {
            let a = i as f64 * std::f64::consts::TAU / 64.0;
            let s = AttitudeState {
                q: Quat::from_axis_angle(Vec3::unit_x(), a),
                ..Default::default()
            };
            worst = worst.max(v.gravity_gradient(&s, &o).norm());
        }
        assert!(
            (1e-8..1e-6).contains(&worst),
            "gravity gradient should be tens of nanonewton-metres, got {worst:e}"
        );

        // Aligned with a principal axis along nadir: no torque.
        let n = o.position_m.normalized().expect("nonzero");
        // Build an attitude whose body +X is along nadir.
        let axis = Vec3::unit_x().cross(n);
        let angle = Vec3::unit_x().dot(n).clamp(-1.0, 1.0).acos();
        let aligned = AttitudeState {
            q: Quat::from_axis_angle(axis, angle),
            ..Default::default()
        };
        assert!(
            v.gravity_gradient(&aligned, &o).norm() < 1e-12,
            "a principal axis along nadir must feel no gravity-gradient torque"
        );
    }

    #[test]
    fn aerodynamic_torque_grows_with_commanded_area() {
        let v = VehicleModel::default();
        let orbit = Orbit::flock_4g15();
        let o = orbit.state_at(orbit.epoch_ms()).expect("propagates");

        // Attitude presenting the minimum area: velocity down body +Z.
        let v_hat = o.velocity_m_s.normalized().expect("nonzero");
        let to_z = |target: Vec3<f64>, body_axis: Vec3<f64>| {
            let axis = body_axis.cross(target);
            let angle = body_axis.dot(target).clamp(-1.0, 1.0).acos();
            Quat::from_axis_angle(axis, angle)
        };
        // q maps body -> TEME; we want body axis `a` to point along v_hat.
        let low = AttitudeState {
            q: to_z(v_hat, Vec3::unit_z()),
            ..Default::default()
        };
        let high = AttitudeState {
            q: to_z(v_hat, Vec3::unit_y()),
            ..Default::default()
        };

        let env_low = sample_environment(&low, &o, orbit.epoch_ms(), 140.0, 9.0);
        let env_high = sample_environment(&high, &o, orbit.epoch_ms(), 140.0, 9.0);

        let a_low = v.current_area(&low, &env_low);
        let a_high = v.current_area(&high, &env_high);
        assert!(
            a_high > a_low * 3.0,
            "wings-on should be several times end-on: {a_low} vs {a_high}"
        );

        let t_low = v.aerodynamic(&low, &env_low).norm();
        let t_high = v.aerodynamic(&high, &env_high).norm();
        assert!(
            t_high > t_low,
            "more area must cost more torque: {t_low:e} vs {t_high:e}"
        );
    }

    #[test]
    fn environment_sees_an_eclipse_somewhere_in_an_orbit() {
        let orbit = Orbit::flock_4g15();
        let s = a_state();
        let mut lit = 0;
        let mut dark = 0;
        let step = (orbit.period_s() * 1000.0 / 200.0) as u64;
        for i in 0..200 {
            let t = orbit.epoch_ms() + i * step;
            let o = orbit.state_at(t).expect("propagates");
            let env = sample_environment(&s, &o, t, 140.0, 9.0);
            if env.eclipsed {
                dark += 1
            } else {
                lit += 1
            }
        }
        assert!(
            lit > 0 && dark > 0,
            "expected both sunlight and eclipse: {lit} lit, {dark} dark"
        );
        // A ~500 km sun-synchronous orbit spends roughly a third of its time
        // in shadow, and never anywhere near half.
        let fraction = dark as f64 / 200.0;
        assert!(
            (0.1..0.45).contains(&fraction),
            "eclipse fraction {fraction} is not physical for this orbit"
        );
    }
}
