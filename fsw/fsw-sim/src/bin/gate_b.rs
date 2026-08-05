//! GATE B — what does single precision cost?
//!
//! Three measurements, each isolating one thing, plus the context needed to
//! read them. Run with `cargo xtask gate-b`.
//!
//! The bar is the ground segment's own frozen uncertainty model. For
//! FLOCK 4G-15 it gives an along-track 1-sigma of **0.626 km at zero TLE age**,
//! rising to 3.04 km at one day and 14.8 km at three. If `f32` error stays
//! well under that, onboard screening is defensible on this hardware; if it
//! does not, phase 4's autonomy is a documented negative result instead.

use fsw_core::attitude::Quat;
use fsw_core::geometry::AreaModel;
use fsw_core::linalg::Vec3;
use fsw_core::modes::FlightComputer;
use fsw_core::propagate::{flock_4g15_elements, Sgp4};
use fsw_core::real::Real;
use fsw_core::uncertainty::{sigma_rsw_km, OrbitFeatures};
use fsw_sim::dynamics;
use fsw_sim::orbit::Orbit;
use fsw_sim::sensors::SensorSuite;
use fsw_sim::Scenario;

const DEG: f64 = std::f64::consts::PI / 180.0;

/// The ground segment's along-track 1-sigma, km, at a given TLE age.
///
/// Evaluated from the transcoded model rather than a hand-copied table. The
/// table this replaced was taken from the *uncalibrated* artifact and went
/// stale the moment the model was retrained -- which mattered, because
/// recalibration moved along-track sigma by about 3x and Gate B's whole
/// conclusion is a ratio against it. Reading the same constants flight reads
/// removes that failure mode entirely.
fn tle_sigma_s_km(age_days: f64) -> f64 {
    let f = OrbitFeatures::<f64> {
        age_days,
        perigee_alt_km: FLOCK_PERIGEE_ALT_KM,
        ecc: FLOCK_ECC,
        bstar: FLOCK_BSTAR,
    };
    sigma_rsw_km(f).y
}

/// FLOCK 4G-15's orbit properties, matching `flock_4g15_elements`.
const FLOCK_PERIGEE_ALT_KM: f64 = 472.0;
const FLOCK_ECC: f64 = 0.000_9;
const FLOCK_BSTAR: f64 = 4.6e-4;

fn to<T: Real>(v: Vec3<f64>) -> Vec3<T> {
    Vec3::new(T::lit(v.x), T::lit(v.y), T::lit(v.z))
}

fn f64_of<T: Real>(x: T) -> f64 {
    x.to_f64().unwrap_or(f64::NAN)
}

// =====================================================================
// 1. Propagator divergence
// =====================================================================

/// Same SGP4 source, `f32` and `f64`, from identical elements.
///
/// The port is bit-exact against the reference `sgp4` crate in `f64`
/// (`tests/propagator_parity.rs`), so every metre of difference here is
/// precision and nothing else.
fn propagator_divergence() {
    println!("\n=== 1. Propagator: f32 vs f64, identical elements ===\n");
    let a = Sgp4::new(flock_4g15_elements::<f64>()).expect("f64 init");
    let b = Sgp4::new(flock_4g15_elements::<f32>()).expect("f32 init");

    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "hours", "radial_m", "along_m", "cross_m", "TLE_sigma_S_m", "ratio"
    );
    println!("{}", "-".repeat(72));

    for &hours in &[0.5f64, 1.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0] {
        let minutes = hours * 60.0;
        let pa = a.propagate(minutes).expect("f64 propagates");
        let pb = b.propagate(minutes as f32).expect("f32 propagates");

        let rb = Vec3::new(
            f64::from(pb.position_m.x),
            f64::from(pb.position_m.y),
            f64::from(pb.position_m.z),
        );
        let diff = rb - pa.position_m;

        // Resolve into RSW, the frame the ground segment reports uncertainty
        // in -- otherwise the comparison is apples to oranges.
        let r_hat = pa.position_m.normalized().expect("nonzero");
        let w_hat = pa
            .position_m
            .cross(pa.velocity_m_s)
            .normalized()
            .expect("nonzero");
        let s_hat = w_hat.cross(r_hat);

        let d_r = diff.dot(r_hat);
        let d_s = diff.dot(s_hat);
        let d_w = diff.dot(w_hat);

        let sigma_m = tle_sigma_s_km(hours / 24.0) * 1000.0;
        println!(
            "{:>8.1} {:>12.1} {:>12.1} {:>12.1} {:>12.0} {:>9.1}%",
            hours,
            d_r,
            d_s,
            d_w,
            sigma_m,
            100.0 * d_s.abs() / sigma_m
        );
    }
}

// =====================================================================
// 2. Estimator divergence, isolated
// =====================================================================

/// One recorded sensor stream, both estimators.
///
/// The two filters see byte-identical inputs, so there is no control feedback
/// and no trajectory difference — only the arithmetic differs. That is what
/// makes this a measurement of precision rather than of two diverging
/// simulations.
fn estimator_divergence(hours: f64) {
    println!("\n=== 2. Estimator: f32 vs f64 on an identical sensor stream ===\n");

    let orbit = Orbit::flock_4g15();
    let t0 = orbit.epoch_ms() + 1_000_000; // start in sunlight
    let mut sensors = SensorSuite::new(90_210);
    let vehicle = dynamics::VehicleModel::default();
    let mut truth = dynamics::AttitudeState {
        q: Quat::from_axis_angle(Vec3::new(0.3, -0.6, 0.74), 1.0),
        omega: Vec3::new(0.002, -0.001, 0.0015),
        wheel_momentum: Vec3::zero(),
    };

    let mut fc32 = FlightComputer::<f32>::new();
    let mut fc64 = FlightComputer::<f64>::new();
    let dt = 0.1;
    let cycles = (hours * 3600.0 / dt) as u64;

    let geometry = AreaModel::<f64>::superdove_3u();
    let mut worst_split = 0.0f64;
    let mut worst_area = 0.0f64;
    let mut next_report = 0u64;
    let report_every = (cycles / 12).max(1);

    println!(
        "{:>8} {:>14} {:>14} {:>14} {:>12}",
        "hours", "f32_err_deg", "f64_err_deg", "split_deg", "area_err_%"
    );
    println!("{}", "-".repeat(66));

    for cycle in 0..cycles {
        let t_ms = t0 + cycle * 100;
        let Some(orbit_state) = orbit.state_at(t_ms) else {
            break;
        };
        let env = dynamics::sample_environment(&truth, &orbit_state, t_ms, 140.0, 9.0);

        // One sensor stream, drawn once, handed to both filters.
        let gyro = sensors.read_gyro(truth.omega, dt);
        let mag = sensors.read_magnetometer(env.b_body, Vec3::zero());
        let sun_body_true = truth.q.rotate_inv(env.sun_teme);
        let sun = sensors.read_sun_sensor(sun_body_true, env.eclipsed);

        let mag_ref =
            fsw_core::environment::magnetic_field_teme::<f64>(orbit_state.position_m, t_ms);
        let sun_ref = fsw_core::environment::sun_unit_teme::<f64>(t_ms);

        // Seed both identically from the same TRIAD inputs.
        if !fc32.has_coarse_fix() {
            if let Some(s) = sun {
                fc32.coarse_initialise(to(mag_ref), to(sun_ref), to(mag), to(s));
                fc64.coarse_initialise(mag_ref, sun_ref, mag, s);
            }
        }

        let sample_t = t_ms + 90;
        fc32.offer_magnetometer(to(mag), sample_t);
        fc64.offer_magnetometer(mag, sample_t);

        fc32.mekf.step(
            to(gyro),
            0.1f32,
            Some(to(mag_ref)),
            Some(to(mag)),
            sun.map(|_| to(sun_ref)),
            sun.map(to),
        );
        fc64.mekf.step(
            gyro,
            0.1f64,
            Some(mag_ref),
            Some(mag),
            sun.map(|_| sun_ref),
            sun,
        );

        // Truth advances under the disturbance torques alone: no control, so
        // both filters see the same trajectory by construction.
        let dist = vehicle.disturbances(&truth, &orbit_state, &env);
        truth = dynamics::integrate(&truth, &vehicle.mass, dist.total(), Vec3::zero(), dt);
        sensors.advance_bias(dt);

        let q32 = Quat::new(
            f64_of(fc32.mekf.q.w),
            f64_of(fc32.mekf.q.x),
            f64_of(fc32.mekf.q.y),
            f64_of(fc32.mekf.q.z),
        );
        let split = q32.angle_to(fc64.mekf.q);
        worst_split = worst_split.max(split);

        // What the split means for a drag campaign: an attitude error is an
        // area error, and area-time is the only thing displacement depends on.
        let v_hat = orbit_state.velocity_m_s.normalized().expect("nonzero");
        let a32 = geometry.area_body(q32.rotate_inv(v_hat));
        let a64 = geometry.area_body(fc64.mekf.q.rotate_inv(v_hat));
        let area_err = (a32 - a64).abs() / a64 * 100.0;
        worst_area = worst_area.max(area_err);

        if cycle >= next_report {
            println!(
                "{:>8.2} {:>14.5} {:>14.5} {:>14.6} {:>12.4}",
                cycle as f64 * dt / 3600.0,
                q32.angle_to(truth.q) / DEG,
                fc64.mekf.q.angle_to(truth.q) / DEG,
                split / DEG,
                area_err
            );
            next_report += report_every;
        }
    }

    println!(
        "\nworst f32/f64 split: {:.6} deg   worst area error: {:.4}%",
        worst_split / DEG,
        worst_area
    );
    println!(
        "over a 24 h hold at 0.1 m^2 that is {:.1} m^2-s of area-time error",
        worst_area / 100.0 * 0.1 * 86400.0
    );
}

// =====================================================================
// 3. Closed-loop divergence
// =====================================================================

/// Both precisions each driving their own physics — the operational number.
fn closed_loop_divergence(hours: f64) {
    println!("\n=== 3. Closed loop: each precision flying its own vehicle ===\n");

    let run = |label: &str, f32_mode: bool| {
        let mut sc = Scenario::starting_at(Vec3::new(0.002, -0.001, 0.0015), 555_001, 1000.0);
        sc.q_cmd = Quat::from_axis_angle(Vec3::new(0.2, 0.8, 0.56), 0.6);
        sc.sample_every = 100;
        let report = if f32_mode {
            let mut fc = FlightComputer::<f32>::new();
            sc.run(&mut fc, hours * 3600.0)
        } else {
            let mut fc = FlightComputer::<f64>::new();
            sc.run(&mut fc, hours * 3600.0)
        };
        let p95 = report
            .percentile_after(600.0, 95.0, |s| s.pointing_error_rad)
            .unwrap_or(f64::NAN);
        let worst = report
            .max_after(600.0, |s| s.estimator_error_rad)
            .unwrap_or(f64::NAN);
        println!(
            "  {label:<6} pointing p95 {:.4} deg   worst estimator {:.4} deg",
            p95 / DEG,
            worst / DEG
        );
        (p95, worst)
    };

    let (p95_32, est_32) = run("f32", true);
    let (p95_64, est_64) = run("f64", false);
    println!(
        "\n  difference: pointing p95 {:.4} deg, estimator {:.4} deg",
        (p95_32 - p95_64).abs() / DEG,
        (est_32 - est_64).abs() / DEG
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let hours: f64 = args
        .iter()
        .position(|a| a == "--hours")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(24.0);

    println!("GATE B — characterising f32 against the TLE uncertainty floor");
    println!("Object: FLOCK 4G-15 (NORAD 62678), perigee 471 km");
    println!("Along-track 1-sigma from the ground segment's frozen model,");
    println!("evaluated from the same transcoded constants flight uses:");
    for age in [0.0_f64, 1.0, 2.0, 3.0] {
        println!("  age {age:>4.1} d  ->  {:>8.3} km", tle_sigma_s_km(age));
    }

    propagator_divergence();
    estimator_divergence(hours);
    closed_loop_divergence(hours.min(6.0));
}
