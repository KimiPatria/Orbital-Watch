//! Phase 1 acceptance criteria, run against the closed loop.
//!
//! These are the numbers the phase 1 plan commits to:
//!
//! * detumble from 15 deg/s to under 0.5 deg/s within three orbits,
//! * hold a commanded attitude to under 2 degrees, 95th percentile, in steady
//!   state,
//! * estimator converges to under 1 degree within 120 s.
//!
//! The flight computer runs in `f32`, because that is what the target's FPU
//! offers and therefore what has to actually meet these numbers. A `f64` run
//! of the same scenario is included as a control — not as a Gate B result,
//! which needs a far more careful treatment, but so that a failure can be
//! attributed to the algorithm rather than to precision.
//!
//! # A note on start times
//!
//! FLOCK 4G-15's TLE epoch falls inside a 740 s eclipse. Attitude acquisition
//! needs *two* non-parallel reference vectors, and in shadow there is only
//! one, so scenarios about acquisition start in sunlight and say so. The
//! eclipse case is not swept under the rug — it has its own test below, with
//! the longer bound it actually deserves.

use fsw_core::attitude::Quat;
use fsw_core::linalg::Vec3;
use fsw_core::modes::{FlightComputer, Mode};
use fsw_sim::Scenario;

const DEG: f64 = std::f64::consts::PI / 180.0;
/// FLOCK 4G-15's period, near enough.
const ORBIT_S: f64 = 5_654.0;
/// An offset that lands in the sunlit stretch (740..4230 s after epoch).
/// See `examples/eclipse_scan.rs`.
const SUNLIT_START_S: f64 = 1_000.0;

/// Detumble from a violent tumble using magnetorquers alone.
///
/// 15 deg/s is a realistic worst case for a CubeSat just released from a
/// deployer. B-dot can only damp the rate component perpendicular to **B**, so
/// the requirement is stated in orbits rather than minutes: the field
/// direction has to sweep before every axis gets damped.
#[test]
fn detumbles_from_fifteen_degrees_per_second_within_three_orbits() {
    let mut sc = Scenario::new(Vec3::new(0.15, -0.18, 0.12), 20_260_728);
    let mag = sc.state.omega.norm();
    sc.state.omega = sc.state.omega * (15.0 * DEG / mag);
    sc.sample_every = 100; // every 10 s

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 3.0 * ORBIT_S);

    let final_rate = report.last().expect("samples recorded").rate_true;
    println!(
        "detumble: 15.00 deg/s -> {:.4} deg/s over three orbits",
        final_rate / DEG
    );
    if let Some(t) = report.time_to_settle_below(0.5 * DEG) {
        println!(
            "  crossed 0.5 deg/s at {t:.0} s ({:.2} orbits)",
            t / ORBIT_S
        );
    }

    assert!(
        final_rate < 0.5 * DEG,
        "expected under 0.5 deg/s after three orbits, got {:.4} deg/s",
        final_rate / DEG
    );
}

/// The estimator has to converge from a poor initial guess quickly.
///
/// "Poor" here is a 57-degree initial attitude error and a 0.6 deg/s gyro
/// bias, with no prior knowledge beyond the sensors.
#[test]
fn estimator_converges_within_two_minutes() {
    let mut sc = Scenario::starting_at(Vec3::new(0.002, -0.001, 0.0015), 7_770_001, SUNLIT_START_S);
    sc.sample_every = 5; // every 0.5 s

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 300.0);

    let t = report.time_to_estimator_below(1.0 * DEG);
    let final_err = report.last().expect("samples").estimator_error_rad;
    println!(
        "estimator: reached 1 deg at {:?} s, final error {:.3} deg",
        t.map(|x| x.round()),
        final_err / DEG
    );

    let t = t.expect("estimator must converge to under 1 degree");
    assert!(
        t <= 120.0,
        "estimator took {t:.0} s to reach 1 degree, budget is 120 s"
    );
}

/// Acquisition starting in eclipse, where only one reference vector exists.
///
/// This is not a failure mode, it is geometry: TRIAD needs two non-parallel
/// references and the sun sensors are dark. The filter holds on the
/// magnetometer alone and takes its deterministic fix at sunrise. The honest
/// bound is therefore "shortly after the terminator", not 120 s, and the test
/// says so rather than quietly starting the scenario somewhere friendlier.
#[test]
fn acquisition_from_eclipse_waits_for_sunrise_and_then_converges() {
    // Start at the TLE epoch, which is 740 s before sunrise.
    let mut sc = Scenario::new(Vec3::new(0.002, -0.001, 0.0015), 5_150_505);
    sc.sample_every = 20; // every 2 s

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 1_800.0);

    let t = report
        .time_to_estimator_below(1.0 * DEG)
        .expect("must converge once the sun is available");
    println!("eclipse-start acquisition: reached 1 deg at {t:.0} s (sunrise is ~740 s)");

    assert!(
        t > 700.0,
        "converging before sunrise would mean the sun sensor is being read in \
         shadow; got {t:.0} s"
    );
    assert!(
        t < 1_100.0,
        "should converge within a few minutes of sunrise, took {t:.0} s"
    );
}

/// Steady-state pointing with the wheels closed around the estimate.
///
/// The 95th percentile is measured after the loop has reached Nominal and had
/// time to settle, because the criterion is about holding an attitude, not
/// about how fast it slews to one.
#[test]
fn holds_a_commanded_attitude_to_two_degrees() {
    let mut sc =
        Scenario::starting_at(Vec3::new(0.001, -0.0008, 0.0005), 4_242_424, SUNLIT_START_S);
    sc.q_cmd = Quat::from_axis_angle(Vec3::new(0.2, 0.8, 0.56), 0.6);
    sc.sample_every = 10; // every 1 s

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2.0 * ORBIT_S);

    let reached = report
        .reached_mode(Mode::Nominal)
        .expect("the loop must reach Nominal");
    let settle = reached + 600.0;

    let p95 = report
        .percentile_after(settle, 95.0, |s| s.pointing_error_rad)
        .expect("samples after settling");
    let worst = report
        .max_after(settle, |s| s.pointing_error_rad)
        .expect("samples after settling");
    println!(
        "pointing: Nominal at {reached:.0} s; after settling p95 = {:.3} deg, \
         worst = {:.3} deg",
        p95 / DEG,
        worst / DEG
    );

    assert!(
        p95 < 2.0 * DEG,
        "95th percentile pointing error {:.3} deg exceeds 2 deg",
        p95 / DEG
    );
}

/// Momentum must stay well inside the wheels over a long hold, or phase 3's
/// feasibility question is answered before it is asked.
#[test]
fn wheel_momentum_stays_inside_storage_over_two_orbits() {
    let mut sc = Scenario::starting_at(Vec3::new(0.001, -0.0008, 0.0005), 909_090, SUNLIT_START_S);
    sc.q_cmd = Quat::from_axis_angle(Vec3::unit_y(), 0.4);
    sc.sample_every = 10;

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2.0 * ORBIT_S);

    let reached = report.reached_mode(Mode::Nominal).expect("reaches Nominal");
    let worst = report
        .max_after(reached, |s| s.wheel_momentum_fraction)
        .expect("samples");
    println!("momentum: worst storage fraction {:.1}%", worst * 100.0);
    assert!(
        worst < 0.8,
        "wheel momentum reached {:.0}% of storage; dumping is not keeping up",
        worst * 100.0
    );
}

/// The estimator must survive eclipse entry and exit.
///
/// Sun sensors return nothing in shadow, so for roughly a third of every orbit
/// the filter runs on the magnetometer alone. If it were quietly treating a
/// dark sensor as a measurement, the error would spike at the terminator.
#[test]
fn estimator_survives_eclipse_transitions() {
    let mut sc = Scenario::starting_at(Vec3::new(0.001, -0.0008, 0.0005), 31_337, SUNLIT_START_S);
    sc.sample_every = 10;

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2.0 * ORBIT_S);

    let fraction = report.eclipse_fraction();
    assert!(
        (0.1..0.5).contains(&fraction),
        "scenario must actually contain eclipses, got {fraction:.2}"
    );

    let worst = report
        .max_after(300.0, |s| s.estimator_error_rad)
        .expect("samples");
    println!(
        "eclipse: {:.0}% of the run in shadow; worst estimator error after \
         convergence {:.2} deg",
        fraction * 100.0,
        worst / DEG
    );
    assert!(
        worst < 5.0 * DEG,
        "estimator error reached {:.2} deg across eclipse transitions",
        worst / DEG
    );
}

/// Control: the same scenario in `f64`.
///
/// Not a Gate B result — that needs a much more careful treatment — but it
/// separates "the algorithm does not work" from "`f32` cannot do this", which
/// are very different failures and were genuinely confused during
/// development.
#[test]
fn f64_control_run_agrees_that_the_loop_works() {
    let mut sc = Scenario::starting_at(Vec3::new(0.002, -0.001, 0.0015), 7_770_001, SUNLIT_START_S);
    sc.sample_every = 5;

    let mut fc = FlightComputer::<f64>::new();
    let report = sc.run(&mut fc, 300.0);

    let t = report
        .time_to_estimator_below(1.0 * DEG)
        .expect("f64 estimator must converge");
    println!("f64 control: reached 1 deg at {t:.0} s");
    assert!(t <= 120.0);
}
