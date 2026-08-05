//! Phase 4 fault injection: does the vehicle survive its hardware misbehaving?
//!
//! Every other acceptance suite here measures how *well* the flight software
//! flies. This one measures whether it fails safely, which is a different
//! question and the one that decides whether autonomy is defensible at all — a
//! spacecraft that assesses its own conjunctions is a spacecraft acting on
//! sensor data with nobody checking it in real time.
//!
//! Each test states the failure it is looking for, not just the fault it
//! injects. "Recovers" is defined per fault rather than as a single blanket
//! assertion, because the correct response to a lost magnetometer is not the
//! correct response to a lost gyro.
//!
//! Run with `cargo test -p fsw-sim --release --test phase4_faults`.

use fsw_core::linalg::Vec3;
use fsw_core::modes::{FlightComputer, Mode};
use fsw_sim::faults::{FaultInjector, FaultKind, FaultWindow};
use fsw_sim::Scenario;

const DEG: f64 = std::f64::consts::PI / 180.0;

/// A vehicle already flying: low rate, started in sunlight so the two-vector
/// fix is available before the fault lands.
fn settled_scenario(seed: u64) -> Scenario {
    Scenario::starting_at(Vec3::new(0.002, -0.001, 0.0015), seed, 1000.0)
}

fn window(kind: FaultKind, start_s: f64, end_s: f64) -> FaultInjector {
    FaultInjector::new(vec![FaultWindow {
        kind,
        start_s,
        end_s,
    }])
}

/// Worst estimator error over a time range, degrees.
fn worst_error_between(report: &fsw_sim::ScenarioReport, from_s: f64, to_s: f64) -> f64 {
    report
        .samples
        .iter()
        .filter(|s| s.t_s >= from_s && s.t_s < to_s)
        .map(|s| s.estimator_error_rad / DEG)
        .fold(0.0, f64::max)
}

// ---------------------------------------------------------------------------
// Magnetometer
// ---------------------------------------------------------------------------

/// A magnetometer dropout must not throw away the attitude solution.
///
/// The estimator still has a gyro, so it should coast on propagation and drift
/// slowly rather than diverging. The failure being looked for is a filter that
/// treats "no measurement" as "measurement of zero" and slams the state.
#[test]
fn magnetometer_dropout_coasts_and_recovers() {
    let mut sc = settled_scenario(4001);
    sc.faults = window(FaultKind::MagnetometerDropout, 600.0, 900.0);
    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 1800.0);

    let before = worst_error_between(&report, 400.0, 600.0);
    let during = worst_error_between(&report, 600.0, 900.0);
    let after = worst_error_between(&report, 1500.0, 1800.0);
    println!("mag dropout: before {before:.3} deg, during {during:.3} deg, after {after:.3} deg");

    assert!(
        during < 15.0,
        "estimator diverged to {during:.1} deg with the magnetometer gone"
    );
    assert!(
        after <= before.max(1.0) * 2.0,
        "estimator did not recover after the magnetometer returned: \
         {after:.3} deg against {before:.3} deg before the fault"
    );
}

/// A **stuck** magnetometer is the dangerous one, because the data looks fine.
///
/// The filter will happily fuse a constant field vector and grow confident
/// about an attitude that is drifting away from truth. What must not happen is
/// the vehicle ending the run still confidently wrong: once the sensor recovers,
/// real measurements have to pull it back.
#[test]
fn stuck_magnetometer_does_not_leave_the_filter_confidently_wrong() {
    let mut sc = settled_scenario(4002);
    sc.faults = window(FaultKind::MagnetometerStuck, 600.0, 1200.0);
    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2400.0);

    let during = worst_error_between(&report, 600.0, 1200.0);
    let after = worst_error_between(&report, 2100.0, 2400.0);
    println!("stuck mag: during {during:.3} deg, after recovery {after:.3} deg");

    assert!(
        after < 5.0,
        "the filter was still {after:.1} deg out 900 s after the sensor \
         recovered - a stuck reading permanently captured it"
    );
}

// ---------------------------------------------------------------------------
// Gyro
// ---------------------------------------------------------------------------

/// A gyro dropout leaves the filter coasting on a held rate. It must not
/// destabilise the control loop while it does.
#[test]
fn gyro_dropout_does_not_destabilise_the_loop() {
    let mut sc = settled_scenario(4003);
    sc.faults = window(FaultKind::GyroDropout, 600.0, 780.0);
    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 1800.0);

    let worst_rate = report
        .samples
        .iter()
        .filter(|s| s.t_s >= 600.0)
        .map(|s| s.rate_true)
        .fold(0.0, f64::max);
    let after = worst_error_between(&report, 1500.0, 1800.0);
    println!(
        "gyro dropout: worst body rate after fault {:.4} deg/s, estimator after {after:.3} deg",
        worst_rate / DEG
    );

    assert!(
        worst_rate / DEG < 3.0,
        "the vehicle was tumbling at {:.2} deg/s after a gyro dropout",
        worst_rate / DEG
    );
    assert!(after < 5.0, "estimator did not recover: {after:.2} deg");
}

/// A hard gyro bias step is not the slow random walk the filter is tuned for.
/// The bias state should absorb it rather than the attitude state doing so.
#[test]
fn gyro_bias_step_is_absorbed_by_the_bias_state() {
    let mut sc = settled_scenario(4004);
    // 0.3 deg/s on every axis: far larger than the modelled random walk.
    sc.faults = window(FaultKind::GyroBiasStep { rad_s: 0.3 * DEG }, 600.0, 2400.0);
    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2400.0);

    let transient = worst_error_between(&report, 600.0, 900.0);
    let settled = worst_error_between(&report, 2100.0, 2400.0);
    println!("bias step: transient {transient:.2} deg, settled {settled:.2} deg");

    assert!(
        settled < transient.max(1.0),
        "the filter never adapted to the bias step: {settled:.2} deg settled \
         against a {transient:.2} deg transient"
    );
    assert!(
        settled < 10.0,
        "estimator still {settled:.1} deg out 30 min after a bias step"
    );
}

// ---------------------------------------------------------------------------
// Sun sensor and the mode gate
// ---------------------------------------------------------------------------

/// The mode gate must not promote to Nominal on one reference vector.
///
/// This is the failure `modes.rs` documents: with only the magnetometer, one
/// attitude degree of freedom is unobservable, but the covariance does not stay
/// honest about it — a tumbling vehicle makes different directions momentarily
/// observable and the variance collapses in all three. The gate therefore
/// requires a deterministic two-vector fix, and losing the sun sensor from a
/// cold start must keep the vehicle out of Nominal rather than into it.
#[test]
fn losing_the_sun_sensor_from_cold_keeps_the_wheels_out_of_the_loop() {
    let mut sc = settled_scenario(4005);
    // Fault from t=0: no two-vector fix is ever available.
    sc.faults = window(FaultKind::SunSensorDropout, 0.0, 3600.0);
    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 3600.0);

    let entered_nominal = report.samples.iter().any(|s| s.mode == Mode::Nominal);
    let worst = report
        .samples
        .iter()
        .map(|s| s.estimator_error_rad / DEG)
        .fold(0.0, f64::max);
    println!(
        "sun sensor lost from cold: entered Nominal = {entered_nominal}, \
         worst estimator error {worst:.1} deg"
    );

    assert!(
        !entered_nominal,
        "the vehicle closed the wheel loop with only one reference vector - \
         the two-vector gate has regressed and a confident-but-wrong filter \
         can now fly the spacecraft"
    );
}

/// Losing the sun sensor *after* a fix must not undo the fix.
#[test]
fn losing_the_sun_sensor_after_a_fix_is_survivable() {
    let mut sc = settled_scenario(4006);
    sc.faults = window(FaultKind::SunSensorDropout, 900.0, 1800.0);
    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2700.0);

    let during = worst_error_between(&report, 900.0, 1800.0);
    let after = worst_error_between(&report, 2400.0, 2700.0);
    println!("sun sensor lost after fix: during {during:.2} deg, after {after:.2} deg");
    assert!(
        during < 15.0,
        "estimator drifted {during:.1} deg on the magnetometer alone"
    );
    assert!(after < 5.0, "did not recover: {after:.2} deg");
}

// ---------------------------------------------------------------------------
// The clean-run guard
// ---------------------------------------------------------------------------

/// A scenario with no faults configured must be bit-identical to one built
/// without the injector at all.
///
/// This is the test that keeps the fault machinery honest. If wiring the
/// injector in changed the nominal path even slightly, every acceptance number
/// measured before phase 4 would silently be measuring something else.
#[test]
fn an_empty_injector_changes_nothing() {
    let mut a = settled_scenario(4007);
    let mut fc_a = FlightComputer::<f32>::new();
    let ra = a.run(&mut fc_a, 600.0);

    let mut b = settled_scenario(4007);
    b.faults = FaultInjector::new(vec![]);
    let mut fc_b = FlightComputer::<f32>::new();
    let rb = b.run(&mut fc_b, 600.0);

    assert_eq!(ra.samples.len(), rb.samples.len());
    for (x, y) in ra.samples.iter().zip(rb.samples.iter()) {
        assert_eq!(
            x.estimator_error_rad, y.estimator_error_rad,
            "the fault injector perturbed a clean run at t={}",
            x.t_s
        );
        assert_eq!(x.mode, y.mode);
    }
}
