//! The onboard SGP4 port against the reference `sgp4` crate.
//!
//! # Why this is separate from Gate B
//!
//! Gate B asks what *single precision* costs. That question only has a clean
//! answer if the two things being differenced are the same algorithm, so Gate B
//! compares `Sgp4<f32>` against `Sgp4<f64>` — the identical source,
//! monomorphised twice.
//!
//! But a reader is entitled to ask a second question: is the port itself any
//! good? That is what this file answers, in `f64`, against an independent
//! implementation. Keeping the two measurements apart is the whole point —
//! reporting a single combined number would let port error masquerade as a
//! precision finding, or hide one behind the other.

use fsw_core::linalg::Vec3;
use fsw_core::propagate::{flock_4g15_elements, Elements, Sgp4};
use fsw_sim::orbit::FLOCK_4G15_TLE;

/// Propagate the reference implementation, metres and m/s in TEME.
fn reference_at(minutes: f64) -> (Vec3<f64>, Vec3<f64>) {
    let elements = sgp4::Elements::from_tle(
        None,
        FLOCK_4G15_TLE.0.as_bytes(),
        FLOCK_4G15_TLE.1.as_bytes(),
    )
    .expect("archived TLE parses");
    // AFSPC compatibility mode selects WGS72 — the model TLEs are fitted with,
    // the one the ground segment uses, and the one this port implements.
    // `from_elements` would use WGS84 and inject a systematic ~40 m offset
    // that has nothing to do with either implementation being wrong.
    let constants =
        sgp4::Constants::from_elements_afspc_compatibility_mode(&elements).expect("initialises");
    let p = constants
        .propagate(sgp4::MinutesSinceEpoch(minutes))
        .expect("propagates");
    (
        Vec3::new(p.position[0], p.position[1], p.position[2]) * 1000.0,
        Vec3::new(p.velocity[0], p.velocity[1], p.velocity[2]) * 1000.0,
    )
}

fn port_at(minutes: f64) -> (Vec3<f64>, Vec3<f64>) {
    let s = Sgp4::new(flock_4g15_elements::<f64>()).expect("initialises");
    let p = s.propagate(minutes).expect("propagates");
    (p.position_m, p.velocity_m_s)
}

/// The port must track the reference to well inside the TLE uncertainty it is
/// being used against.
///
/// The ground segment's own frozen model gives 0.626 km of along-track
/// 1-sigma uncertainty for this object at zero TLE age, rising to 3.0 km at
/// one day. A port that agreed only to a few kilometres would be useless for
/// Gate B, because its own error would swamp the `f32` signal being looked
/// for. The bound here is 100 m over three days — over six times tighter than
/// the tightest uncertainty figure in the table.
#[test]
fn port_tracks_the_reference_implementation_over_three_days() {
    let mut worst_pos: f64 = 0.0;
    let mut worst_vel: f64 = 0.0;
    let mut worst_at = 0.0;

    // Every 10 minutes for 72 hours.
    for i in 0..=(72 * 6) {
        let t = i as f64 * 10.0;
        let (rp, vp) = port_at(t);
        let (rr, vr) = reference_at(t);
        let dp = (rp - rr).norm();
        let dv = (vp - vr).norm();
        if dp > worst_pos {
            worst_pos = dp;
            worst_at = t;
        }
        worst_vel = worst_vel.max(dv);
    }

    println!(
        "port vs reference over 72 h: worst position {:.1} m at t = {:.0} min, \
         worst velocity {:.4} m/s",
        worst_pos, worst_at, worst_vel
    );
    assert!(
        worst_pos < 100.0,
        "port diverges from the reference by {worst_pos:.1} m, which would \
         contaminate Gate B's f32 measurement"
    );
    assert!(worst_vel < 0.2, "velocity divergence {worst_vel:.4} m/s");
}

#[test]
fn port_matches_the_reference_closely_at_epoch() {
    let (rp, vp) = port_at(0.0);
    let (rr, vr) = reference_at(0.0);
    let dp = (rp - rr).norm();
    println!(
        "at epoch: position {dp:.3} m, velocity {:.5} m/s",
        (vp - vr).norm()
    );
    assert!(dp < 10.0, "epoch position differs by {dp:.3} m");
}

/// The elements hard-coded in `fsw-core` must actually be the TLE the
/// simulator flies. A transcription slip here would make every comparison in
/// this file meaningless while still passing.
#[test]
fn hardcoded_elements_match_the_archived_tle() {
    let parsed = sgp4::Elements::from_tle(
        None,
        FLOCK_4G15_TLE.0.as_bytes(),
        FLOCK_4G15_TLE.1.as_bytes(),
    )
    .expect("parses");
    let ours: Elements<f64> = flock_4g15_elements();
    let deg = std::f64::consts::PI / 180.0;

    // The crate reports mean motion in rev/day and angles in degrees.
    let n0_rad_min = parsed.mean_motion * std::f64::consts::TAU / 1440.0;
    assert!(
        (ours.n0 - n0_rad_min).abs() < 1e-12,
        "mean motion {} vs {}",
        ours.n0,
        n0_rad_min
    );
    assert!((ours.ecc - parsed.eccentricity).abs() < 1e-9);
    assert!((ours.inc - parsed.inclination * deg).abs() < 1e-9);
    assert!((ours.raan - parsed.right_ascension * deg).abs() < 1e-9);
    assert!((ours.argp - parsed.argument_of_perigee * deg).abs() < 1e-9);
    assert!((ours.m0 - parsed.mean_anomaly * deg).abs() < 1e-9);
    assert!((ours.bstar - parsed.drag_term).abs() < 1e-12);
}

/// Drag has to actually be doing something, or the B* path is untested.
#[test]
fn the_orbit_decays_over_three_days() {
    let (r0, _) = port_at(0.0);
    let (r3, _) = port_at(3.0 * 1440.0);
    // Compare mean radius rather than instantaneous, which oscillates.
    let mut early = 0.0;
    let mut late = 0.0;
    for i in 0..94 {
        early += port_at(i as f64).0.norm();
        late += port_at(3.0 * 1440.0 + i as f64).0.norm();
    }
    early /= 94.0;
    late /= 94.0;
    println!(
        "mean radius {:.1} km -> {:.1} km over three days ({:.1} m of decay)",
        early / 1000.0,
        late / 1000.0,
        early - late
    );
    assert!(
        late < early,
        "a B* of 4e-4 must produce measurable decay; got {early} -> {late}"
    );
    let _ = (r0, r3);
}
