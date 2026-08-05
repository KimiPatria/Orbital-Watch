//! Phase 4 acceptance: onboard Pc must agree with the ground segment.
//!
//! `cargo xtask phase4-pc` prints the full table; this is the same comparison
//! as a pass/fail gate so a regression fails CI rather than waiting to be
//! noticed in a report nobody reran.
//!
//! The budgets are set from measurement and are deliberately far looser than
//! the measured values, so this fails on a *structural* regression — a lost
//! branch, a reintroduced cancellation — rather than on the last digit.

use fsw_core::conjunction::{assess, covariance_teme, pc_2d};
use fsw_core::linalg::Vec3;
use fsw_core::real::Real;
use fsw_core::uncertainty::{sigma_rsw_km, OrbitFeatures};
use fsw_sim::generated::conjunction_cases::{GroundCase, CASES};

const MIN_REL_SPEED_KM_S: f64 = 0.05;

fn feat<T: Real>(f: [f64; 4]) -> OrbitFeatures<T> {
    OrbitFeatures {
        age_days: T::lit(f[0]),
        perigee_alt_km: T::lit(f[1]),
        ecc: T::lit(f[2]),
        bstar: T::lit(f[3]),
    }
}

fn km<T: Real>(v: [f64; 3]) -> Vec3<T> {
    Vec3::new(
        T::lit(v[0] / 1000.0),
        T::lit(v[1] / 1000.0),
        T::lit(v[2] / 1000.0),
    )
}

fn pc_with_ground_sigma<T: Real>(c: &GroundCase) -> T {
    let (r1, v1) = (km::<T>(c.r1_m), km::<T>(c.v1_m_s));
    let (r2, v2) = (km::<T>(c.r2_m), km::<T>(c.v2_m_s));
    let s1 = Vec3::new(
        T::lit(c.sigma_a_km[0]),
        T::lit(c.sigma_a_km[1]),
        T::lit(c.sigma_a_km[2]),
    );
    let s2 = Vec3::new(
        T::lit(c.sigma_b_km[0]),
        T::lit(c.sigma_b_km[1]),
        T::lit(c.sigma_b_km[2]),
    );
    let c1 = covariance_teme(s1, r1, v1).expect("asset covariance");
    let c2 = covariance_teme(s2, r2, v2).expect("object covariance");
    pc_2d(
        r1,
        v1,
        r2,
        v2,
        c1,
        c2,
        T::lit(c.hbr_km),
        T::lit(MIN_REL_SPEED_KM_S),
    )
    .expect("screened encounters are not quasi-co-orbital")
    .pc
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// A case set of zeros would agree with any implementation, so the comparisons
/// below would all pass while measuring nothing.
#[test]
fn the_cases_can_actually_discriminate() {
    assert!(CASES.len() >= 8, "too few cases to conclude anything");
    let live = CASES
        .iter()
        .filter(|c| c.pc > 0.0 && c.pc.is_finite())
        .count();
    assert_eq!(
        live,
        CASES.len(),
        "{} of {} exported cases have a zero or non-finite ground Pc",
        CASES.len() - live,
        CASES.len()
    );
}

#[test]
fn formulation_matches_the_ground_segment_in_f64() {
    // Same algorithm, same precision, independent implementation: any gap here
    // is a porting error, not a precision cost. Measured worst: 2.3e-13.
    let mut worst = 0.0_f64;
    for c in CASES.iter() {
        worst = worst.max(rel(pc_with_ground_sigma::<f64>(c), c.pc));
    }
    assert!(worst < 1e-9, "f64 port diverged from ground by {worst:e}");
}

#[test]
fn f32_cost_stays_far_below_the_uncertainty_it_models() {
    // The phase 4 number. Measured worst: 3.0e-4, against Pc values whose own
    // calibrated band spans orders of magnitude.
    let mut worst = 0.0_f64;
    for c in CASES.iter() {
        let g = pc_with_ground_sigma::<f64>(c);
        worst = worst.max(rel(pc_with_ground_sigma::<f32>(c) as f64, g));
    }
    assert!(worst < 1e-2, "f32 Pc diverged by {worst:e}");
}

#[test]
fn onboard_end_to_end_matches_ground() {
    // Features in, model evaluated onboard, covariance built onboard - what
    // the spacecraft would actually do with no ground contact.
    let mut worst = 0.0_f64;
    for c in CASES.iter() {
        let got = assess(
            km::<f32>(c.r1_m),
            km::<f32>(c.v1_m_s),
            feat::<f32>(c.feat_a),
            km::<f32>(c.r2_m),
            km::<f32>(c.v2_m_s),
            feat::<f32>(c.feat_b),
            f32::lit(c.hbr_km),
            f32::lit(MIN_REL_SPEED_KM_S),
        )
        .expect("assessable");
        worst = worst.max(rel(got.pc as f64, c.pc));
    }
    assert!(worst < 1e-2, "onboard Pc diverged from ground by {worst:e}");
}

/// The transcoded model must reproduce the artifact it came from. A failure
/// here means the generated file is stale, which is the one way flight and
/// ground can silently disagree about how uncertain the catalogue is.
#[test]
fn onboard_uncertainty_model_matches_the_frozen_artifact() {
    let mut worst = 0.0_f64;
    for c in CASES.iter() {
        for (f, want) in [(c.feat_a, c.sigma_a_km), (c.feat_b, c.sigma_b_km)] {
            let got = sigma_rsw_km::<f32>(feat::<f32>(f)).to_array();
            for k in 0..3 {
                worst = worst.max(rel(got[k] as f64, want[k]));
            }
        }
    }
    assert!(
        worst < 1e-5,
        "flight uncertainty model differs from the artifact by {worst:e} - \
         regenerate with backend/scripts/export_flight_model.py"
    );
}

/// The regime that broke the first f32 implementation: a small hard-body
/// radius against a large covariance drives `u` to ~1e-6, where computing the
/// Poisson tail as `1 - cdf` rounds to exactly zero in single precision.
#[test]
fn tiny_hard_body_against_large_covariance_does_not_collapse_to_zero() {
    use fsw_core::linalg::Mat3;
    let r1 = Vec3::new(7000.0_f32, 0.0, 0.0);
    let v1 = Vec3::new(0.0, 7.5, 0.0);
    let r2 = r1 + Vec3::new(0.0, 0.0, 2.0);
    let v2 = Vec3::new(7.5_f32, 0.0, 0.0);
    // 10 m hard body, 20 km sigma - u ~ 2.5e-7.
    let c = Mat3::diagonal(Vec3::splat(400.0_f32));
    let got = pc_2d(r1, v1, r2, v2, c, c, 0.01, 0.05).expect("assessable");
    assert!(
        got.pc > 0.0,
        "Pc collapsed to exactly zero - the 1-cdf cancellation is back"
    );
    // The f64 answer for the same inputs, to confirm it is the right nonzero.
    let r1 = Vec3::new(7000.0_f64, 0.0, 0.0);
    let v1 = Vec3::new(0.0, 7.5, 0.0);
    let r2 = r1 + Vec3::new(0.0, 0.0, 2.0);
    let v2 = Vec3::new(7.5_f64, 0.0, 0.0);
    let c = Mat3::diagonal(Vec3::splat(400.0_f64));
    let want = pc_2d(r1, v1, r2, v2, c, c, 0.01, 0.05).unwrap().pc;
    assert!(rel(got.pc as f64, want) < 1e-3, "{} vs {want}", got.pc);
}
