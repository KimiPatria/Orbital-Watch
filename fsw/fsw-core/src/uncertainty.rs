//! The ground segment's calibrated TLE-uncertainty model, onboard.
//!
//! # Why this exists at all
//!
//! Phase 4 lets the spacecraft assess a conjunction itself rather than waiting
//! for a schedule. To do that it needs the same position uncertainty the ground
//! segment feeds its collision-probability integral — and that uncertainty is a
//! *learned* quantity, not a physical constant, so it has to come across as
//! data rather than being re-derived here.
//!
//! # Frozen, transcoded, never refitted
//!
//! [`generated::uncertainty_model`] is emitted from the ground segment's frozen
//! JSON artifact by `backend/scripts/export_flight_model.py`. Nothing in this
//! crate fits anything. If flight and ground ever disagree about how uncertain
//! the catalogue is, it is because the generated file is stale, which is a
//! build-time problem rather than a silent numerical one.
//!
//! # What the numbers mean
//!
//! The model predicts **calibrated quantiles** of |position error|, not a
//! Gaussian sigma: `log q_p = coef_p . features + conformal_offset[regime]`.
//! The offset is a split-conformal correction measured on held-out objects, so
//! `quantile(0.954)` is an interval that contained the true error 94.7–95.5% of
//! the time out of sample rather than one that assumed it would.
//!
//! [`sigma_rsw_km`] converts to the equivalent Gaussian the Pc integral needs,
//! matched in the *body* of the distribution (the anchor level) because Pc
//! scales as 1/sigma^2 and matching in the tail would inflate sigma and
//! under-state the probability. The ground segment documents the same choice
//! and both read the anchor from the same generated constant.
//!
//! # Precision
//!
//! Generic over [`Real`] like everything else here, so the same source runs in
//! `f64` on the host and `f32` on the MCU and the difference is measurable
//! rather than assumed.

use crate::generated::uncertainty_model as m;
use crate::linalg::Vec3;
use crate::real::{lit, Real};

/// Number of features in the model's feature vector.
pub const N_FEATURES: usize = 5;

/// Index of a component in the artifact's `[R, S, W]` ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Component {
    Radial = 0,
    AlongTrack = 1,
    CrossTrack = 2,
}

/// The orbit properties the model conditions on.
#[derive(Debug, Clone, Copy)]
pub struct OrbitFeatures<T> {
    pub age_days: T,
    pub perigee_alt_km: T,
    pub ecc: T,
    pub bstar: T,
}

/// Feature vector, matching `backend/app/ml/features.py::uncertainty_features`
/// term for term including its clamps.
///
/// The clamps are not defensive coding: they are part of the fitted model. The
/// training data was transformed through exactly these bounds, so evaluating
/// outside them would be extrapolating a fit that never saw the region. In
/// particular the perigee term saturates above ~2800 km, which is why the
/// ground segment documents GEO as close to out of domain.
pub fn features<T: Real>(f: OrbitFeatures<T>) -> [T; N_FEATURES] {
    let age = if f.age_days > T::zero() {
        f.age_days
    } else {
        T::zero()
    };
    let perigee = clamp(
        (f.perigee_alt_km - lit::<T>(800.0)) / lit::<T>(400.0),
        lit::<T>(-2.5),
        lit::<T>(5.0),
    );
    let ecc = clamp(f.ecc, T::zero(), T::one());
    // log10(|bstar| + 1e-9), matching the Python term exactly.
    let bstar = clamp(
        (log10(f.bstar.abs() + lit::<T>(1e-9)) + lit::<T>(5.0)) / lit::<T>(2.0),
        lit::<T>(-3.0),
        lit::<T>(3.0),
    );
    [(T::one() + age).ln(), perigee, ecc, bstar, T::one()]
}

#[inline]
fn clamp<T: Real>(v: T, lo: T, hi: T) -> T {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline]
fn log10<T: Real>(v: T) -> T {
    v.ln() / lit::<T>(core::f64::consts::LN_10)
}

/// Conformal calibration bin for a perigee altitude.
pub fn regime_index<T: Real>(perigee_alt_km: T) -> usize {
    for (i, ceiling) in m::REGIME_MAX_PERIGEE_KM.iter().enumerate() {
        if perigee_alt_km <= lit::<T>(*ceiling as f64) {
            return i;
        }
    }
    m::REGIME_MAX_PERIGEE_KM.len() - 1
}

/// Index of a trained level, or `None` if it was never calibrated.
///
/// Refusing an untrained level rather than interpolating is deliberate: an
/// interpolated quantile carries no measured coverage, and the whole point of
/// this model is that its intervals mean something.
pub fn level_index(level: f32) -> Option<usize> {
    m::LEVELS.iter().position(|l| (l - level).abs() < 1e-6)
}

/// Calibrated `level` quantile of |position error|, km, in [R, S, W].
pub fn quantile_rsw_km<T: Real>(level: f32, f: OrbitFeatures<T>) -> Option<Vec3<T>> {
    let li = level_index(level)?;
    let ri = regime_index(f.perigee_alt_km);
    let x = features(f);
    let mut out = [T::zero(); 3];
    for (c, slot) in out.iter_mut().enumerate() {
        let coef = &m::QUANTILE_COEF[c][li];
        let mut acc = T::zero();
        for (xi, ci) in x.iter().zip(coef.iter()) {
            acc = acc + lit::<T>(*ci as f64) * *xi;
        }
        acc = acc + lit::<T>(m::CONFORMAL_OFFSET[c][li][ri] as f64);
        *slot = clamp(
            acc.exp(),
            lit::<T>(m::SIGMA_FLOOR_KM[c] as f64),
            lit::<T>(m::SIGMA_CAP_KM[c] as f64),
        );
    }
    Some(Vec3::from_array(out))
}

/// Equivalent-Gaussian 1-sigma position error, km, in [R, S, W].
///
/// This is what the Pc integral consumes. See the module docs for why the
/// equivalence is struck at the anchor level rather than in the tail.
pub fn sigma_rsw_km<T: Real>(f: OrbitFeatures<T>) -> Vec3<T> {
    match quantile_rsw_km(m::ANCHOR_LEVEL, f) {
        Some(q) => {
            let z = lit::<T>(m::ANCHOR_Z as f64);
            let a = q.to_array();
            Vec3::new(a[0] / z, a[1] / z, a[2] / z)
        }
        // The anchor level is generated from the same artifact as the levels
        // table, so this is unreachable unless the generated file is malformed.
        None => Vec3::splat(lit::<T>(m::SIGMA_CAP_KM[1] as f64)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_increase_with_level() {
        let f = OrbitFeatures::<f64> {
            age_days: 2.0,
            perigee_alt_km: 500.0,
            ecc: 0.001,
            bstar: 5e-5,
        };
        let mut prev: Option<Vec3<f64>> = None;
        for level in m::LEVELS {
            let q = quantile_rsw_km(level, f).expect("trained level");
            if let Some(p) = prev {
                for i in 0..3 {
                    assert!(
                        q.to_array()[i] >= p.to_array()[i] - 1e-9,
                        "level {level} tightened component {i}"
                    );
                }
            }
            prev = Some(q);
        }
    }

    #[test]
    fn error_grows_with_tle_age() {
        let mk = |age| OrbitFeatures::<f64> {
            age_days: age,
            perigee_alt_km: 500.0,
            ecc: 0.001,
            bstar: 5e-5,
        };
        let young = sigma_rsw_km(mk(0.5)).to_array();
        let old = sigma_rsw_km(mk(6.0)).to_array();
        for i in 0..3 {
            assert!(old[i] >= young[i], "component {i} shrank with staleness");
        }
    }

    #[test]
    fn along_track_dominates() {
        // The physics check: drag mis-modelling accumulates along the
        // direction of motion, so S must exceed R at any meaningful age.
        let s = sigma_rsw_km(OrbitFeatures::<f64> {
            age_days: 3.0,
            perigee_alt_km: 500.0,
            ecc: 0.001,
            bstar: 5e-5,
        })
        .to_array();
        assert!(s[1] > s[0], "along-track did not dominate radial");
    }

    #[test]
    fn untrained_level_is_refused_not_interpolated() {
        let f = OrbitFeatures::<f64> {
            age_days: 1.0,
            perigee_alt_km: 500.0,
            ecc: 0.001,
            bstar: 5e-5,
        };
        assert!(quantile_rsw_km(0.80, f).is_none());
    }

    #[test]
    fn regime_bins_are_ordered_and_total() {
        assert_eq!(regime_index(400.0_f64), 0);
        assert_eq!(regime_index(700.0_f64), 1);
        assert_eq!(regime_index(1200.0_f64), 2);
        assert_eq!(regime_index(35_780.0_f64), 4);
    }
}
