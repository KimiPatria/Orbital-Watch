//! Onboard collision probability — the short-encounter 2D formulation.
//!
//! # What this is for
//!
//! Phase 4's question is whether a spacecraft can assess its own conjunction
//! rather than waiting for the ground to send a schedule. That means computing
//! Pc onboard, in `f32`, and the deliverable is *the size of the disagreement*
//! with the ground segment's `f64` answer — the same shape of result Gate B
//! produced for the propagator.
//!
//! # Why the same formulation and not a cheaper one
//!
//! Exactly the argument [`crate::propagate`] makes for being a faithful SGP4
//! port rather than Kepler-plus-J2. If the onboard method differed from the
//! ground method, a difference in the answers would measure *model* choice and
//! the precision question would be unanswerable. So this mirrors
//! `backend/app/astro/pc.py` step for step, including its branch structure:
//! Chan's series in the normal regime, an analytic 1D fallback when the series
//! would need too many terms.
//!
//! # Chan's series
//!
//! With `u = R^2/(sx sy)` and `v = (mx/sx)^2 + (my/sy)^2`,
//!
//! ```text
//! Pc = sum_m Poisson(m; v/2) * P[Poisson(u/2) > m]
//! ```
//!
//! built iteratively so no factorial or power is ever formed. Exact for
//! isotropic covariance and a standard few-percent approximation otherwise,
//! which is appropriate given TLE-grade uncertainty is itself only
//! order-of-magnitude.
//!
//! # `no_std`, no alloc
//!
//! Fixed iteration bound, no heap, no panics. The series is truncated by mass
//! rather than by a term threshold, so the bound is a safety net rather than
//! the thing that ends the loop.

use crate::linalg::{Mat3, Vec3};
use crate::real::{lit, Real};
use crate::uncertainty::{sigma_rsw_km, OrbitFeatures};

/// Hard ceiling on series terms. Reaching it means `u` or `v` was large enough
/// that the caller should have taken the analytic branch, so it is a bug guard,
/// not a tuning knob.
const MAX_TERMS: usize = 20_000;

/// Above this the series is abandoned for the analytic tail, matching
/// `pc.py`'s threshold exactly.
const SERIES_LIMIT: f64 = 1000.0;

/// The pieces of an encounter the ground segment also reports, so an onboard
/// result can be compared field by field rather than only on `pc`.
#[derive(Debug, Clone, Copy)]
pub struct Encounter<T> {
    pub pc: T,
    pub miss_km: T,
    pub miss_plane_km: T,
    pub rel_speed_km_s: T,
    /// 2x2 encounter-plane covariance, km^2, as [[xx, xy], [yx, yy]].
    pub plane_cov_km2: [[T; 2]; 2],
}

/// Why an encounter could not be assessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConjunctionError {
    /// Relative speed too low for the short-encounter model. Docked vehicles
    /// and formation flyers land here; they are not conjunctions, and the
    /// rectilinear assumption does not hold for them.
    QuasiCoOrbital,
    /// A state or covariance was not finite.
    NotFinite,
}

/// RSW (radial / along-track / cross-track) basis as columns, from a state.
///
/// Mirrors `backend/app/astro/frames.py::rsw_matrix`.
pub fn rsw_basis<T: Real>(r: Vec3<T>, v: Vec3<T>) -> Option<Mat3<T>> {
    let r_hat = r.normalized()?;
    let w_hat = r.cross(v).normalized()?;
    let s_hat = w_hat.cross(r_hat);
    // Columns are the basis vectors, so M maps RSW -> inertial.
    Some(Mat3::from_rows([
        [r_hat.x, s_hat.x, w_hat.x],
        [r_hat.y, s_hat.y, w_hat.y],
        [r_hat.z, s_hat.z, w_hat.z],
    ]))
}

/// 3x3 TEME covariance from 1-sigma RSW components (km).
pub fn covariance_teme<T: Real>(sigma_rsw: Vec3<T>, r: Vec3<T>, v: Vec3<T>) -> Option<Mat3<T>> {
    let m = rsw_basis(r, v)?;
    let d = Mat3::diagonal(Vec3::new(
        sigma_rsw.x * sigma_rsw.x,
        sigma_rsw.y * sigma_rsw.y,
        sigma_rsw.z * sigma_rsw.z,
    ));
    Some(m.matmul(d).matmul(m.transpose()))
}

/// Standard normal CDF, via `erf`.
fn norm_cdf<T: Real>(z: T) -> T {
    lit::<T>(0.5) * (T::one() + erf(z / lit::<T>(core::f64::consts::SQRT_2)))
}

/// Abramowitz & Stegun 7.1.26. Accurate to ~1.5e-7 absolute, which is far
/// finer than the `f32` epsilon this runs at and irrelevant against
/// TLE-grade uncertainty.
fn erf<T: Real>(x: T) -> T {
    let sign = if x < T::zero() { -T::one() } else { T::one() };
    let x = x.abs();
    let t = T::one() / (T::one() + lit::<T>(0.3275911) * x);
    let y = T::one()
        - (((((lit::<T>(1.061405429) * t - lit::<T>(1.453152027)) * t) + lit::<T>(1.421413741))
            * t
            - lit::<T>(0.284496736))
            * t
            + lit::<T>(0.254829592))
            * t
            * (-x * x).exp();
    sign * y
}

/// Chan's series. `u` and `v` must both be below [`SERIES_LIMIT`].
///
/// # The cancellation this is written to avoid
///
/// The series needs `P[Poisson(u/2) > m]`, and the obvious way to get it is
/// `1 - cdf`. That is fine in `f64` and **destroys the answer in `f32`** for
/// exactly the regime this system operates in.
///
/// A 10 m hard-body radius against the tens-of-kilometre position uncertainty
/// a TLE actually carries gives `u = R^2/(sx sy)` of order `1e-6`. So
/// `exp(-u/2)` is `0.9999995`, and in single precision — where the spacing of
/// representable numbers just below 1.0 is `6e-8` — it rounds to *exactly* 1.0.
/// The complement becomes exactly zero and Pc comes back as zero, not as an
/// approximation of it. Measured against real screened encounters before this
/// was fixed: 13 of 19 cases returned a hard zero where the ground segment
/// computed `1e-8`.
///
/// The fix is to never form the difference. `exp_m1` computes `exp(x) - 1`
/// accurately for small `x`, which gives the `m = 0` tail — the dominant term
/// when `u` is small — to full precision. Later terms are then produced by
/// subtracting the pmf, which does still cancel, but by then the terms are
/// negligible against the first and the error they carry is bounded by it.
///
/// This is a genuine `f32` hazard rather than a porting slip: the `f64` code it
/// was ported from is correct, and stays correct, written the naive way.
fn chan_pc<T: Real>(u: T, v: T) -> T {
    let half_u = u / lit::<T>(2.0);
    let half_v = v / lit::<T>(2.0);

    let mut weight = (-half_v).exp(); // Poisson(v/2) pmf at m
    let mut pmf = (-half_u).exp(); // exp(-u/2) (u/2)^m / m!, at m = 0

    // P[Poisson(u/2) > 0] = 1 - exp(-u/2), formed without the subtraction.
    let mut tail = -((-half_u).exp_m1());
    let mut pc = T::zero();
    let mut mass = T::zero();
    let tol = lit::<T>(1e-12);

    for m in 0..MAX_TERMS {
        pc = pc + weight * tail;
        mass = mass + weight;
        if mass > T::one() - tol {
            break;
        }
        let k = lit::<T>(m as f64 + 1.0);
        weight = weight * half_v / k;
        pmf = pmf * half_u / k; // now pmf(m+1)

        // P[X > m+1] = P[X > m] - pmf(m+1)
        tail = tail - pmf;
        if tail < T::zero() {
            tail = T::zero();
        }
    }
    clamp01(pc)
}

fn clamp01<T: Real>(v: T) -> T {
    if v < T::zero() {
        T::zero()
    } else if v > T::one() {
        T::one()
    } else {
        v
    }
}

/// Symmetric 2x2 eigendecomposition. Returns (l1, l2, unit eigenvector for l1).
fn eig2<T: Real>(a: T, b: T, d: T) -> (T, T, [T; 2]) {
    let tr = a + d;
    let det = a * d - b * b;
    let disc = (tr * tr / lit::<T>(4.0) - det).max(T::zero()).sqrt();
    let l1 = tr / lit::<T>(2.0) + disc;
    let l2 = tr / lit::<T>(2.0) - disc;
    // Eigenvector for l1: (b, l1 - a), or the x axis when b vanishes.
    let (ex, ey) = if b.abs() > T::eps() {
        (b, l1 - a)
    } else if a >= d {
        (T::one(), T::zero())
    } else {
        (T::zero(), T::one())
    };
    let n = (ex * ex + ey * ey).sqrt();
    let inv = if n > T::eps() { T::one() / n } else { T::one() };
    (l1, l2, [ex * inv, ey * inv])
}

/// Collision probability from two states and two TEME covariances.
///
/// Mirrors `pc.py::pc_2d`, including the near-deterministic fallback and the
/// dead-centre basis choice.
///
/// The argument list is long because it mirrors the ground segment's signature
/// term for term; bundling them into a struct here would make the two harder to
/// read against each other, which is the whole point of the port.
#[allow(clippy::too_many_arguments)]
pub fn pc_2d<T: Real>(
    r1: Vec3<T>,
    v1: Vec3<T>,
    r2: Vec3<T>,
    v2: Vec3<T>,
    c1: Mat3<T>,
    c2: Mat3<T>,
    hbr_km: T,
    min_rel_speed_km_s: T,
) -> Result<Encounter<T>, ConjunctionError> {
    if !r1.is_finite() || !v1.is_finite() || !r2.is_finite() || !v2.is_finite() {
        return Err(ConjunctionError::NotFinite);
    }
    let rel_r = r2 - r1;
    let rel_v = v2 - v1;
    let rel_speed = rel_v.norm();
    // Written NaN-first rather than as `!(rel_speed > min)`: a non-finite
    // relative speed must refuse, not fall through to the integral.
    if rel_speed.is_nan() || rel_speed <= min_rel_speed_km_s {
        return Err(ConjunctionError::QuasiCoOrbital);
    }
    let y_hat = match rel_v.normalized() {
        Some(y) => y,
        None => return Err(ConjunctionError::QuasiCoOrbital),
    };

    // Miss vector in the plane perpendicular to the relative velocity.
    let m_vec = rel_r - y_hat * rel_r.dot(y_hat);
    let d = m_vec.norm();
    let x_hat = match m_vec.normalized() {
        Some(x) => x,
        None => {
            // Dead-centre pass: any in-plane axis works. Pick one not nearly
            // parallel to y_hat, exactly as the ground segment does.
            let tmp = if y_hat.x.abs() > lit::<T>(0.9) {
                Vec3::unit_y()
            } else {
                Vec3::unit_x()
            };
            (tmp - y_hat * tmp.dot(y_hat))
                .normalized()
                .ok_or(ConjunctionError::NotFinite)?
        }
    };
    let z_hat = x_hat.cross(y_hat);

    // Project the combined covariance onto (x_hat, z_hat).
    let c = c1 + c2;
    let cx = c * x_hat;
    let cz = c * z_hat;
    let cxx = x_hat.dot(cx);
    let cxz = x_hat.dot(cz);
    let czz = z_hat.dot(cz);

    let (mut l1, mut l2, q1) = eig2(cxx, cxz, czz);
    let floor = lit::<T>(1e-10);
    if l1 < floor {
        l1 = floor;
    }
    if l2 < floor {
        l2 = floor;
    }
    let sx = l1.sqrt();
    let sy = l2.sqrt();

    // Miss vector rotated into the principal frame: mu = [d, 0].
    let mu_x = q1[0] * d;
    let mu_y = -q1[1] * d; // second eigenvector is (-q1[1], q1[0])

    let u = hbr_km * hbr_km / (sx * sy);
    let v_stat = (mu_x / sx) * (mu_x / sx) + (mu_y / sy) * (mu_y / sy);

    let limit = lit::<T>(SERIES_LIMIT);
    let pc = if u > limit || v_stat > limit {
        // Near-deterministic: uncertainty tiny against the disk, or the miss
        // many sigma out. Collapse to a 1D normal along the miss axis.
        let sigma_r = if d > T::eps() {
            let mu_hat = m_vec * (T::one() / d);
            let cm = c * mu_hat;
            let proj = mu_hat.dot(cm);
            proj.max(floor).sqrt()
        } else if sx > sy {
            sx
        } else {
            sy
        };
        norm_cdf((hbr_km - d) / sigma_r)
    } else {
        chan_pc(u, v_stat)
    };

    Ok(Encounter {
        pc: clamp01(pc),
        miss_km: rel_r.norm(),
        miss_plane_km: d,
        rel_speed_km_s: rel_speed,
        plane_cov_km2: [[cxx, cxz], [cxz, czz]],
    })
}

/// Assess an encounter end to end from orbit features, building each object's
/// covariance from the frozen uncertainty model.
///
/// This is the call phase 4's autonomy actually makes: it is handed two states
/// and two TLE ages and returns the probability, with no ground contact.
#[allow(clippy::too_many_arguments)]
pub fn assess<T: Real>(
    r1: Vec3<T>,
    v1: Vec3<T>,
    f1: OrbitFeatures<T>,
    r2: Vec3<T>,
    v2: Vec3<T>,
    f2: OrbitFeatures<T>,
    hbr_km: T,
    min_rel_speed_km_s: T,
) -> Result<Encounter<T>, ConjunctionError> {
    let c1 = covariance_teme(sigma_rsw_km(f1), r1, v1).ok_or(ConjunctionError::NotFinite)?;
    let c2 = covariance_teme(sigma_rsw_km(f2), r2, v2).ok_or(ConjunctionError::NotFinite)?;
    pc_2d(r1, v1, r2, v2, c1, c2, hbr_km, min_rel_speed_km_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn head_on<T: Real>(miss_km: T) -> (Vec3<T>, Vec3<T>, Vec3<T>, Vec3<T>) {
        let r1 = Vec3::new(lit::<T>(7000.0), T::zero(), T::zero());
        let v1 = Vec3::new(T::zero(), lit::<T>(7.5), T::zero());
        let r2 = r1 + Vec3::new(T::zero(), T::zero(), miss_km);
        let v2 = Vec3::new(lit::<T>(7.5), T::zero(), T::zero());
        (r1, v1, r2, v2)
    }

    #[test]
    fn isotropic_dead_centre_matches_closed_form() {
        // For isotropic in-plane covariance and a dead-centre pass,
        // Pc = 1 - exp(-R^2 / (2 sigma^2)) exactly.
        let (r1, v1, r2, v2) = head_on(0.0_f64);
        let sigma = 0.5_f64;
        let c = Mat3::diagonal(Vec3::splat(sigma * sigma / 2.0));
        let hbr = 0.2_f64;
        let got = pc_2d(r1, v1, r2, v2, c, c, hbr, 0.05).unwrap();
        let want = 1.0 - (-(hbr * hbr) / (2.0 * sigma * sigma)).exp();
        assert!(
            (got.pc - want).abs() / want < 1e-6,
            "got {} want {want}",
            got.pc
        );
    }

    #[test]
    fn pc_falls_as_the_miss_grows() {
        let sigma = 1.0_f64;
        let c = Mat3::diagonal(Vec3::splat(sigma * sigma / 2.0));
        let mut prev = 1.0_f64;
        for miss in [0.0, 0.5, 1.0, 2.0, 4.0] {
            let (r1, v1, r2, v2) = head_on(miss);
            let got = pc_2d(r1, v1, r2, v2, c, c, 0.05, 0.05).unwrap();
            assert!(got.pc <= prev, "Pc rose from {prev} at miss {miss}");
            prev = got.pc;
        }
    }

    #[test]
    fn quasi_co_orbital_is_refused_not_scored() {
        let r1 = Vec3::new(7000.0_f64, 0.0, 0.0);
        let v1 = Vec3::new(0.0, 7.5, 0.0);
        let r2 = r1 + Vec3::new(0.0, 0.0, 0.05);
        let c = Mat3::diagonal(Vec3::splat(0.01));
        assert_eq!(
            pc_2d(r1, v1, r2, v1, c, c, 0.01, 0.05).unwrap_err(),
            ConjunctionError::QuasiCoOrbital
        );
    }

    #[test]
    fn far_miss_takes_the_analytic_branch_and_stays_finite() {
        // 50 km miss with a 10 m covariance: v is enormous, so the series
        // would never converge and the fallback must handle it.
        let (r1, v1, r2, v2) = head_on(50.0_f64);
        let c = Mat3::diagonal(Vec3::splat(1e-4));
        let got = pc_2d(r1, v1, r2, v2, c, c, 0.01, 0.05).unwrap();
        assert!(got.pc.is_finite() && got.pc >= 0.0 && got.pc < 1e-12);
    }

    #[test]
    fn erf_matches_known_values() {
        let cases: [(f64, f64); 4] = [
            (0.0, 0.0),
            (0.5, 0.5204998778),
            (1.0, 0.8427007929),
            (2.0, 0.9953222650),
        ];
        for (x, want) in cases {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x})");
        }
        assert!((erf(-1.0_f64) + 0.8427007929).abs() < 2e-7);
    }

    #[test]
    fn f32_and_f64_do_not_diverge_structurally() {
        // A smoke test, not the characterisation. It guards against the two
        // precisions taking different branches or losing the series entirely;
        // the actual f32-vs-ground measurement is the comparison harness in
        // fsw-sim, run against real screened encounters.
        //
        // The 1e-3 bound is set from measurement, not from f32 epsilon: Pc is
        // an exponential of a sum, evaluated through a series with
        // cancellation, so single precision buys a few parts in 10^4 here
        // rather than the 10^-7 a bare arithmetic bound would suggest.
        let (r1, v1, r2, v2) = head_on(1.0_f64);
        let c = Mat3::diagonal(Vec3::splat(0.25));
        let a = pc_2d(r1, v1, r2, v2, c, c, 0.05, 0.05).unwrap();

        let (r1, v1, r2, v2) = head_on(1.0_f32);
        let c = Mat3::diagonal(Vec3::splat(0.25_f32));
        let b = pc_2d(r1, v1, r2, v2, c, c, 0.05, 0.05).unwrap();

        let rel = ((a.pc - b.pc as f64) / a.pc).abs();
        assert!(rel < 1e-3, "f32 {} vs f64 {} ({rel:e})", b.pc, a.pc);
    }
}
