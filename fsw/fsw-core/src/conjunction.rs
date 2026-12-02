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
//! Chan's series in the normal regime, and a direct adaptive quadrature of the
//! disk integral when the series would need too many terms.
//!
//! That second branch used to be a straight-boundary shortcut,
//! `Phi((R - d)/sigma_r)`: the mass of the whole half-plane beyond the disk's
//! nearest edge. It is close to the disk's mass only when the disk is large
//! against the covariance. For a thin, tilted encounter ellipse with the miss
//! far out it returned Pc ~ 0.15 at a 20 km miss, where the integral is
//! ~1e-220, so it produced false alerts on the ground and would have onboard.
//! See [`disk_pc_quadrature`].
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

/// Complementary error function with *fractional* error below 1.2e-7 for
/// every `x` (the Chebyshev fit known as `erfcc`, Numerical Recipes 6.2).
///
/// Relative, not absolute, accuracy is the point: the disk quadrature takes
/// differences of far-tail probabilities, and `1 - erf(x)` has no
/// significant digits left there. The A&S 7.1.26 `erf` this replaces was
/// accurate in absolute terms only.
fn erfc<T: Real>(x: T) -> T {
    let z = x.abs();
    let t = T::one() / (T::one() + lit::<T>(0.5) * z);
    let c = |v: f64| lit::<T>(v);
    let poly = c(-1.265_512_23)
        + t * (c(1.000_023_68)
            + t * (c(0.374_091_96)
                + t * (c(0.096_784_18)
                    + t * (c(-0.186_288_06)
                        + t * (c(0.278_868_07)
                            + t * (c(-1.135_203_98)
                                + t * (c(1.488_515_87)
                                    + t * (c(-0.822_152_23) + t * c(0.170_872_77)))))))));
    let r = t * (-z * z + poly).exp();
    if x >= T::zero() {
        r
    } else {
        lit::<T>(2.0) - r
    }
}

/// `erf(x)` with relative accuracy near zero: the Maclaurin series below 0.5
/// (where `1 - erfc` would cancel), `1 - erfc` above it (where it does not).
fn erf<T: Real>(x: T) -> T {
    let z = x.abs();
    let y = if z < lit::<T>(0.5) {
        // 2/sqrt(pi) * sum (-1)^n z^(2n+1) / (n! (2n+1)); 12 terms reach 1e-20 at 0.5
        let z2 = z * z;
        let mut term = z; // (-1)^n z^(2n+1) / n!
        let mut s = z;
        for n in 1..12 {
            term = -term * z2 / lit::<T>(n as f64);
            s = s + term / lit::<T>(2.0 * n as f64 + 1.0);
        }
        s * lit::<T>(core::f64::consts::FRAC_2_SQRT_PI)
    } else {
        T::one() - erfc(z)
    };
    if x < T::zero() {
        -y
    } else {
        y
    }
}

/// `Phi(hi) - Phi(lo)` for `lo <= hi`, with no cancellation anywhere: a
/// difference of upper tails when both are above zero, of lower tails when
/// both are below, and a *sum* of two `erf`s when the interval straddles zero
/// (a short chord across the axis is ~2h phi(0); writing it as
/// `1 - erfc - erfc` lost `1.2e-7 / G` relative). Mirrors
/// `pc.py::_gauss_interval_mass`.
fn gauss_interval_mass<T: Real>(lo: T, hi: T) -> T {
    let r2 = lit::<T>(core::f64::consts::SQRT_2);
    let half = lit::<T>(0.5);
    if lo >= T::zero() {
        half * (erfc(lo / r2) - erfc(hi / r2))
    } else if hi <= T::zero() {
        half * (erfc(-hi / r2) - erfc(-lo / r2))
    } else {
        half * (erf(hi / r2) + erf(-lo / r2))
    }
}

/// Panels the adaptive quadrature may use. A fixed array: no heap.
const QUAD_MAX_PANELS: usize = 64;
/// Integrand factors below `exp(-K^2/2)` are cut from the domain.
const QUAD_K: f64 = 38.0;

/// Gauss-Kronrod 7/15 (QUADPACK qk15): Kronrod abscissae on [0, 1] (the last
/// is the centre), Kronrod weights, and the 7-point Gauss weights at the odd
/// abscissae. The same constants as `pc.py`'s `_GK_*`.
const GK_X: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];
const GK_WK: [f64; 8] = [
    0.022_935_322_010_529_225,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_83,
];
const GK_WG: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

/// Mass of `N(0, diag(s1^2, s2^2))` over the disk of radius `r` centred at
/// `(m1, m2)`: exact up to quadrature error, for any aspect ratio and miss.
///
/// Mirrors `pc.py::_disk_pc_quadrature` step for step (its docstring has the
/// derivation): the major axis outside, the minor-axis chord integral in
/// closed form inside, `a = ma + R sin t` to remove the chord-end square
/// root, the domain cut to where a factor can exceed `exp(-K^2/2)`, initial
/// panels split at the peak and switch-on angles, then globally adaptive
/// Gauss-Kronrod 7/15 bisecting the worst panel until the summed error
/// estimate is below `tol * |sum|` or [`QUAD_MAX_PANELS`] are in use. Every
/// bound is fixed, so the cost is bounded: at most `15 * 2 * QUAD_MAX_PANELS`
/// integrand evaluations, and only on this branch.
fn disk_pc_quadrature<T: Real>(s1: T, s2: T, m1: T, m2: T, r: T) -> T {
    if r <= T::zero() {
        return T::zero();
    }
    let (big_s, ma, small_s, mb) = if s1 >= s2 {
        (s1, m1, s2, m2.abs())
    } else {
        (s2, m2, s1, m1.abs())
    };
    let k = lit::<T>(QUAD_K);
    let one = T::one();

    let lo_sin = ((-k * big_s - ma) / r).max(-one);
    let hi_sin = ((k * big_s - ma) / r).min(one);
    if lo_sin > hi_sin {
        return T::zero();
    }
    let mut t_lo = lo_sin.asin();
    let mut t_hi = hi_sin.asin();
    let reach = mb - k * small_s;
    if reach > r {
        return T::zero();
    }
    if reach > T::zero() {
        let t_max = (reach / r).acos();
        t_lo = t_lo.max(-t_max);
        t_hi = t_hi.min(t_max);
        if t_lo >= t_hi {
            return T::zero();
        }
    }

    // sqrt(2 pi) as a literal: f64::sqrt is not inherent under no_std.
    let inv = one / (big_s * lit::<T>(2.506_628_274_631_000_2));
    let f = |t: T| -> T {
        let a = (ma + r * t.sin()) / big_s;
        let h = r * t.cos();
        h * inv
            * (lit::<T>(-0.5) * a * a).exp()
            * gauss_interval_mass((mb - h) / small_s, (mb + h) / small_s)
    };
    let gk = |a: T, b: T| -> (T, T) {
        let half = lit::<T>(0.5);
        let c = half * (a + b);
        let hw = half * (b - a);
        let fc = f(c);
        let mut kr = lit::<T>(GK_WK[7]) * fc;
        let mut g = lit::<T>(GK_WG[3]) * fc;
        for j in 0..7 {
            let dx = hw * lit::<T>(GK_X[j]);
            let pair = f(c - dx) + f(c + dx);
            kr = kr + lit::<T>(GK_WK[j]) * pair;
            if j % 2 == 1 {
                g = g + lit::<T>(GK_WG[j / 2]) * pair;
            }
        }
        (kr * hw, (kr - g).abs() * hw)
    };

    // Initial cuts, as pc.py: domain ends, the major-axis peak, t = 0, and
    // the chord reaching the major axis. Sorted; duplicates give empty
    // panels, which are skipped.
    let mut cuts = [T::zero(); 6];
    let mut n_cuts = 0;
    let mut candidates = [T::zero(); 6];
    candidates[0] = t_lo;
    candidates[1] = t_hi;
    candidates[2] = (-ma / r).max(-one).min(one).asin();
    candidates[3] = T::zero();
    let mut n_cand = 4;
    if mb < r {
        let c = (mb / r).acos();
        candidates[4] = -c;
        candidates[5] = c;
        n_cand = 6;
    }
    for &t in &candidates[..n_cand] {
        if t >= t_lo && t <= t_hi {
            cuts[n_cuts] = t;
            n_cuts += 1;
        }
    }
    let cuts = &mut cuts[..n_cuts];
    for i in 1..cuts.len() {
        let mut j = i;
        while j > 0 && cuts[j - 1] > cuts[j] {
            cuts.swap(j - 1, j);
            j -= 1;
        }
    }

    // Panels as (a, b, estimate, error). Removal shifts left and the two
    // halves are appended: the order pc.py's list.pop / append produces.
    let mut panels = [(T::zero(), T::zero(), T::zero(), T::zero()); QUAD_MAX_PANELS];
    let mut n = 0;
    for w in cuts.windows(2) {
        if w[1] > w[0] {
            let (e, er) = gk(w[0], w[1]);
            panels[n] = (w[0], w[1], e, er);
            n += 1;
        }
    }
    let tol = lit::<T>(1e-10).max(lit::<T>(64.0) * T::eps());
    while n > 0 {
        let mut total = T::zero();
        let mut err = T::zero();
        let mut worst = 0;
        for (i, p) in panels[..n].iter().enumerate() {
            total = total + p.2;
            err = err + p.3;
            if p.3 > panels[worst].3 {
                worst = i;
            }
        }
        if err <= tol * total.abs() || n >= QUAD_MAX_PANELS {
            break;
        }
        let (a, b, _, _) = panels[worst];
        for i in worst..n - 1 {
            panels[i] = panels[i + 1];
        }
        let m = lit::<T>(0.5) * (a + b);
        let (e1, r1) = gk(a, m);
        let (e2, r2) = gk(m, b);
        panels[n - 1] = (a, m, e1, r1);
        panels[n] = (m, b, e2, r2);
        n += 1;
    }
    let mut total = T::zero();
    for p in &panels[..n] {
        total = total + p.2;
    }
    clamp01(total)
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
///
/// # Later tails are not subtracted either
///
/// The recurrence `P[X > k] = P[X > k-1] - pmf(k)` above cancels as soon as
/// the tail is small against the pmf, which for small `u` is from `k = 1` on:
/// it leaves rounding residue of order `eps * tail` where the true tail is a
/// factor `u/(2k)` smaller still. With `v` large, the Poisson(`v/2`) weights
/// near `m ~ v/2` are O(0.02), and they amplified that residue into a fake
/// Pc (on the ground, 5e-20 where the truth was below 1e-60). The tail is
/// now summed directly while it is small; see [`poisson_tail_next`].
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
        pmf = pmf * half_u / k; // now pmf(k), k = m + 1

        tail = poisson_tail_next(tail, pmf, half_u, m + 1);
    }
    clamp01(pc)
}

/// `P[Poisson(x) > k]` from `P[X > k-1]` and `pmf(k)`, without cancellation.
/// Mirrors `pc.py::_poisson_tail_next`.
///
/// While `x < (k+2)/2` the tail is small against the pmf, so it is summed
/// directly: `pmf(k+1) * (1 + x/(k+2) + x^2/((k+2)(k+3)) + ...)`, all terms
/// positive and each at most half the last, stopped at 1e-17 relative (at
/// most 64 terms, usually 2 or 3). Above that the subtraction is well
/// conditioned and is kept.
fn poisson_tail_next<T: Real>(prev_tail: T, pmf_k: T, x: T, k: usize) -> T {
    let kf = lit::<T>(k as f64);
    if x < lit::<T>(0.5) * (kf + lit::<T>(2.0)) {
        let mut s = T::one();
        let mut term = T::one();
        let stop = lit::<T>(1e-17);
        for i in 1..64 {
            term = term * x / (kf + lit::<T>(1.0 + i as f64));
            s = s + term;
            if term < stop * s {
                break;
            }
        }
        pmf_k * x / (kf + T::one()) * s
    } else {
        let t = prev_tail - pmf_k;
        if t < T::zero() {
            T::zero()
        } else {
            t
        }
    }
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
/// Mirrors `pc.py::pc_2d`, including the out-of-series quadrature branch and
/// the dead-centre basis choice.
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
        // Outside the series' range (uncertainty tiny against the disk, or
        // the miss many sigma out): integrate the disk directly.
        disk_pc_quadrature(sx, sy, mu_x, mu_y, hbr_km)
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
    fn erf_is_relatively_accurate_near_zero() {
        let cases: [(f64, f64); 5] = [
            (1e-6, 1.128_379_167_095_512_6e-6),
            (0.01, 0.011_283_415_555_849_618),
            (0.49, 0.511_668_261_967_029_1),
            (0.5, 0.520_499_877_813_046_5),
            (2.0, 0.995_322_265_018_952_7),
        ];
        for (x, want) in cases {
            let rel = ((erf(x) - want) / want).abs();
            assert!(rel < 3e-7, "erf({x}) = {} want {want} ({rel:e})", erf(x));
            assert!((erf(-x) + erf(x)).abs() == 0.0);
        }
    }

    #[test]
    fn erfc_is_relatively_accurate_into_the_tail() {
        let cases: [(f64, f64); 6] = [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (3.0, 2.209_049_699_858_544e-5),
            (8.0, 1.122_429_717_298_292_8e-29),
            (-1.0, 1.842_700_792_949_714_8),
        ];
        for (x, want) in cases {
            let rel = ((erfc(x) - want) / want).abs();
            assert!(rel < 2e-7, "erfc({x}) = {} want {want} ({rel:e})", erfc(x));
        }
    }

    #[test]
    fn thin_tilted_far_miss_is_not_a_false_alert() {
        // The bug, end to end through pc_2d. head_on's encounter plane is
        // spanned by z (the miss) and w = (1, 1, 0)/sqrt2. Build a 30 km x
        // 50 m plane ellipse tilted 1.2 rad from the miss axis, split between
        // the two objects; 20 km miss, 20 m disk. The old half-plane shortcut
        // returned ~0.15; the integral is ~exp(-69000).
        let (r1, v1, r2, v2) = head_on(20.0_f64);
        let (ct, st) = (1.2_f64.cos(), 1.2_f64.sin());
        let (a, b) = (30.0_f64 * 30.0, 0.05_f64 * 0.05);
        let czz = a * ct * ct + b * st * st;
        let cww = a * st * st + b * ct * ct;
        let czw = (a - b) * ct * st;
        let h = 0.5; // each object carries half
        let ww = 0.5 * cww * h; // w = (1,1,0)/sqrt2 -> components w_i w_j = 1/2
        let zw = core::f64::consts::FRAC_1_SQRT_2 * czw * h;
        let c = Mat3::from_rows([[ww, ww, zw], [ww, ww, zw], [zw, zw, czz * h]]);
        let got = pc_2d(r1, v1, r2, v2, c, c, 0.02, 0.05).unwrap();
        assert!(got.pc < 1e-300, "pc {}", got.pc);
        // and the projected plane covariance is the one constructed
        let det = got.plane_cov_km2[0][0] * got.plane_cov_km2[1][1]
            - got.plane_cov_km2[0][1] * got.plane_cov_km2[1][0];
        assert!(
            (det.sqrt() - 30.0 * 0.05).abs() < 1e-6,
            "sqrt det {}",
            det.sqrt()
        );
    }

    #[test]
    fn chan_tail_has_no_cancellation_floor() {
        // Isotropic, so Chan is exact: u = 1.8e-5, v = 934 gives ~1e-208,
        // where the subtraction recurrence returned eps-sized noise ~1e-20.
        let got = chan_pc(1.8e-5_f64, 934.0);
        assert!(got > 0.0 && got < 1e-200, "pc {got}");
        let want = disk_pc_quadrature(1.0_f64, 1.0, 934.0_f64.sqrt(), 0.0, 1.8e-5_f64.sqrt());
        assert!(((got - want) / want).abs() < 1e-6, "chan {got} quad {want}");
    }

    #[test]
    fn quadrature_matches_the_ground_segment_values() {
        // Reference values from pc.py::_disk_pc_quadrature, which was
        // validated against an independent brute-force integral (the edge
        // case against a refined strip integral, to 13 digits).
        let cases: [(f64, f64, f64, f64, f64, f64); 3] = [
            // (s1, s2, m1, m2, R, want)
            (100.0, 1e-4, 5.0, 0.0035, 0.01, 7.464_360e-5), // needle across the axis
            (1e-3, 5e-4, 0.05, 0.0, 0.05, 0.499_002_6),     // tiny sigma, on the edge
            (0.2, 1e-4, 0.0, 0.0505, 0.05, 1.389_352_8e-9), // thin, just outside
        ];
        for (s1, s2, m1, m2, r, want) in cases {
            let got = disk_pc_quadrature(s1, s2, m1, m2, r);
            let rel = ((got - want) / want).abs();
            assert!(rel < 1e-5, "f64 got {got} want {want} ({rel:e})");
            let g32 = disk_pc_quadrature(s1 as f32, s2 as f32, m1 as f32, m2 as f32, r as f32);
            let rel32 = ((g32 as f64 - want) / want).abs();
            assert!(rel32 < 2e-3, "f32 got {g32} want {want} ({rel32:e})");
        }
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
