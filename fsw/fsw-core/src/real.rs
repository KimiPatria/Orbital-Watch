//! The scalar type the flight algorithms are generic over.
//!
//! # Why this exists
//!
//! The target's FPU is single-precision only. `f64` is software-emulated at
//! roughly 50-100x the cost, so everything on the control path runs in `f32`.
//! Whether the resulting numerical error sits above or below the TLE
//! uncertainty floor the ground segment documents is an open question and one
//! of this project's deliverables (Gate B).
//!
//! Answering that honestly requires running *the same source* in both
//! precisions. Not a reimplementation, not a port -- the same lines of code,
//! monomorphised twice. Anything else measures the difference between two
//! programs rather than the difference between two precisions.
//!
//! # Why not `num_traits::Float` directly
//!
//! It is the bound underneath, but constructing constants through it means
//! `T::from(0.5).unwrap()` at every site. `unwrap` in flight code is a panic
//! the panic handler has to catch, and the control path is exactly where the
//! project constitution says panics are bugs. [`Real::lit`] is total for both
//! implementors, so the panic never exists in the first place.

/// A floating-point type the flight algorithms can run in.
///
/// Implemented for `f32` (flight) and `f64` (host reference). Nothing else
/// should implement it -- the Gate B comparison is only meaningful between
/// these two.
///
/// The bound is `num_traits::Float` alone, deliberately. Adding `FloatCore`
/// alongside it makes every call to `abs`, `is_finite`, `min` and friends
/// ambiguous at the call site, since both traits supply them. `Float` with the
/// `libm` feature already covers the transcendentals this crate needs without
/// `std`.
pub trait Real: num_traits::Float + Copy + Default + core::fmt::Debug + 'static {
    /// A compile-time literal, converted without a fallible path.
    ///
    /// `f64 -> f32` narrowing is lossy but never fails, so unlike
    /// `T::from(x).unwrap()` this introduces no panic site. Use it for
    /// constants only; it is not a general numeric conversion.
    fn lit(v: f64) -> Self;

    /// Machine epsilon, named to avoid colliding with `FloatCore::epsilon`
    /// at call sites that also have `Float` in scope.
    fn eps() -> Self;

    /// Name of the precision, for telemetry and Gate B report tables.
    fn precision_name() -> &'static str;
}

impl Real for f32 {
    #[inline(always)]
    fn lit(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn eps() -> Self {
        f32::EPSILON
    }
    #[inline(always)]
    fn precision_name() -> &'static str {
        "f32"
    }
}

impl Real for f64 {
    #[inline(always)]
    fn lit(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn eps() -> Self {
        f64::EPSILON
    }
    #[inline(always)]
    fn precision_name() -> &'static str {
        "f64"
    }
}

/// Shorthand for a literal in the ambient scalar type.
///
/// `lit::<T>(0.5)` reads better than `T::lit(0.5)` inside long expressions.
#[inline(always)]
pub fn lit<T: Real>(v: f64) -> T {
    T::lit(v)
}
