//! Attitude representation and kinematics.
//!
//! # THE CONVENTIONS
//!
//! Sign and ordering mistakes are the single most common source of silent
//! errors in ADCS work. They do not crash, they do not fail a unit test that
//! only checks magnitudes, and they surface days later as a controller that
//! drives smoothly to exactly the wrong attitude. So the conventions are
//! stated once, here, and every other module in the workspace refers to this
//! doc comment rather than restating them.
//!
//! ### Quaternion storage and algebra
//!
//! * **Scalar first**: `[w, x, y, z]`. When a quaternion is serialised to
//!   telemetry or a golden vector it goes out in that order.
//! * **Hamilton product**, not JPL. `i*j = k`.
//! * **Unit norm** is an invariant, not an aspiration. Anything that can
//!   drift renormalises; see [`Quat::normalized`].
//!
//! ### What the rotation means
//!
//! `q` rotates **body -> TEME**:
//!
//! ```text
//!     v_teme = q (x) v_body (x) q*
//! ```
//!
//! [`Quat::rotate`] applies that direction. [`Quat::rotate_inv`] applies
//! TEME -> body. If you find yourself unsure which way round a call goes, the
//! rule is: `rotate` takes a body vector and gives you an inertial one.
//!
//! [`Quat::to_dcm`] returns the matrix `R` with `v_teme = R * v_body`, i.e.
//! its **columns** are the body axes expressed in TEME.
//!
//! ### Frames
//!
//! * **TEME** -- True Equator, Mean Equinox. The inertial frame. Chosen
//!   because it is what SGP4 outputs and therefore what the Orbital Watch
//!   ground segment already works in (`backend/app/astro/frames.py`). Using
//!   anything else here would put a frame conversion on the seam between the
//!   two repositories, which is precisely where a silent error would be
//!   hardest to find.
//! * **Body** -- fixed to the spacecraft. `+Z` is the 3U long axis, `+Y` is
//!   the solar wing normal. See [`crate::geometry`], because that assignment
//!   is what makes the projected-area model and the power model share an axis.
//! * **RSW / LVLH** -- orbital frame: `R` radial out, `S` along-track, `W`
//!   orbit normal. The ground segment reports uncertainty in RSW, so this is
//!   the frame Gate B's comparison has to land in.
//!
//! ### Rates
//!
//! Body angular rate `omega` is expressed **in the body frame**, rad/s, and
//! is the rotation of body relative to TEME. The kinematics are then
//!
//! ```text
//!     q_dot = 1/2 * q (x) [0, omega_body]
//! ```
//!
//! with `omega` on the **right** of the product. That right-multiplication is
//! the direct consequence of `q` being body -> TEME with `omega` in body
//! coordinates; if either of those flips, so does this.

use crate::linalg::{Mat3, Vec3};
use crate::real::Real;
use core::ops::Mul;

/// Unit quaternion representing a body -> TEME rotation. Scalar first.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat<T> {
    pub w: T,
    pub x: T,
    pub y: T,
    pub z: T,
}

impl<T: Real> Default for Quat<T> {
    fn default() -> Self {
        Self::identity()
    }
}

impl<T: Real> Quat<T> {
    #[inline]
    pub fn new(w: T, x: T, y: T, z: T) -> Self {
        Self { w, x, y, z }
    }

    #[inline]
    pub fn identity() -> Self {
        Self::new(T::one(), T::zero(), T::zero(), T::zero())
    }

    /// From `[w, x, y, z]` -- the wire and telemetry order.
    #[inline]
    pub fn from_array(a: [T; 4]) -> Self {
        Self::new(a[0], a[1], a[2], a[3])
    }

    /// To `[w, x, y, z]` -- the wire and telemetry order.
    #[inline]
    pub fn to_array(self) -> [T; 4] {
        [self.w, self.x, self.y, self.z]
    }

    /// Vector (imaginary) part.
    #[inline]
    pub fn vec(self) -> Vec3<T> {
        Vec3::new(self.x, self.y, self.z)
    }

    #[inline]
    pub fn from_parts(w: T, v: Vec3<T>) -> Self {
        Self::new(w, v.x, v.y, v.z)
    }

    /// Rotation of `angle` radians about `axis` (need not be normalised).
    pub fn from_axis_angle(axis: Vec3<T>, angle: T) -> Self {
        let half = angle * T::lit(0.5);
        match axis.normalized() {
            Some(u) => Self::from_parts(half.cos(), u * half.sin()),
            None => Self::identity(),
        }
    }

    /// Exponential map from a rotation vector (axis * angle, radians).
    ///
    /// This is the map the MEKF uses to fold its 3-element attitude error
    /// back into the reference quaternion, so it is on the hot path and has
    /// to be well-behaved at zero. The small-angle branch is a Taylor series
    /// rather than a guard: near zero, `sin(t/2)/t` evaluated directly loses
    /// most of its significant bits in `f32`, which would inject noise into
    /// every filter update rather than only the tiny ones.
    pub fn from_rotation_vector(r: Vec3<T>) -> Self {
        let theta_sq = r.norm_squared();
        // Threshold chosen so both branches agree to well under 1 ulp in f32.
        if theta_sq < T::lit(1e-12) {
            // sin(t/2)/t -> 1/2 - t^2/48 ;  cos(t/2) -> 1 - t^2/8
            let k = T::lit(0.5) - theta_sq * T::lit(1.0 / 48.0);
            let w = T::one() - theta_sq * T::lit(0.125);
            Self::from_parts(w, r * k).normalized()
        } else {
            let theta = theta_sq.sqrt();
            let half = theta * T::lit(0.5);
            Self::from_parts(half.cos(), r * (half.sin() / theta))
        }
    }

    /// Logarithmic map to a rotation vector (axis * angle, radians).
    ///
    /// The returned angle is in `[0, pi]`: the sign ambiguity between `q` and
    /// `-q` is resolved toward the short way round, which is what every
    /// consumer here wants (control error, filter residual, angular distance).
    pub fn to_rotation_vector(self) -> Vec3<T> {
        let q = self.canonical();
        let v = q.vec();
        let sin_half = v.norm();
        if sin_half < T::lit(1e-8) {
            // Near identity: theta ~ 2*sin(theta/2), with the cubic term.
            v * (T::lit(2.0) + sin_half * sin_half * T::lit(4.0 / 3.0))
        } else {
            // atan2 rather than asin/acos: stays accurate across the whole
            // range instead of losing conditioning near +/-1.
            let theta = T::lit(2.0) * sin_half.atan2(q.w);
            v * (theta / sin_half)
        }
    }

    #[inline]
    pub fn norm_squared(self) -> T {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    #[inline]
    pub fn norm(self) -> T {
        self.norm_squared().sqrt()
    }

    /// Renormalise to unit length.
    ///
    /// Falls back to identity for a degenerate input rather than emitting
    /// `NaN`. A quaternion that has collapsed to zero means something upstream
    /// is already broken; propagating `NaN` through the controller turns that
    /// into an unrecoverable state, whereas identity is merely wrong and is
    /// caught by the norm check in [`Quat::is_valid`].
    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n <= T::lit(1e-30) || !n.is_finite() {
            Self::identity()
        } else {
            let inv = T::one() / n;
            Self::new(self.w * inv, self.x * inv, self.y * inv, self.z * inv)
        }
    }

    /// Conjugate. For a unit quaternion this is the inverse rotation.
    #[inline]
    pub fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// The representative with `w >= 0`.
    ///
    /// `q` and `-q` are the same rotation. Picking one is not cosmetic: a
    /// controller that drives on the raw vector part will slew the long way
    /// round -- up to 360 degrees of unnecessary rotation -- whenever the sign
    /// happens to flip. Every error quaternion in this workspace is
    /// canonicalised before its vector part is used.
    #[inline]
    pub fn canonical(self) -> Self {
        if self.w < T::zero() {
            Self::new(-self.w, -self.x, -self.y, -self.z)
        } else {
            self
        }
    }

    /// Hamilton product `self (x) rhs`.
    #[inline]
    pub fn mul_quat(self, r: Self) -> Self {
        Self::new(
            self.w * r.w - self.x * r.x - self.y * r.y - self.z * r.z,
            self.w * r.x + self.x * r.w + self.y * r.z - self.z * r.y,
            self.w * r.y - self.x * r.z + self.y * r.w + self.z * r.x,
            self.w * r.z + self.x * r.y - self.y * r.x + self.z * r.w,
        )
    }

    /// Rotate a **body** vector into **TEME**: `v_teme = q (x) v_body (x) q*`.
    ///
    /// Uses the expanded form `v + 2w(u x v) + 2u x (u x v)` rather than two
    /// quaternion products: same result, fewer operations, and no temporary
    /// quaternion.
    #[inline]
    pub fn rotate(self, v: Vec3<T>) -> Vec3<T> {
        let u = self.vec();
        let t = u.cross(v) * T::lit(2.0);
        v + t * self.w + u.cross(t)
    }

    /// Rotate a **TEME** vector into **body**.
    #[inline]
    pub fn rotate_inv(self, v: Vec3<T>) -> Vec3<T> {
        self.conjugate().rotate(v)
    }

    /// Direction cosine matrix `R` with `v_teme = R * v_body`.
    ///
    /// The columns of `R` are the body axes expressed in TEME.
    pub fn to_dcm(self) -> Mat3<T> {
        let (w, x, y, z) = (self.w, self.x, self.y, self.z);
        let two = T::lit(2.0);
        let one = T::one();
        Mat3::from_rows([
            [
                one - two * (y * y + z * z),
                two * (x * y - w * z),
                two * (x * z + w * y),
            ],
            [
                two * (x * y + w * z),
                one - two * (x * x + z * z),
                two * (y * z - w * x),
            ],
            [
                two * (x * z - w * y),
                two * (y * z + w * x),
                one - two * (x * x + y * y),
            ],
        ])
    }

    /// Recover a quaternion from a DCM using Shepperd's method.
    ///
    /// Branching on the largest diagonal combination avoids the catastrophic
    /// cancellation the naive `w = sqrt(1 + trace)/2` formula suffers when the
    /// rotation approaches 180 degrees -- where `1 + trace` is the difference
    /// of two nearly equal numbers and, in `f32`, has almost no bits left.
    pub fn from_dcm(r: Mat3<T>) -> Self {
        let m = r.m;
        let (t00, t11, t22) = (m[0][0], m[1][1], m[2][2]);
        let trace = t00 + t11 + t22;
        let quarter = T::lit(0.25);
        let one = T::one();

        let q = if trace > T::zero() {
            let s = (trace + one).sqrt() * T::lit(2.0);
            Self::new(
                quarter * s,
                (m[2][1] - m[1][2]) / s,
                (m[0][2] - m[2][0]) / s,
                (m[1][0] - m[0][1]) / s,
            )
        } else if t00 > t11 && t00 > t22 {
            let s = (one + t00 - t11 - t22).sqrt() * T::lit(2.0);
            Self::new(
                (m[2][1] - m[1][2]) / s,
                quarter * s,
                (m[0][1] + m[1][0]) / s,
                (m[0][2] + m[2][0]) / s,
            )
        } else if t11 > t22 {
            let s = (one + t11 - t00 - t22).sqrt() * T::lit(2.0);
            Self::new(
                (m[0][2] - m[2][0]) / s,
                (m[0][1] + m[1][0]) / s,
                quarter * s,
                (m[1][2] + m[2][1]) / s,
            )
        } else {
            let s = (one + t22 - t00 - t11).sqrt() * T::lit(2.0);
            Self::new(
                (m[1][0] - m[0][1]) / s,
                (m[0][2] + m[2][0]) / s,
                (m[1][2] + m[2][1]) / s,
                quarter * s,
            )
        };
        q.normalized()
    }

    /// `q_dot = 1/2 * q (x) [0, omega_body]`. See the module conventions.
    #[inline]
    pub fn derivative(self, omega_body: Vec3<T>) -> Self {
        let w = Self::from_parts(T::zero(), omega_body);
        let d = self.mul_quat(w);
        Self::new(
            d.w * T::lit(0.5),
            d.x * T::lit(0.5),
            d.y * T::lit(0.5),
            d.z * T::lit(0.5),
        )
    }

    /// Advance the attitude by `dt` under a constant body rate.
    ///
    /// Composes with the exact exponential of the rotation vector rather than
    /// taking an Euler step on `q_dot`. The Euler step leaves the norm growing
    /// every cycle -- at 10 Hz over a multi-day campaign that is millions of
    /// steps of accumulating renormalisation error, which is exactly the kind
    /// of thing Gate B would otherwise mistake for an `f32` precision effect.
    #[inline]
    pub fn integrate(self, omega_body: Vec3<T>, dt: T) -> Self {
        self.mul_quat(Self::from_rotation_vector(omega_body * dt))
            .normalized()
    }

    /// Shortest rotation taking unit vector `from` onto unit vector `to`.
    ///
    /// Used by the pointing solver to turn "this body axis must face along the
    /// velocity vector" into an attitude. The antiparallel case is not an edge
    /// case to be guarded against but a real one — a commanded area is
    /// symmetric in the velocity direction, so the solver reaches it routinely
    /// — and there the rotation axis is genuinely undefined, so *any*
    /// perpendicular will do.
    pub fn from_arc(from: Vec3<T>, to: Vec3<T>) -> Self {
        let (Some(a), Some(b)) = (from.normalized(), to.normalized()) else {
            return Self::identity();
        };
        let dot = a.dot(b);
        if dot > T::one() - T::lit(1e-9) {
            return Self::identity();
        }
        if dot < T::lit(-1.0) + T::lit(1e-9) {
            // Antiparallel: rotate by pi about any axis perpendicular to `a`.
            // Cross with whichever cardinal axis `a` is least aligned to, so
            // the result is always well conditioned.
            let axis = if a.x.abs() < T::lit(0.9) {
                a.cross(Vec3::unit_x())
            } else {
                a.cross(Vec3::unit_y())
            };
            return Self::from_parts(T::zero(), axis.normalized_or(Vec3::unit_z()));
        }
        let axis = a.cross(b);
        // q = [1 + a.b, a x b], normalised: the half-angle form, which avoids
        // an acos and its conditioning loss near zero and pi.
        Self::from_parts(T::one() + dot, axis).normalized()
    }

    /// Rotation taking `self` to `target`, expressed in `self`'s body frame.
    ///
    /// This is the attitude *error* the controller drives to zero, and it is
    /// canonicalised so the controller always takes the short way round.
    #[inline]
    pub fn error_to(self, target: Self) -> Self {
        self.conjugate().mul_quat(target).canonical()
    }

    /// Angle between two attitudes, radians, in `[0, pi]`.
    #[inline]
    pub fn angle_to(self, other: Self) -> T {
        self.error_to(other).to_rotation_vector().norm()
    }

    /// Finite, and unit to within `tol`.
    ///
    /// The fault-injection work in phase 4 corrupts the active quaternion, and
    /// this is the check that catches it before the controller acts on it.
    #[inline]
    pub fn is_valid(self, tol: T) -> bool {
        let n2 = self.norm_squared();
        n2.is_finite() && (n2 - T::one()).abs() <= tol
    }
}

impl<T: Real> Mul for Quat<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_quat(rhs)
    }
}

/// Build the RSW (radial / along-track / cross-track) frame from an inertial
/// position and velocity.
///
/// Returns the rotation taking an **RSW** vector into **TEME**, matching the
/// direction convention of [`Quat::rotate`]. `None` for a degenerate state
/// (zero position, or velocity parallel to position) where the frame is
/// undefined.
///
/// The ground segment reports its uncertainty model in RSW
/// (`backend/ml_artifacts/uncertainty_model.json` has one coefficient row per
/// axis), so this is the frame Gate B has to express divergence in for the
/// comparison to mean anything.
pub fn rsw_from_state<T: Real>(r_teme: Vec3<T>, v_teme: Vec3<T>) -> Option<Mat3<T>> {
    let r_hat = r_teme.normalized()?;
    let w_hat = r_teme.cross(v_teme).normalized()?;
    let s_hat = w_hat.cross(r_hat);
    // Columns are the RSW basis vectors in TEME, so R * v_rsw = v_teme.
    Some(Mat3::from_rows([
        [r_hat.x, s_hat.x, w_hat.x],
        [r_hat.y, s_hat.y, w_hat.y],
        [r_hat.z, s_hat.z, w_hat.z],
    ]))
}
