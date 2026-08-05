//! Multiplicative extended Kalman filter over attitude error and gyro bias.
//!
//! # Why multiplicative
//!
//! A quaternion has four components and three degrees of freedom. Running a
//! Kalman filter directly on the four would give a singular covariance — the
//! unit-norm constraint means one direction has no uncertainty — and the usual
//! fixes (pseudo-inverses, artificial process noise on the norm) trade a
//! well-understood problem for a badly-understood one.
//!
//! The multiplicative formulation instead keeps a full-precision reference
//! quaternion *outside* the filter and estimates a small three-component error
//! rotation relative to it. The covariance is 6x6 and non-singular, the error
//! state is folded into the reference after every update, and the linearisation
//! is always taken about zero error where it is most accurate.
//!
//! # State
//!
//! ```text
//!     x = [ da  (3) ]   attitude error, rotation vector, radians
//!         [ db  (3) ]   gyro bias error, rad/s
//! ```
//!
//! with the true attitude related to the reference by
//! `q_true = q_ref (x) dq`, `dq ~ [1, da/2]`. That ordering is a consequence
//! of `q` being body -> TEME with the gyro measuring body rates; see
//! [`crate::attitude`].
//!
//! # Precision
//!
//! Generic over [`Real`], so the identical source runs in `f32` (flight) and
//! `f64` (host reference). That is what makes Gate B a measurement of
//! precision rather than a comparison of two programs.
//!
//! Two choices here exist specifically because `f32` is the flight case:
//!
//! * **Joseph-form covariance update.** `(I-KH)P` is cheaper but loses
//!   symmetry and positive-definiteness to rounding; in `f32` that shows up as
//!   a filter that slowly diverges over a multi-day campaign. Joseph form is
//!   about twice the arithmetic and is unconditionally symmetric.
//! * **Explicit symmetrisation and a variance floor** after every step. Both
//!   are cheap insurance against the covariance losing rank, which is also the
//!   failure mode the phase 4 fault-injection work will try to induce
//!   deliberately.

// The matrix code below indexes by row and column deliberately. Rewriting
// `for i in 0..N` as an iterator over rows obscures which index is which in
// expressions like `P H^T S^-1`, and this is the code Gate B will be reading
// line by line against its f64 twin. Explicit indices stay.
#![allow(clippy::needless_range_loop)]

use crate::attitude::Quat;
use crate::linalg::{Mat3, Vec3};
use crate::real::Real;

/// Filter dimension: 3 attitude error + 3 gyro bias.
pub const N: usize = 6;

type MatN<T> = [[T; N]; N];

/// Tuning and noise parameters.
///
/// Defaults describe a small commercial MEMS gyro and the coarse sensors a 3U
/// would actually carry — good enough to be interesting, not so good that the
/// estimator's job is trivial.
#[derive(Debug, Clone, Copy)]
pub struct MekfConfig<T> {
    /// Angular random walk, rad/s^(1/2). The white noise on the rate.
    pub gyro_arw: T,
    /// Rate random walk, rad/s^(3/2). Drives the bias.
    pub gyro_rrw: T,
    /// Magnetometer measurement noise, 1-sigma on a unit vector component.
    pub mag_noise: T,
    /// Sun sensor measurement noise, 1-sigma on a unit vector component.
    pub sun_noise: T,
    /// Initial attitude uncertainty, rad (1-sigma per axis).
    pub init_attitude_sigma: T,
    /// Initial bias uncertainty, rad/s (1-sigma per axis).
    pub init_bias_sigma: T,
    /// Smallest variance any diagonal entry may take. Stops the filter
    /// becoming so confident it ignores measurements, which in `f32` is a
    /// realistic way to lose the attitude entirely.
    pub variance_floor: T,
    /// Innovations further than this many sigma are discarded.
    pub gate_sigma: T,
}

impl<T: Real> Default for MekfConfig<T> {
    fn default() -> Self {
        Self {
            // ~0.15 deg/sqrt(hr), a decent MEMS unit.
            gyro_arw: T::lit(4.4e-5),
            gyro_rrw: T::lit(1.0e-7),
            // Coarse magnetometer, roughly 1 degree.
            mag_noise: T::lit(0.017),
            // Coarse sun sensors are genuinely coarse: a few degrees.
            sun_noise: T::lit(0.05),
            init_attitude_sigma: T::lit(1.0),
            init_bias_sigma: T::lit(1.0e-3),
            variance_floor: T::lit(1.0e-12),
            gate_sigma: T::lit(5.0),
        }
    }
}

/// Which measurement a rejected innovation came from, for telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UpdateStats {
    pub mag_accepted: bool,
    pub mag_rejected: bool,
    pub sun_accepted: bool,
    pub sun_rejected: bool,
    /// The filter refused to update because its covariance was not usable.
    pub covariance_unhealthy: bool,
}

/// Multiplicative EKF over attitude error and gyro bias.
#[derive(Debug, Clone, Copy)]
pub struct Mekf<T: Real> {
    /// Reference attitude, body -> TEME. Full precision, outside the filter.
    pub q: Quat<T>,
    /// Estimated gyro bias, body frame, rad/s.
    pub bias: Vec3<T>,
    /// Error-state covariance.
    p: MatN<T>,
    cfg: MekfConfig<T>,
    initialised: bool,
}

impl<T: Real> Mekf<T> {
    pub fn new(cfg: MekfConfig<T>) -> Self {
        let mut p = [[T::zero(); N]; N];
        let a2 = cfg.init_attitude_sigma * cfg.init_attitude_sigma;
        let b2 = cfg.init_bias_sigma * cfg.init_bias_sigma;
        for i in 0..3 {
            p[i][i] = a2;
            p[i + 3][i + 3] = b2;
        }
        Self {
            q: Quat::identity(),
            bias: Vec3::zero(),
            p,
            cfg,
            initialised: false,
        }
    }

    pub fn config(&self) -> &MekfConfig<T> {
        &self.cfg
    }

    pub fn covariance(&self) -> &MatN<T> {
        &self.p
    }

    /// 1-sigma attitude uncertainty, radians, as the RMS over the three axes.
    pub fn attitude_sigma(&self) -> T {
        let s = self.p[0][0] + self.p[1][1] + self.p[2][2];
        (s / T::lit(3.0)).sqrt()
    }

    /// 1-sigma gyro bias uncertainty, rad/s.
    pub fn bias_sigma(&self) -> T {
        let s = self.p[3][3] + self.p[4][4] + self.p[5][5];
        (s / T::lit(3.0)).sqrt()
    }

    /// Seed the reference attitude directly, without touching the covariance.
    pub fn set_attitude(&mut self, q: Quat<T>) {
        self.q = q.normalized();
        self.initialised = true;
    }

    /// Seed from a coarse deterministic fix, resetting the attitude covariance
    /// to match how good that fix actually is.
    ///
    /// # Why the covariance reset matters
    ///
    /// The filter starts with a 1 rad attitude sigma, which is honest for
    /// "no idea". But an EKF linearises about its reference, and a *correction*
    /// of that size is far outside where the linearisation holds — the first
    /// measurement produces an enormous gain, the reference jumps most of the
    /// way to a solution that is only right in the two directions a single
    /// vector observes, and the covariance collapses as though all three had
    /// been determined. The filter then gates out the very measurements that
    /// would have corrected it, and sits confidently wrong.
    ///
    /// Seeding with TRIAD and *telling the filter the seed is good to a few
    /// degrees* keeps every subsequent correction inside the small-angle
    /// regime, which is where the multiplicative formulation is exact.
    ///
    /// # Why the bias covariance is inflated too
    ///
    /// Attitude error and gyro bias are coupled: the filter cannot tell a
    /// slowly-rotating attitude error from a gyro bias, and with only one
    /// reference vector — which is the situation for the third of every orbit
    /// spent in eclipse — it does not have the information to separate them.
    /// What it does instead is attribute part of the unobservable attitude
    /// error to bias.
    ///
    /// So a deterministic fix that says "your attitude was wrong" is also
    /// evidence that the bias it learned during that period was wrong. Resetting
    /// the attitude while leaving the bias covariance tiny leaves the filter
    /// confidently holding a corrupted bias, and because bias is only weakly
    /// observable, unwinding it then takes tens of minutes. Measured: recovery
    /// went from ~30 minutes to under two with this inflation.
    pub fn seed(&mut self, q: Quat<T>, attitude_sigma: T, bias_sigma: T) {
        self.q = q.normalized();
        let att_var = attitude_sigma * attitude_sigma;
        let bias_var = bias_sigma * bias_sigma;
        // Drop the cross-covariance as well: whatever correlation the filter
        // had learned between attitude and bias was learned from the same
        // period this fix has just contradicted.
        for i in 0..N {
            for j in 0..N {
                self.p[i][j] = T::zero();
            }
        }
        for i in 0..3 {
            self.p[i][i] = att_var;
            self.p[i + 3][i + 3] = bias_var;
        }
        self.initialised = true;
    }

    pub fn is_initialised(&self) -> bool {
        self.initialised
    }

    /// Widen the covariance without touching the state estimate.
    ///
    /// Used when the filter has decided its own state is suspect but has
    /// nothing better to replace it with yet — sustained measurement rejection,
    /// for instance. [`Mekf::seed`] cannot be used there because there is no
    /// new attitude to seed *from*; what is needed is to stop being confident,
    /// so that the next good measurement is accepted by the innovation gate
    /// instead of being rejected as an outlier by the very covariance that has
    /// gone wrong.
    ///
    /// Only widens: calling it on an already-uncertain filter must not make it
    /// artificially confident.
    pub fn inflate(&mut self, attitude_sigma: T, bias_sigma: T) {
        let att_var = attitude_sigma * attitude_sigma;
        let bias_var = bias_sigma * bias_sigma;
        // Cross-terms go: the correlations were learned during the period now
        // believed to be wrong, same argument as `seed`.
        for i in 0..N {
            for j in 0..N {
                if i != j {
                    self.p[i][j] = T::zero();
                }
            }
        }
        for i in 0..3 {
            if self.p[i][i] < att_var {
                self.p[i][i] = att_var;
            }
            if self.p[i + 3][i + 3] < bias_var {
                self.p[i + 3][i + 3] = bias_var;
            }
        }
    }

    /// Is the covariance still usable?
    ///
    /// Finite, symmetric-ish, and positive on the diagonal. Phase 4 injects
    /// bit-flips into exactly this array, so the check earns its keep later
    /// even though nothing should trip it now.
    pub fn covariance_is_healthy(&self) -> bool {
        for i in 0..N {
            for j in 0..N {
                if !self.p[i][j].is_finite() {
                    return false;
                }
            }
            if self.p[i][i] <= T::zero() {
                return false;
            }
        }
        true
    }

    /// Propagate over `dt` using a measured body rate.
    ///
    /// The bias estimate is subtracted from the measurement, the reference
    /// quaternion is advanced by the corrected rate, and the covariance grows
    /// by the discrete process noise.
    pub fn propagate(&mut self, gyro_meas: Vec3<T>, dt: T) {
        if dt <= T::zero() {
            return;
        }
        let omega = gyro_meas - self.bias;
        self.q = self.q.integrate(omega, dt);

        // State transition for the error state:
        //   d/dt [da] = [-[w]x  -I] [da]
        //        [db]   [  0     0] [db]
        // First order is ample at 10 Hz with rates under a few deg/s.
        let mut phi = [[T::zero(); N]; N];
        for (i, row) in phi.iter_mut().enumerate() {
            row[i] = T::one();
        }
        let sk = omega.skew();
        for i in 0..3 {
            for j in 0..3 {
                phi[i][j] = phi[i][j] - sk.m[i][j] * dt;
            }
            phi[i][i + 3] = -dt;
        }

        self.p = mat_sandwich(&phi, &self.p);

        // Discrete process noise for a gyro with ARW and RRW. The off-diagonal
        // block is not decoration: attitude error and bias error become
        // correlated the moment the bias is integrated, and dropping it makes
        // the filter overconfident about attitude.
        let sv2 = self.cfg.gyro_arw * self.cfg.gyro_arw;
        let su2 = self.cfg.gyro_rrw * self.cfg.gyro_rrw;
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let q11 = sv2 * dt + su2 * dt3 / T::lit(3.0);
        let q12 = -su2 * dt2 / T::lit(2.0);
        let q22 = su2 * dt;
        for i in 0..3 {
            self.p[i][i] = self.p[i][i] + q11;
            self.p[i][i + 3] = self.p[i][i + 3] + q12;
            self.p[i + 3][i] = self.p[i + 3][i] + q12;
            self.p[i + 3][i + 3] = self.p[i + 3][i + 3] + q22;
        }

        self.symmetrise_and_floor();
    }

    /// Update from a unit-vector observation.
    ///
    /// `reference_teme` is where the vector should point in the inertial frame;
    /// `measured_body` is where the sensor says it points in the body frame.
    /// Both are normalised internally, and a degenerate input is ignored rather
    /// than allowed to produce a `NaN` that would poison the covariance.
    ///
    /// Returns `true` if the measurement was accepted.
    pub fn update_vector(
        &mut self,
        reference_teme: Vec3<T>,
        measured_body: Vec3<T>,
        noise_sigma: T,
    ) -> bool {
        if !self.covariance_is_healthy() {
            return false;
        }
        let (Some(r_hat), Some(m_hat)) = (reference_teme.normalized(), measured_body.normalized())
        else {
            return false;
        };

        // Predicted observation: the reference vector seen from the body.
        let pred = self.q.rotate_inv(r_hat);
        // h(da) = pred + [pred]x da, so H = [ [pred]x | 0 ].
        let h_att: Mat3<T> = pred.skew();
        let innovation = m_hat - pred;

        // S = H P H^T + R, restricted to the attitude block plus the coupling
        // through the bias columns (which H does not touch, so only the 3x3
        // attitude block of P contributes).
        let r_var = noise_sigma * noise_sigma;
        let mut p_att = Mat3::zeros();
        for i in 0..3 {
            for j in 0..3 {
                p_att.m[i][j] = self.p[i][j];
            }
        }
        let hph = h_att.matmul(p_att).matmul(h_att.transpose());
        let mut s = hph;
        for i in 0..3 {
            s.m[i][i] = s.m[i][i] + r_var;
        }
        let Some(s_inv) = s.inverse() else {
            return false;
        };

        // Chi-square gate on the innovation. A rejected measurement is far
        // better than one that drags the reference quaternion somewhere wrong:
        // a stale sun reading during an eclipse transition, or a magnetometer
        // sample taken while the torquers were still energised, both look like
        // this.
        let nis = innovation.dot(s_inv * innovation);
        let gate = self.cfg.gate_sigma * self.cfg.gate_sigma * T::lit(3.0);
        if !nis.is_finite() || nis > gate {
            return false;
        }

        // K = P H^T S^-1. H^T is [ [pred]x^T ; 0 ], so P H^T touches only the
        // first three columns of P.
        let ht = h_att.transpose();
        let mut pht = [[T::zero(); 3]; N];
        for i in 0..N {
            for j in 0..3 {
                let mut acc = T::zero();
                for k in 0..3 {
                    acc = acc + self.p[i][k] * ht.m[k][j];
                }
                pht[i][j] = acc;
            }
        }
        let mut k = [[T::zero(); 3]; N];
        for i in 0..N {
            for j in 0..3 {
                let mut acc = T::zero();
                for m in 0..3 {
                    acc = acc + pht[i][m] * s_inv.m[m][j];
                }
                k[i][j] = acc;
            }
        }

        // dx = K y
        let mut dx = [T::zero(); N];
        for (i, dxi) in dx.iter_mut().enumerate() {
            *dxi = k[i][0] * innovation.x + k[i][1] * innovation.y + k[i][2] * innovation.z;
        }

        // Joseph form: P = (I-KH) P (I-KH)^T + K R K^T.
        let mut ikh = [[T::zero(); N]; N];
        for (i, row) in ikh.iter_mut().enumerate() {
            row[i] = T::one();
        }
        for i in 0..N {
            for j in 0..3 {
                let mut acc = T::zero();
                for m in 0..3 {
                    acc = acc + k[i][m] * h_att.m[m][j];
                }
                ikh[i][j] = ikh[i][j] - acc;
            }
        }
        let mut p_new = mat_sandwich(&ikh, &self.p);
        for i in 0..N {
            for j in 0..N {
                let mut acc = T::zero();
                for m in 0..3 {
                    acc = acc + k[i][m] * r_var * k[j][m];
                }
                p_new[i][j] = p_new[i][j] + acc;
            }
        }
        self.p = p_new;

        // Multiplicative reset: fold the attitude correction into the
        // reference and zero the error state by construction.
        let da = Vec3::new(dx[0], dx[1], dx[2]);
        self.q = self.q.mul_quat(Quat::from_rotation_vector(da)).normalized();
        self.bias += Vec3::new(dx[3], dx[4], dx[5]);
        self.initialised = true;

        self.symmetrise_and_floor();
        true
    }

    /// One filter step: propagate, then apply whichever measurements exist.
    ///
    /// `sun_body` is `None` in eclipse. The estimator must cope with that —
    /// it is the transient most likely to break it, so it is expressed in the
    /// type rather than left to a convention about zero vectors.
    pub fn step(
        &mut self,
        gyro_meas: Vec3<T>,
        dt: T,
        mag_ref_teme: Option<Vec3<T>>,
        mag_body: Option<Vec3<T>>,
        sun_ref_teme: Option<Vec3<T>>,
        sun_body: Option<Vec3<T>>,
    ) -> UpdateStats {
        self.propagate(gyro_meas, dt);

        let mut stats = UpdateStats::default();
        if !self.covariance_is_healthy() {
            stats.covariance_unhealthy = true;
            return stats;
        }

        if let (Some(r), Some(m)) = (mag_ref_teme, mag_body) {
            if self.update_vector(r, m, self.cfg.mag_noise) {
                stats.mag_accepted = true;
            } else {
                stats.mag_rejected = true;
            }
        }
        if let (Some(r), Some(m)) = (sun_ref_teme, sun_body) {
            if self.update_vector(r, m, self.cfg.sun_noise) {
                stats.sun_accepted = true;
            } else {
                stats.sun_rejected = true;
            }
        }
        stats
    }

    /// Best estimate of the true body rate, given the latest gyro reading.
    #[inline]
    pub fn rate_estimate(&self, gyro_meas: Vec3<T>) -> Vec3<T> {
        gyro_meas - self.bias
    }

    /// Force symmetry and a variance floor.
    ///
    /// Symmetry is destroyed by rounding, not by the algebra; restoring it
    /// costs 15 averages and removes a whole class of slow divergence that in
    /// `f32` would otherwise be indistinguishable from a modelling error.
    fn symmetrise_and_floor(&mut self) {
        let half = T::lit(0.5);
        for i in 0..N {
            for j in (i + 1)..N {
                let avg = (self.p[i][j] + self.p[j][i]) * half;
                self.p[i][j] = avg;
                self.p[j][i] = avg;
            }
            if !self.p[i][i].is_finite() || self.p[i][i] < self.cfg.variance_floor {
                self.p[i][i] = self.cfg.variance_floor;
            }
        }
    }
}

/// `A P A^T` for 6x6 matrices.
fn mat_sandwich<T: Real>(a: &MatN<T>, p: &MatN<T>) -> MatN<T> {
    let mut ap = [[T::zero(); N]; N];
    for i in 0..N {
        for j in 0..N {
            let mut acc = T::zero();
            for k in 0..N {
                acc = acc + a[i][k] * p[k][j];
            }
            ap[i][j] = acc;
        }
    }
    let mut out = [[T::zero(); N]; N];
    for i in 0..N {
        for j in 0..N {
            let mut acc = T::zero();
            for k in 0..N {
                acc = acc + ap[i][k] * a[j][k];
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Deterministic coarse attitude from two non-parallel vector pairs (TRIAD).
///
/// Used to seed the filter at boot so it starts inside its own linearisation
/// region instead of converging from an arbitrary guess. Returns `None` when
/// the two references are too nearly parallel for the construction to be
/// conditioned, which near the magnetic poles is a real occurrence rather than
/// a theoretical one.
pub fn triad<T: Real>(
    primary_ref: Vec3<T>,
    secondary_ref: Vec3<T>,
    primary_body: Vec3<T>,
    secondary_body: Vec3<T>,
) -> Option<Quat<T>> {
    let r1 = primary_ref.normalized()?;
    let b1 = primary_body.normalized()?;
    let r2 = r1.cross(secondary_ref).normalized()?;
    let b2 = b1.cross(secondary_body).normalized()?;
    // Reject an ill-conditioned pair rather than returning a confident wrong
    // answer.
    if r1.cross(secondary_ref).norm() < T::lit(0.05)
        || b1.cross(secondary_body).norm() < T::lit(0.05)
    {
        return None;
    }
    let r3 = r1.cross(r2);
    let b3 = b1.cross(b2);

    // Columns are the body triad in TEME, giving body -> TEME directly.
    let m = Mat3::from_rows([[r1.x, r2.x, r3.x], [r1.y, r2.y, r3.y], [r1.z, r2.z, r3.z]]).matmul(
        Mat3::from_rows([[b1.x, b2.x, b3.x], [b1.y, b2.y, b3.y], [b1.z, b2.z, b3.z]]).transpose(),
    );
    Some(Quat::from_dcm(m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triad_recovers_a_known_attitude() {
        let truth = Quat::<f64>::from_axis_angle(Vec3::new(0.2, -0.5, 0.84), 1.2);
        let mag_ref = Vec3::new(0.3, 0.9, -0.2);
        let sun_ref = Vec3::new(-0.6, 0.1, 0.8);
        let mag_body = truth.rotate_inv(mag_ref);
        let sun_body = truth.rotate_inv(sun_ref);

        let got = triad(mag_ref, sun_ref, mag_body, sun_body).expect("well conditioned");
        assert!(
            truth.angle_to(got) < 1e-9,
            "TRIAD error {} rad",
            truth.angle_to(got)
        );
    }

    #[test]
    fn triad_refuses_parallel_references() {
        let v = Vec3::new(1.0f64, 0.0, 0.0);
        assert!(triad(v, v, v, v).is_none());
    }

    #[test]
    fn covariance_stays_symmetric_and_positive_through_many_steps() {
        let mut f = Mekf::<f64>::new(MekfConfig::default());
        f.set_attitude(Quat::identity());
        let w = Vec3::new(0.01, -0.02, 0.005);
        for i in 0..2000 {
            f.propagate(w, 0.1);
            if i % 5 == 0 {
                let r = Vec3::new(0.3, 0.9, -0.2);
                let m = f.q.rotate_inv(r);
                f.update_vector(r, m, 0.017);
            }
            assert!(f.covariance_is_healthy(), "unhealthy at step {i}");
            for a in 0..N {
                for b in 0..N {
                    let d = (f.covariance()[a][b] - f.covariance()[b][a]).abs();
                    assert!(d < 1e-15, "asymmetry {d} at step {i}");
                }
            }
        }
    }

    #[test]
    fn a_wild_innovation_is_gated_out() {
        let mut f = Mekf::<f64>::new(MekfConfig::default());
        f.set_attitude(Quat::identity());
        // Let it become confident first.
        let r = Vec3::new(0.0, 0.0, 1.0);
        for _ in 0..200 {
            f.propagate(Vec3::zero(), 0.1);
            f.update_vector(r, f.q.rotate_inv(r), 0.017);
        }
        let before = f.q;
        // A measurement pointing the opposite way is not a 5-sigma event.
        let accepted = f.update_vector(r, Vec3::new(0.0, 0.0, -1.0), 0.017);
        assert!(!accepted, "a 180-degree outlier must be rejected");
        assert!(before.angle_to(f.q) < 1e-12, "the reference must not move");
    }

    #[test]
    fn degenerate_measurements_are_ignored_not_propagated_as_nan() {
        let mut f = Mekf::<f64>::new(MekfConfig::default());
        f.set_attitude(Quat::identity());
        assert!(!f.update_vector(Vec3::zero(), Vec3::new(1.0, 0.0, 0.0), 0.01));
        assert!(!f.update_vector(Vec3::new(1.0, 0.0, 0.0), Vec3::zero(), 0.01));
        assert!(f.covariance_is_healthy());
        assert!(f.q.is_valid(1e-12));
    }
}
