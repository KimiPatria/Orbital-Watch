//! A representative control-cycle workload, for Gate A.
//!
//! # Why not a synthetic FLOP burn
//!
//! Gate A asks how much wall time it costs to emulate a second of flight. That
//! answer depends on the *instruction mix*, not just an operation count: the
//! VFP's single-cycle multiply-accumulate, the loads and stores around a 6x6
//! covariance, and the transcendentals in the quaternion exponential all
//! emulate at different rates. A tight `a = a * b + c` loop would measure the
//! best case and mislead every scheduling decision downstream.
//!
//! So this is shaped like the real thing: one MEKF covariance propagation and
//! update over 6 states, plus the quaternion and geometry calls a control
//! cycle actually makes. Roughly 1400 floating-point operations, which is the
//! right order for the estimator described in the phase 1 plan.
//!
//! It is deliberately *not* the real estimator -- that does not exist yet, and
//! Gate A must be measurable before it does. When the real one lands, the
//! number should be re-measured rather than assumed to carry over.

use core::hint::black_box;
use fsw_core::attitude::Quat;
use fsw_core::geometry::AreaModel;
use fsw_core::linalg::Vec3;

/// MEKF state dimension: 3 attitude error + 3 gyro bias.
pub const N: usize = 6;

/// Persistent state, so the workload cannot be hoisted out of the loop and
/// each cycle depends on the last -- as the real filter does.
pub struct CycleState {
    pub q: Quat<f32>,
    pub bias: Vec3<f32>,
    pub p: [[f32; N]; N],
    pub geometry: AreaModel<f32>,
}

impl Default for CycleState {
    fn default() -> Self {
        let mut p = [[0.0f32; N]; N];
        for (i, row) in p.iter_mut().enumerate() {
            // Attitude error starts far more uncertain than gyro bias, which
            // is what a cold start actually looks like.
            row[i] = if i < 3 { 1.0e-2 } else { 1.0e-6 };
        }
        Self {
            q: Quat::identity(),
            bias: Vec3::new(1.0e-4, -2.0e-4, 5.0e-5),
            p,
            geometry: AreaModel::superdove_3u(),
        }
    }
}

/// One control cycle's arithmetic. Returns a checksum so the optimiser cannot
/// delete the work.
pub fn control_cycle(st: &mut CycleState, t: f32) -> f32 {
    // --- attitude kinematics -------------------------------------------
    let omega = Vec3::new(
        0.01 * libm::sinf(t * 0.1),
        -0.02 * libm::cosf(t * 0.07),
        0.005,
    );
    let measured = omega + st.bias;
    st.q = st.q.integrate(measured - st.bias, 0.1);

    // --- covariance propagation: P = F P F' + Q -------------------------
    // F for a MEKF is I + dt * [[-[w]x, -I], [0, 0]]; the structure matters
    // less than the shape of the arithmetic, which is two 6x6 products.
    let dt = 0.1f32;
    let mut f = [[0.0f32; N]; N];
    for (i, row) in f.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    f[0][1] = dt * omega.z;
    f[0][2] = -dt * omega.y;
    f[1][0] = -dt * omega.z;
    f[1][2] = dt * omega.x;
    f[2][0] = dt * omega.y;
    f[2][1] = -dt * omega.x;
    f[0][3] = -dt;
    f[1][4] = -dt;
    f[2][5] = -dt;

    let mut fp = [[0.0f32; N]; N];
    for i in 0..N {
        for j in 0..N {
            let mut acc = 0.0f32;
            for k in 0..N {
                acc += f[i][k] * st.p[k][j];
            }
            fp[i][j] = acc;
        }
    }
    for i in 0..N {
        for j in 0..N {
            let mut acc = 0.0f32;
            for k in 0..N {
                acc += fp[i][k] * f[j][k]; // F P F^T
            }
            // Process noise on the diagonal: gyro ARW on attitude, random
            // walk on bias.
            st.p[i][j] = acc + if i == j { 1.0e-9 } else { 0.0 };
        }
    }

    // --- measurement update with a 3-vector observation ------------------
    // H = [I3 | 0], so S = P[0..3][0..3] + R and the gain is P H^T S^-1.
    let r_meas = 4.0e-4f32;
    let mut s = [[0.0f32; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = st.p[i][j] + if i == j { r_meas } else { 0.0 };
        }
    }
    // 3x3 inverse by cofactors.
    let c00 = s[1][1] * s[2][2] - s[1][2] * s[2][1];
    let c01 = s[1][2] * s[2][0] - s[1][0] * s[2][2];
    let c02 = s[1][0] * s[2][1] - s[1][1] * s[2][0];
    let det = s[0][0] * c00 + s[0][1] * c01 + s[0][2] * c02;
    let inv_det = if det.abs() > 1.0e-30 { 1.0 / det } else { 0.0 };
    let s_inv = [
        [
            c00 * inv_det,
            (s[0][2] * s[2][1] - s[0][1] * s[2][2]) * inv_det,
            (s[0][1] * s[1][2] - s[0][2] * s[1][1]) * inv_det,
        ],
        [
            c01 * inv_det,
            (s[0][0] * s[2][2] - s[0][2] * s[2][0]) * inv_det,
            (s[0][2] * s[1][0] - s[0][0] * s[1][2]) * inv_det,
        ],
        [
            c02 * inv_det,
            (s[0][1] * s[2][0] - s[0][0] * s[2][1]) * inv_det,
            (s[0][0] * s[1][1] - s[0][1] * s[1][0]) * inv_det,
        ],
    ];

    let mut k = [[0.0f32; 3]; N];
    for i in 0..N {
        for j in 0..3 {
            let mut acc = 0.0f32;
            for m in 0..3 {
                acc += st.p[i][m] * s_inv[m][j];
            }
            k[i][j] = acc;
        }
    }

    // Innovation from a synthetic vector observation.
    let innov = Vec3::new(
        1.0e-3 * libm::sinf(t),
        -5.0e-4 * libm::cosf(t * 1.3),
        2.0e-4,
    );
    let dx = [
        k[0][0] * innov.x + k[0][1] * innov.y + k[0][2] * innov.z,
        k[1][0] * innov.x + k[1][1] * innov.y + k[1][2] * innov.z,
        k[2][0] * innov.x + k[2][1] * innov.y + k[2][2] * innov.z,
        k[3][0] * innov.x + k[3][1] * innov.y + k[3][2] * innov.z,
        k[4][0] * innov.x + k[4][1] * innov.y + k[4][2] * innov.z,
        k[5][0] * innov.x + k[5][1] * innov.y + k[5][2] * innov.z,
    ];

    // Covariance update P = (I - K H) P.
    let mut p_new = st.p;
    for i in 0..N {
        for j in 0..N {
            let mut acc = st.p[i][j];
            for m in 0..3 {
                acc -= k[i][m] * st.p[m][j];
            }
            p_new[i][j] = acc;
        }
    }
    st.p = p_new;

    // --- multiplicative reset: fold the error into the quaternion --------
    st.q =
        st.q.mul_quat(Quat::from_rotation_vector(Vec3::new(dx[0], dx[1], dx[2])))
            .normalized();
    st.bias = st.bias + Vec3::new(dx[3], dx[4], dx[5]);

    // --- geometry: the area this attitude is producing -------------------
    let v_hat = Vec3::new(libm::cosf(t * 0.01), libm::sinf(t * 0.01), 0.0);
    let area = st.geometry.area_for_attitude(st.q, v_hat);

    black_box(area + st.q.w + st.bias.x + st.p[0][0])
}
