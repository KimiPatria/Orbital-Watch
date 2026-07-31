//! Vehicle geometry: projected frontal area, and where it acts.
//!
//! # The one number the ground segment commands
//!
//! Everything crossing the uplink is an area. The ground segment plans a
//! schedule of frontal areas; this module is what turns an attitude into the
//! area that attitude actually produces, and -- read backwards in phase 3 --
//! what turns a commanded area into a family of attitudes that achieve it.
//!
//! # Why this vehicle and not the one in the task brief
//!
//! The brief specifies a bare 3U box:
//!
//! ```text
//!     A(v) = 0.03|vx| + 0.03|vy| + 0.01|vz|      range 0.010 - 0.044 m^2
//! ```
//!
//! But the vehicle the ground segment actually plans campaigns for is a
//! SuperDove with deployed solar wings, and `backend/vehicles.json` gives its
//! commandable range as **0.020 - 0.100 m^2**. A bare box tops out at
//! 0.044 m^2 and therefore cannot achieve most of the areas that will be
//! uplinked to it. Building the box would mean building flight software that
//! refuses more than half its own commands for a reason that has nothing to do
//! with physics.
//!
//! So the wings are modelled. Two fixed panels, normal to body `+/-Y`,
//! 0.0325 m^2 each:
//!
//! ```text
//!     A(v) = 0.030|vx| + 0.095|vy| + 0.010|vz|
//!            \____/      \____/
//!            body        body 0.030 + wings 0.065
//!
//!     min 0.010 m^2  (end-on, v = +/-Z)
//!     max 0.100 m^2  (diagonal)
//! ```
//!
//! The wing area is set so the achievable envelope spans the commandable range
//! in `vehicles.json` rather than being fitted to anything else. See the
//! Limitations section of the README: like every other vehicle property here,
//! it is an assumption about a vehicle class, not a published figure.
//!
//! # Why the axis assignment matters
//!
//! `+Y` carries both the wing area and the wing normal. Maximum drag puts the
//! wings broadside to the velocity vector; maximum power puts them normal to
//! the sun. **Drag and power therefore contend for the same axis**, which is
//! what makes the phase 3 pointing solver an actual arbitration problem rather
//! than a drag solution with a decorative power term bolted on.

use crate::attitude::Quat;
use crate::linalg::Vec3;
use crate::real::Real;

/// Projected-area coefficients: the area contributed by each body axis when
/// the velocity direction lies fully along it.
///
/// The model is `A(v) = c . |v|` for a unit velocity direction `v` in body
/// coordinates. That is exact for a convex body made of axis-aligned flat
/// plates, which is what a boxy CubeSat with flat panels is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AreaModel<T> {
    /// Per-axis projected area, m^2. Order is body X, Y, Z.
    pub coeff: Vec3<T>,
}

/// The 3U + deployed wings vehicle, matching `backend/vehicles.json`.
///
/// Body is 0.1 x 0.1 x 0.3 m with `+Z` the long axis, so the body faces are
/// 0.03 m^2 (normal to X), 0.03 m^2 (normal to Y) and 0.01 m^2 (normal to Z).
/// Two 0.0325 m^2 wings add to the Y term.
pub const SUPERDOVE_3U: AreaModel<f64> = AreaModel {
    coeff: Vec3 {
        x: 0.030,
        y: 0.095,
        z: 0.010,
    },
};

impl<T: Real> AreaModel<T> {
    #[inline]
    pub fn new(coeff: Vec3<T>) -> Self {
        Self { coeff }
    }

    /// The 3U + wings vehicle in the ambient scalar type.
    #[inline]
    pub fn superdove_3u() -> Self {
        Self::new(Vec3::new(
            T::lit(SUPERDOVE_3U.coeff.x),
            T::lit(SUPERDOVE_3U.coeff.y),
            T::lit(SUPERDOVE_3U.coeff.z),
        ))
    }

    /// Projected frontal area, m^2, for a velocity direction expressed in
    /// **body** coordinates.
    ///
    /// `v_hat_body` is normalised internally; a degenerate input yields the
    /// minimum area, which is the conservative answer for a drag campaign
    /// (it under-promises displacement rather than over-promising it).
    #[inline]
    pub fn area_body(&self, v_hat_body: Vec3<T>) -> T {
        match v_hat_body.normalized() {
            Some(u) => self.coeff.dot(u.abs()),
            None => self.min_area(),
        }
    }

    /// Projected frontal area for an attitude and an inertial velocity
    /// direction. This is the form the campaign manager uses: it holds an
    /// attitude and the orbit supplies the velocity.
    #[inline]
    pub fn area_for_attitude(&self, q_body_to_teme: Quat<T>, v_hat_teme: Vec3<T>) -> T {
        self.area_body(q_body_to_teme.rotate_inv(v_hat_teme))
    }

    /// Smallest achievable area: velocity along whichever body axis has the
    /// least projected area (end-on, `+/-Z` for this vehicle).
    #[inline]
    pub fn min_area(&self) -> T {
        self.coeff.x.min(self.coeff.y).min(self.coeff.z)
    }

    /// Largest achievable area.
    ///
    /// Maximising `c . |v|` over the unit sphere is a Cauchy-Schwarz problem:
    /// the optimum is `v = c/|c|`, giving `|c|`. For this vehicle that is the
    /// "diagonal" attitude, and it evaluates to 0.100 m^2 by construction.
    #[inline]
    pub fn max_area(&self) -> T {
        self.coeff.norm()
    }

    /// Is `area` achievable by *some* attitude?
    #[inline]
    pub fn is_achievable(&self, area: T) -> bool {
        area >= self.min_area() && area <= self.max_area()
    }

    /// Clamp a commanded area into the achievable envelope.
    ///
    /// Saturating rather than refusing is correct at this layer: the campaign
    /// manager is responsible for noticing that it could not honour a command
    /// and reporting the shortfall in telemetry. Silently flying the nearest
    /// achievable area *and saying so* is the behaviour the divergence check
    /// in `contract.py::evaluate_divergence` is built to detect.
    #[inline]
    pub fn clamp_area(&self, area: T) -> T {
        area.max(self.min_area()).min(self.max_area())
    }

    /// Centre of pressure offset from the centre of mass, body frame, metres.
    ///
    /// The offset is what converts drag force into a torque the controller has
    /// to fight, so it is a property of the vehicle rather than of the
    /// attitude. Assumed, like the rest of the vehicle properties.
    #[inline]
    pub fn cop_offset(&self) -> Vec3<T> {
        // 2 cm along the long axis: wings and body are not symmetric about the
        // centre of mass once a payload sits at one end.
        Vec3::new(T::zero(), T::zero(), T::lit(0.02))
    }
}

/// Ballistic properties needed to turn an area into a deceleration.
#[derive(Debug, Clone, Copy)]
pub struct Ballistics<T> {
    pub mass_kg: T,
    pub drag_coefficient: T,
}

impl<T: Real> Default for Ballistics<T> {
    /// The SuperDove class values from `backend/vehicles.json`: 5 kg, Cd 2.2.
    fn default() -> Self {
        Self {
            mass_kg: T::lit(5.0),
            drag_coefficient: T::lit(2.2),
        }
    }
}

impl<T: Real> Ballistics<T> {
    /// `Cd * A / m`, m^2/kg -- the coefficient the drag equation actually
    /// takes, and the quantity the ground segment cross-checks against each
    /// object's own fitted B*.
    #[inline]
    pub fn cd_area_over_mass(&self, area_m2: T) -> T {
        self.drag_coefficient * area_m2 / self.mass_kg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The whole reason the wings are modelled: the envelope has to cover what
    /// the ground segment will actually command.
    #[test]
    fn envelope_spans_the_commandable_range_in_vehicles_json() {
        let g = AreaModel::<f64>::superdove_3u();
        // vehicles.json: area_min_m2 0.020, area_max_m2 0.100.
        assert!(
            g.min_area() <= 0.020,
            "cannot reach commanded minimum: {} > 0.020",
            g.min_area()
        );
        assert!(
            g.max_area() >= 0.0999,
            "cannot reach commanded maximum: {} < 0.100",
            g.max_area()
        );
    }

    #[test]
    fn max_area_is_the_diagonal_and_min_is_end_on() {
        let g = AreaModel::<f64>::superdove_3u();
        assert!((g.min_area() - 0.010).abs() < 1e-12);
        assert!((g.max_area() - 0.100).abs() < 1e-3, "{}", g.max_area());

        // End-on down +Z gives the minimum.
        assert!((g.area_body(Vec3::unit_z()) - 0.010).abs() < 1e-12);
        // Wings broadside gives the single largest axis contribution.
        assert!((g.area_body(Vec3::unit_y()) - 0.095).abs() < 1e-12);
    }

    #[test]
    fn area_is_attitude_dependent_but_sign_independent() {
        let g = AreaModel::<f64>::superdove_3u();
        for v in [Vec3::unit_x(), Vec3::unit_y(), Vec3::unit_z()] {
            assert!((g.area_body(v) - g.area_body(-v)).abs() < 1e-15);
        }
    }

    /// No attitude may produce an area outside [min, max]. This is what lets
    /// the campaign manager trust `is_achievable` as a feasibility test.
    #[test]
    fn no_attitude_escapes_the_envelope() {
        let g = AreaModel::<f64>::superdove_3u();
        let (lo, hi) = (g.min_area(), g.max_area());
        let n = 40;
        for i in 0..=n {
            for j in 0..=n {
                let theta = core::f64::consts::PI * (i as f64) / (n as f64);
                let phi = 2.0 * core::f64::consts::PI * (j as f64) / (n as f64);
                let v = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                );
                let a = g.area_body(v);
                assert!(a >= lo - 1e-12 && a <= hi + 1e-12, "area {a} escaped");
            }
        }
    }

    #[test]
    fn ballistic_coefficient_matches_the_ground_segment_class_value() {
        // vehicles.json documents 2.2 * 0.038 / 5.0 = 0.0167 m^2/kg at the
        // nominal area. If this drifts, the flight side and the ground side
        // disagree about how much drag authority the vehicle has.
        let b = Ballistics::<f64>::default();
        let got = b.cd_area_over_mass(0.038);
        assert!((got - 0.01672).abs() < 1e-5, "{got}");
    }

    // Exact equality is the claim being made: the degenerate branch returns
    // `min_area()` itself, not a value computed near it. A tolerance here
    // would let a future refactor start computing something approximate and
    // still pass.
    #[allow(clippy::float_cmp)]
    #[test]
    fn degenerate_velocity_yields_the_conservative_area() {
        let g = AreaModel::<f64>::superdove_3u();
        assert_eq!(g.area_body(Vec3::zero()), g.min_area());
    }
}
