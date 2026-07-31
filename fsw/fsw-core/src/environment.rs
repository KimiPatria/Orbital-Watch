//! Reference models: geomagnetic field, sun direction, eclipse.
//!
//! These are the *reference vectors* the estimator compares its sensor
//! readings against, so they have to run onboard. They are also what the
//! simulator uses to generate truth — see the Limitations note in the README
//! about the estimator and the simulator sharing a model.
//!
//! # Time is an integer, and that is not an accident
//!
//! Every function here takes mission time as `u64` milliseconds since the Unix
//! epoch rather than a Julian date, because a Julian date in `f32` is useless:
//! 2 460 000 has about seven significant digits, so `f32` resolves it to
//! roughly a tenth of a day. An estimator fed that would think the sun had not
//! moved for hours.
//!
//! The fix is to do the *range reduction in integer arithmetic*, where it is
//! exact, and only then convert the small residual to a float. Every angle
//! here is a linear function of time, so reducing the elapsed milliseconds
//! modulo the relevant period before converting keeps full `f32` precision on
//! the part of the number that matters. This costs a `u64` remainder per call
//! and buys the difference between a working estimator and a broken one.

use crate::linalg::Vec3;
use crate::real::Real;

/// Equatorial radius, metres.
pub const R_EARTH_M: f64 = 6_378_137.0;

/// Earth's gravitational parameter, m^3/s^2.
pub const MU_EARTH: f64 = 3.986_004_418e14;

/// Sidereal rotation rate, rad/s.
pub const EARTH_ROTATION_RAD_S: f64 = 7.292_115_0e-5;

/// One sidereal day in integer milliseconds. Used for exact range reduction.
/// The true value is 86 164 090.5 ms; the half-millisecond dropped here
/// accumulates to about 0.18 s per year, which is 1.3e-5 rad of Earth
/// rotation — far below the dipole model's own error.
const SIDEREAL_DAY_MS: u64 = 86_164_090;

/// Tropical and anomalistic years in integer milliseconds, for reducing the
/// solar mean longitude and mean anomaly respectively.
const TROPICAL_YEAR_MS: u64 = 31_556_926_080;
const ANOMALISTIC_YEAR_MS: u64 = 31_558_429_500;

/// Unix milliseconds at J2000.0 (2000-01-01T12:00:00Z).
const J2000_UNIX_MS: u64 = 946_728_000_000;

/// Greenwich mean sidereal time at J2000.0, radians.
const GMST_J2000_RAD: f64 = 4.894_961_212_735_793;

/// Dipole field strength at the magnetic equator on the surface, tesla.
const B0_TESLA: f64 = 3.12e-5;

/// Geomagnetic north pole: colatitude and east longitude, radians.
/// Approximately 80.4 N, 72.6 W. The dipole tilt is what makes magnetorquer
/// authority vary around the orbit and over the day, so it is modelled rather
/// than aligned with the spin axis.
const DIPOLE_COLAT_RAD: f64 = 0.167_551_608; // 9.6 degrees
const DIPOLE_ELONG_RAD: f64 = 5.014_549_869; // 287.3 degrees

/// Milliseconds since J2000, as a signed value. Negative before J2000.
#[inline]
fn ms_since_j2000(t_ms: u64) -> i64 {
    t_ms as i64 - J2000_UNIX_MS as i64
}

/// Reduce a signed millisecond count into `[0, period)`, exactly.
#[inline]
fn reduce_ms(elapsed: i64, period_ms: u64) -> u64 {
    let p = period_ms as i64;
    let r = elapsed % p;
    if r < 0 {
        (r + p) as u64
    } else {
        r as u64
    }
}

/// Greenwich mean sidereal time, radians in `[0, 2pi)`.
///
/// Reduced in integer milliseconds first; see the module note.
pub fn gmst_rad<T: Real>(t_ms: u64) -> T {
    let reduced = reduce_ms(ms_since_j2000(t_ms), SIDEREAL_DAY_MS);
    // The residual is under a sidereal day, so this stays exact in f32.
    let seconds = T::lit(reduced as f64 / 1000.0);
    let theta = T::lit(GMST_J2000_RAD) + T::lit(EARTH_ROTATION_RAD_S) * seconds;
    wrap_two_pi(theta)
}

#[inline]
fn wrap_two_pi<T: Real>(a: T) -> T {
    let two_pi = T::lit(core::f64::consts::TAU);
    let mut x = a;
    while x >= two_pi {
        x = x - two_pi;
    }
    while x < T::zero() {
        x = x + two_pi;
    }
    x
}

/// Unit vector from Earth toward the Sun, in TEME.
///
/// Low-precision analytic series (Astronomical Almanac), good to about
/// 0.01 degrees. The estimator's sun-sensor update is limited by the coarse
/// sensors' own few-degree accuracy, so more precision would buy nothing.
pub fn sun_unit_teme<T: Real>(t_ms: u64) -> Vec3<T> {
    let elapsed = ms_since_j2000(t_ms);

    // Mean longitude and mean anomaly, each reduced on its own period so the
    // conversion to T never sees a large number.
    let days_l = reduce_ms(elapsed, TROPICAL_YEAR_MS) as f64 / 86_400_000.0;
    let days_g = reduce_ms(elapsed, ANOMALISTIC_YEAR_MS) as f64 / 86_400_000.0;

    let deg = T::lit(core::f64::consts::PI / 180.0);
    let l: T = wrap_two_pi(T::lit(280.460) * deg + T::lit(0.985_647_4 * days_l) * deg);
    let g: T = wrap_two_pi(T::lit(357.528) * deg + T::lit(0.985_600_3 * days_g) * deg);

    // Ecliptic longitude: mean longitude plus the equation of centre.
    let lambda = l + T::lit(1.915) * deg * g.sin() + T::lit(0.020) * deg * (g + g).sin();
    // Obliquity. Its secular drift is ~0.013 deg/century, below this model's
    // error, so it is held fixed.
    let eps = T::lit(23.439) * deg;

    Vec3::new(
        lambda.cos(),
        eps.cos() * lambda.sin(),
        eps.sin() * lambda.sin(),
    )
}

/// Is the spacecraft in Earth's shadow?
///
/// Cylindrical shadow: no penumbra, and the Earth is a sphere. The estimator
/// only needs to know whether the sun sensors will return anything, and the
/// penumbra crossing for a 500 km orbit lasts a few seconds against an eclipse
/// of half an hour.
pub fn in_eclipse<T: Real>(r_teme_m: Vec3<T>, sun_unit: Vec3<T>) -> bool {
    let along = r_teme_m.dot(sun_unit);
    if along >= T::zero() {
        // Sunward hemisphere: never shadowed.
        return false;
    }
    // Perpendicular distance from the Earth-sun axis.
    let perp = r_teme_m - sun_unit * along;
    perp.norm() < T::lit(R_EARTH_M)
}

/// Geomagnetic field in TEME, tesla, from a tilted rotating dipole.
///
/// ```text
///     B(r) = B0 (Re/r)^3 [ n - 3 (n . r) r ]
/// ```
///
/// with `n` the dipole axis pointing toward the geomagnetic north pole. At the
/// magnetic equator this gives a northward field of `B0`; over the north pole
/// it points downward, which is the sign convention that matters when a
/// controller uses `B` to decide which way to torque.
///
/// A dipole is good to roughly 20-30% against IGRF. That is acceptable here
/// because the magnetorquer control laws depend on the field's *direction*
/// far more than its magnitude, and because the dominant effect being modelled
/// — that torquers produce no torque about **B**, so dumping effectiveness
/// varies around the orbit — is geometric.
pub fn magnetic_field_teme<T: Real>(r_teme_m: Vec3<T>, t_ms: u64) -> Vec3<T> {
    let n_hat = dipole_axis_teme::<T>(t_ms);
    let r = r_teme_m.norm();
    if r <= T::lit(1.0) {
        return Vec3::zero();
    }
    let r_hat = r_teme_m / r;
    let ratio = T::lit(R_EARTH_M) / r;
    let scale = T::lit(B0_TESLA) * ratio * ratio * ratio;
    (n_hat - r_hat * (T::lit(3.0) * n_hat.dot(r_hat))) * scale
}

/// Dipole axis (toward geomagnetic north) expressed in TEME.
pub fn dipole_axis_teme<T: Real>(t_ms: u64) -> Vec3<T> {
    let gmst = gmst_rad::<T>(t_ms);
    let colat = T::lit(DIPOLE_COLAT_RAD);
    // Earth-fixed dipole axis, then rotated into TEME about z by GMST.
    let lon = T::lit(DIPOLE_ELONG_RAD) + gmst;
    Vec3::new(
        colat.sin() * lon.cos(),
        colat.sin() * lon.sin(),
        colat.cos(),
    )
}

/// A ground station, for the comms term in the pointing solver.
///
/// The spacecraft has to know when a pass is happening and where the station
/// is, and both are cheap: a spherical Earth and a minimum elevation mask are
/// well inside the accuracy needed to decide "point the antenna roughly that
/// way". Nothing here feeds the orbit or the estimator.
#[derive(Debug, Clone, Copy)]
pub struct GroundStation<T> {
    pub lat_rad: T,
    pub lon_rad: T,
    pub alt_m: T,
    /// Below this elevation the pass does not count — the horizon, plus
    /// margin for terrain and atmospheric loss.
    pub min_elevation_rad: T,
}

impl<T: Real> GroundStation<T> {
    /// Svalbard, which is where polar-orbiting imaging constellations
    /// actually downlink: a 97-degree sun-synchronous orbit passes it on
    /// nearly every revolution.
    pub fn svalbard() -> Self {
        let deg = core::f64::consts::PI / 180.0;
        Self {
            lat_rad: T::lit(78.229 * deg),
            lon_rad: T::lit(15.408 * deg),
            alt_m: T::lit(450.0),
            min_elevation_rad: T::lit(10.0 * deg),
        }
    }

    /// Station position in TEME.
    pub fn position_teme(&self, t_ms: u64) -> Vec3<T> {
        let r = T::lit(R_EARTH_M) + self.alt_m;
        let lon = self.lon_rad + gmst_rad::<T>(t_ms);
        let (cl, sl) = (self.lat_rad.cos(), self.lat_rad.sin());
        Vec3::new(r * cl * lon.cos(), r * cl * lon.sin(), r * sl)
    }

    /// Unit vector from the spacecraft toward the station, if the station can
    /// see it. `None` outside a pass.
    pub fn look_from(&self, r_sc_teme: Vec3<T>, t_ms: u64) -> Option<Vec3<T>> {
        let station = self.position_teme(t_ms);
        let up = station.normalized()?;
        let to_sc = r_sc_teme - station;
        let range = to_sc.norm();
        if range <= T::lit(1.0) {
            return None;
        }
        // Elevation above the local horizontal.
        let sin_el = to_sc.dot(up) / range;
        if sin_el < self.min_elevation_rad.sin() {
            return None;
        }
        (station - r_sc_teme).normalized()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::Vec3;

    #[test]
    fn gmst_advances_one_turn_per_sidereal_day() {
        let t0 = 1_772_323_200_000u64;
        let a: f64 = gmst_rad(t0);
        let b: f64 = gmst_rad(t0 + SIDEREAL_DAY_MS);
        let diff = (a - b).abs();
        assert!(
            diff < 1e-3 || (diff - core::f64::consts::TAU).abs() < 1e-3,
            "GMST should return to itself after a sidereal day: {a} vs {b}"
        );
    }

    /// The reason time is an integer. A Julian date in f32 cannot resolve a
    /// control cycle; reduced milliseconds can.
    #[test]
    fn f32_time_still_resolves_a_control_cycle_after_years() {
        // Ten years past the epoch, ask for two times 100 ms apart.
        let far = 1_772_323_200_000u64 + 10 * 365 * 86_400_000;
        let a: f32 = gmst_rad(far);
        let b: f32 = gmst_rad(far + 100);
        // Exact inequality is precisely the claim: the two must not have
        // collapsed onto the same f32. A tolerance would defeat the test.
        #[allow(clippy::float_cmp)]
        let distinguishable = a != b;
        assert!(
            distinguishable,
            "f32 GMST must still distinguish two times 100 ms apart a decade out"
        );
        let expected = (EARTH_ROTATION_RAD_S * 0.1) as f32;
        assert!(
            ((b - a).abs() - expected).abs() < expected * 0.1,
            "advance over 100 ms should be ~{expected} rad, got {}",
            (b - a).abs()
        );
    }

    #[test]
    fn sun_vector_is_unit_and_moves_about_a_degree_a_day() {
        let t0 = 1_772_323_200_000u64;
        let a: Vec3<f64> = sun_unit_teme(t0);
        let b: Vec3<f64> = sun_unit_teme(t0 + 86_400_000);
        assert!((a.norm() - 1.0).abs() < 1e-12);
        assert!((b.norm() - 1.0).abs() < 1e-12);
        let angle = a.dot(b).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(
            (0.9..1.1).contains(&angle),
            "sun should move about a degree a day, moved {angle}"
        );
    }

    /// Northern summer: the sun sits north of the equator, so its TEME z
    /// component is positive. Pins the obliquity sign, which a magnitude-only
    /// check would miss.
    #[test]
    fn sun_is_north_of_the_equator_in_june() {
        // 2026-06-21T00:00:00Z
        let solstice = 1_782_000_000_000u64;
        let s: Vec3<f64> = sun_unit_teme(solstice);
        assert!(s.z > 0.35, "expected a northern declination, got z={}", s.z);
    }

    #[test]
    fn field_points_north_at_the_magnetic_equator() {
        // Put the spacecraft on the dipole equator by construction: any point
        // perpendicular to the dipole axis.
        let t = 1_772_323_200_000u64;
        let n: Vec3<f64> = dipole_axis_teme(t);
        let any = Vec3::new(1.0, 0.0, 0.0);
        let perp = any.cross(n).cross(n) * -1.0;
        let r = perp.normalized().expect("non-degenerate") * (R_EARTH_M + 500_000.0);

        let b = magnetic_field_teme(r, t);
        // On the dipole equator the field is parallel to the dipole axis.
        assert!(
            b.normalized().expect("nonzero").dot(n) > 0.99,
            "equatorial field should point along the dipole axis (north)"
        );
    }

    #[test]
    fn field_points_inward_over_the_magnetic_north_pole() {
        let t = 1_772_323_200_000u64;
        let n: Vec3<f64> = dipole_axis_teme(t);
        let r = n * (R_EARTH_M + 500_000.0);
        let b = magnetic_field_teme(r, t);
        // Field lines enter the Earth at the north magnetic pole, so B points
        // down -- antiparallel to the outward radial.
        assert!(
            b.normalized().expect("nonzero").dot(n) < -0.99,
            "polar field should point downward"
        );
    }

    #[test]
    fn field_strength_is_the_right_order_at_500_km() {
        let t = 1_772_323_200_000u64;
        let r: Vec3<f64> = Vec3::new(R_EARTH_M + 500_000.0, 0.0, 0.0);
        let b = magnetic_field_teme(r, t).norm();
        assert!(
            (1.0e-5..6.0e-5).contains(&b),
            "500 km field should be tens of microtesla, got {b}"
        );
    }

    #[test]
    fn a_station_sits_on_the_surface_and_rotates_with_the_earth() {
        let s = GroundStation::<f64>::svalbard();
        let t = 1_772_323_200_000u64;
        let a = s.position_teme(t);
        assert!(
            (a.norm() - R_EARTH_M).abs() < 5_000.0,
            "station should be on the surface, got r = {}",
            a.norm()
        );
        // High latitude: mostly polar.
        assert!(a.z / a.norm() > 0.95, "Svalbard should be near the pole");
        // Six hours later it has swung a quarter turn about the spin axis.
        let b = s.position_teme(t + 6 * 3_600_000);
        assert!((a.z - b.z).abs() < 1.0, "latitude must not change");
        assert!(
            (a.x - b.x).abs() > 1_000.0,
            "the station must rotate with the Earth"
        );
    }

    #[test]
    fn a_station_sees_a_spacecraft_overhead_and_not_one_on_the_far_side() {
        let s = GroundStation::<f64>::svalbard();
        let t = 1_772_323_200_000u64;
        let station = s.position_teme(t);
        let up = station.normalized().expect("nonzero");

        // 500 km directly overhead: visible, and the look vector points back
        // down toward the station.
        let overhead = station + up * 500_000.0;
        let look = s.look_from(overhead, t).expect("overhead pass is visible");
        assert!(look.dot(up) < -0.99, "look vector should point down");

        // Antipodal: never.
        assert!(s.look_from(-overhead, t).is_none());
        // On the horizon, below the mask.
        let horizon =
            station.cross(Vec3::unit_z()).normalized().expect("nonzero") * (R_EARTH_M + 500_000.0);
        assert!(s.look_from(horizon, t).is_none());
    }

    #[test]
    fn eclipse_is_behind_the_earth_and_only_there() {
        let sun: Vec3<f64> = Vec3::new(1.0, 0.0, 0.0);
        let alt = R_EARTH_M + 500_000.0;
        // Directly sunward: lit.
        assert!(!in_eclipse(Vec3::new(alt, 0.0, 0.0), sun));
        // Directly anti-sunward: shadowed.
        assert!(in_eclipse(Vec3::new(-alt, 0.0, 0.0), sun));
        // Anti-sunward but outside the shadow cylinder: lit.
        assert!(!in_eclipse(Vec3::new(-alt, alt, 0.0), sun));
        // Perpendicular: lit (the terminator side).
        assert!(!in_eclipse(Vec3::new(0.0, alt, 0.0), sun));
    }
}
