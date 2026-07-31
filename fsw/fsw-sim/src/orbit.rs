//! Orbit propagation via SGP4, in TEME.
//!
//! Seeded from a real catalogue TLE that the ground segment already screens —
//! FLOCK 4G-15, NORAD 62678, the steerable asset in
//! `backend/tests/test_campaign.py`. The flight side therefore flies the same
//! orbit the ground side plans campaigns against, rather than a plausible-
//! looking circular approximation. Sun-synchronous at 97.4 degrees, roughly
//! 500 km, 15.3 revolutions per day.

use fsw_core::linalg::Vec3;

/// FLOCK 4G-15. Archived, so scenarios are deterministic and need no network.
pub const FLOCK_4G15_TLE: (&str, &str) = (
    "1 62678U 25009BX  26207.48166227  .00011780  00000+0  40613-3 0  9991",
    "2 62678  97.4010 289.1928 0005630 160.4847 199.6610 15.30140473142552",
);

/// Unix milliseconds of that TLE's epoch (2026-07-26T11:33:35.6Z), so a
/// scenario can start at the epoch without a date library.
pub const FLOCK_4G15_EPOCH_MS: u64 = 1_784_115_215_000;

/// Inertial state, SI, TEME.
#[derive(Debug, Clone, Copy)]
pub struct OrbitState {
    pub position_m: Vec3<f64>,
    pub velocity_m_s: Vec3<f64>,
}

impl OrbitState {
    pub fn altitude_km(&self) -> f64 {
        (self.position_m.norm() - fsw_core::environment::R_EARTH_M) / 1000.0
    }
}

/// SGP4 propagator bound to one TLE.
pub struct Orbit {
    constants: sgp4::Constants,
    epoch_ms: u64,
}

impl Orbit {
    /// Build from TLE lines.
    pub fn from_tle(line1: &str, line2: &str, epoch_ms: u64) -> Result<Self, String> {
        let elements = sgp4::Elements::from_tle(None, line1.as_bytes(), line2.as_bytes())
            .map_err(|e| format!("cannot parse TLE: {e}"))?;
        // AFSPC compatibility mode, which selects **WGS72**.
        //
        // `from_elements` would use WGS84, and that would be wrong here for a
        // reason that has nothing to do with WGS84 being a better geodetic
        // model: TLEs are *fitted* with WGS72, and the ground segment
        // propagates them with WGS72 (`backend/app/astro/drag.py` calls
        // `sgp4init(WGS72, ...)`). Using better constants than the data was
        // fitted with makes the propagation less accurate, not more, and it
        // would put a silent ~40 m offset between this simulator and both the
        // ground segment and the onboard port.
        let constants = sgp4::Constants::from_elements_afspc_compatibility_mode(&elements)
            .map_err(|e| format!("cannot initialise SGP4: {e}"))?;
        Ok(Self {
            constants,
            epoch_ms,
        })
    }

    /// The archived FLOCK 4G-15 orbit.
    pub fn flock_4g15() -> Self {
        Self::from_tle(FLOCK_4G15_TLE.0, FLOCK_4G15_TLE.1, FLOCK_4G15_EPOCH_MS)
            .expect("the archived TLE is valid")
    }

    pub fn epoch_ms(&self) -> u64 {
        self.epoch_ms
    }

    /// State at an absolute mission time.
    ///
    /// Returns `None` if SGP4 refuses the epoch — for a decaying object far
    /// past its TLE that is a real outcome, and silently returning a garbage
    /// state would corrupt every downstream torque.
    pub fn state_at(&self, t_ms: u64) -> Option<OrbitState> {
        let minutes = (t_ms as f64 - self.epoch_ms as f64) / 60_000.0;
        let p = self
            .constants
            .propagate(sgp4::MinutesSinceEpoch(minutes))
            .ok()?;
        let pos = Vec3::new(p.position[0], p.position[1], p.position[2]) * 1000.0;
        let vel = Vec3::new(p.velocity[0], p.velocity[1], p.velocity[2]) * 1000.0;
        if !pos.is_finite() || !vel.is_finite() {
            return None;
        }
        Some(OrbitState {
            position_m: pos,
            velocity_m_s: vel,
        })
    }

    /// Orbital period, seconds, from the TLE's mean motion.
    pub fn period_s(&self) -> f64 {
        // Mean motion is available through the initialised constants; recover
        // it from the semi-major axis implied by the state instead, which
        // avoids depending on the crate's internal field names.
        let a = self
            .state_at(self.epoch_ms)
            .map(|s| {
                let r = s.position_m.norm();
                let v2 = s.velocity_m_s.norm_squared();
                let mu = fsw_core::environment::MU_EARTH;
                1.0 / (2.0 / r - v2 / mu)
            })
            .unwrap_or(6_878_000.0);
        std::f64::consts::TAU * (a * a * a / fsw_core::environment::MU_EARTH).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_archived_tle_propagates() {
        let o = Orbit::flock_4g15();
        let s = o.state_at(o.epoch_ms()).expect("propagates at epoch");
        let alt = s.altitude_km();
        assert!(
            (400.0..650.0).contains(&alt),
            "FLOCK 4G-15 should be in low LEO, got {alt} km"
        );
        let speed = s.velocity_m_s.norm();
        assert!(
            (7_000.0..8_000.0).contains(&speed),
            "orbital speed {speed} m/s"
        );
    }

    #[test]
    fn period_is_about_ninety_four_minutes() {
        let p = Orbit::flock_4g15().period_s();
        assert!(
            (5_400.0..5_900.0).contains(&p),
            "15.3 rev/day is about 94 min, got {} min",
            p / 60.0
        );
    }

    #[test]
    fn the_orbit_is_sun_synchronous_retrograde() {
        let o = Orbit::flock_4g15();
        let s = o.state_at(o.epoch_ms()).expect("propagates");
        // 97.4 degrees inclination: the orbit normal tilts past the pole, so
        // the z component of specific angular momentum is negative.
        let h = s.position_m.cross(s.velocity_m_s);
        assert!(h.z < 0.0, "97.4 deg inclination is retrograde in z");
        let inc = (h.z / h.norm()).acos().to_degrees();
        assert!((inc - 97.4).abs() < 0.5, "inclination {inc}");
    }

    #[test]
    fn position_advances_over_one_orbit_and_returns() {
        let o = Orbit::flock_4g15();
        let t0 = o.epoch_ms();
        let period_ms = (o.period_s() * 1000.0) as u64;
        let a = o.state_at(t0).expect("t0");
        let b = o.state_at(t0 + period_ms / 2).expect("half");
        let c = o.state_at(t0 + period_ms).expect("full");

        // Half an orbit later it is on the far side.
        assert!(a.position_m.dot(b.position_m) < 0.0);
        // A full orbit later it is close to where it started (the orbit
        // precesses and decays, so "close" is tens of km, not metres).
        let drift = (c.position_m - a.position_m).norm();
        assert!(drift < 200_000.0, "drift after one orbit {drift} m");
    }
}
