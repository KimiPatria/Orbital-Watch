//! Sensor models: gyro, magnetometer, coarse sun sensors.
//!
//! Idealised relative to real parts — see the README's Limitations — but not
//! idealised in the ways that would make the estimator's job artificially
//! easy. Specifically:
//!
//! * the gyro has a **drifting bias**, not just white noise, which is the
//!   whole reason the filter estimates bias as a state;
//! * the sun sensors **return nothing in eclipse**, expressed as `Option`
//!   rather than a zero vector, so the estimator cannot accidentally treat a
//!   dark sensor as a measurement of "the sun is at the origin";
//! * the magnetometer is **corrupted by the magnetorquers**, at a level that
//!   swamps the field being measured.
//!
//! That last one is the justification for the interleave in
//! `fsw_core::control::TorquerInterleave`, and it is modelled rather than
//! asserted: a 0.2 A m^2 coil roughly 10 cm from the sensor produces about
//! 40 microtesla there, against an ambient field of about 30. Sampling while
//! the torquers are live does not give a noisy reading of the Earth's field;
//! it gives a reading of the spacecraft's own coil.

use crate::rng::Rng;
use fsw_core::linalg::Vec3;

/// Coupling from commanded dipole to spurious field at the magnetometer,
/// tesla per A m^2. From the on-axis dipole field at ~10 cm.
pub const TORQUER_COUPLING_T_PER_AM2: f64 = 2.0e-4;

#[derive(Debug, Clone, Copy)]
pub struct GyroConfig {
    /// Angular random walk, rad/s^(1/2).
    pub arw: f64,
    /// Rate random walk driving the bias, rad/s^(3/2).
    pub rrw: f64,
    /// Bias at power-on, rad/s.
    pub initial_bias: Vec3<f64>,
    /// Full-scale rate, rad/s. Beyond this the output clips, which is exactly
    /// what happens to a real MEMS gyro during a violent tumble.
    pub full_scale: f64,
}

impl Default for GyroConfig {
    fn default() -> Self {
        Self {
            // ~0.15 deg/sqrt(hr).
            arw: 4.4e-5,
            rrw: 1.0e-7,
            // ~0.6 deg/s of turn-on bias: poor, but realistic for the class,
            // and it makes bias estimation matter.
            initial_bias: Vec3::new(1.0e-2, -7.0e-3, 4.0e-3),
            // +/- 2000 deg/s.
            full_scale: 34.9,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MagnetometerConfig {
    /// White noise per axis, tesla.
    pub noise_t: f64,
    /// Coupling to the commanded torquer dipole, tesla per A m^2.
    pub torquer_coupling: f64,
}

impl Default for MagnetometerConfig {
    fn default() -> Self {
        Self {
            noise_t: 3.0e-7,
            torquer_coupling: TORQUER_COUPLING_T_PER_AM2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SunSensorConfig {
    /// 1-sigma error per unit-vector component. Coarse sensors are coarse:
    /// this is a few degrees.
    pub noise: f64,
}

impl Default for SunSensorConfig {
    fn default() -> Self {
        Self { noise: 0.03 }
    }
}

/// The vehicle's sensors, with their evolving internal state.
pub struct SensorSuite {
    pub gyro: GyroConfig,
    pub magnetometer: MagnetometerConfig,
    pub sun_sensor: SunSensorConfig,
    /// True gyro bias, which drifts. The estimator is trying to find this.
    bias: Vec3<f64>,
    rng: Rng,
}

impl SensorSuite {
    pub fn new(seed: u64) -> Self {
        let gyro = GyroConfig::default();
        Self {
            bias: gyro.initial_bias,
            gyro,
            magnetometer: MagnetometerConfig::default(),
            sun_sensor: SunSensorConfig::default(),
            rng: Rng::new(seed),
        }
    }

    /// The bias the estimator is chasing. Test-only visibility into truth.
    pub fn true_bias(&self) -> Vec3<f64> {
        self.bias
    }

    /// Advance the bias random walk by `dt`.
    pub fn advance_bias(&mut self, dt: f64) {
        let s = self.gyro.rrw * dt.sqrt();
        self.bias += Vec3::new(
            self.rng.normal_scaled(s),
            self.rng.normal_scaled(s),
            self.rng.normal_scaled(s),
        );
    }

    /// Measured body rate, rad/s.
    pub fn read_gyro(&mut self, omega_true: Vec3<f64>, dt: f64) -> Vec3<f64> {
        let s = self.gyro.arw / dt.sqrt();
        let noisy = omega_true
            + self.bias
            + Vec3::new(
                self.rng.normal_scaled(s),
                self.rng.normal_scaled(s),
                self.rng.normal_scaled(s),
            );
        let fs = self.gyro.full_scale;
        Vec3::new(
            noisy.x.clamp(-fs, fs),
            noisy.y.clamp(-fs, fs),
            noisy.z.clamp(-fs, fs),
        )
    }

    /// Measured magnetic field in the body frame, tesla.
    ///
    /// `commanded_dipole` is what the torquers are being driven with *right
    /// now*. Pass `Vec3::zero()` when they are off; anything else contaminates
    /// the reading, which is the point.
    pub fn read_magnetometer(
        &mut self,
        b_body_true: Vec3<f64>,
        commanded_dipole: Vec3<f64>,
    ) -> Vec3<f64> {
        let n = self.magnetometer.noise_t;
        let contamination = commanded_dipole * self.magnetometer.torquer_coupling;
        b_body_true
            + contamination
            + Vec3::new(
                self.rng.normal_scaled(n),
                self.rng.normal_scaled(n),
                self.rng.normal_scaled(n),
            )
    }

    /// Measured sun direction in the body frame, or `None` in eclipse.
    ///
    /// Returning `Option` rather than a zero vector is a deliberate interface
    /// choice: it makes "the sun is not visible" impossible to confuse with
    /// "the sun is in this direction", which is the bug that would otherwise
    /// only appear at the eclipse boundary.
    pub fn read_sun_sensor(
        &mut self,
        sun_body_true: Vec3<f64>,
        eclipsed: bool,
    ) -> Option<Vec3<f64>> {
        if eclipsed {
            return None;
        }
        let n = self.sun_sensor.noise;
        let noisy = sun_body_true
            + Vec3::new(
                self.rng.normal_scaled(n),
                self.rng.normal_scaled(n),
                self.rng.normal_scaled(n),
            );
        noisy.normalized()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gyro_reports_rate_plus_bias() {
        let mut s = SensorSuite::new(1);
        let truth = Vec3::new(0.01, 0.0, 0.0);
        // Average many reads to wash out the white noise and expose the bias.
        let mut sum = Vec3::zero();
        let n = 20_000;
        for _ in 0..n {
            sum += s.read_gyro(truth, 0.1);
        }
        let mean = sum / n as f64;
        let expected = truth + s.true_bias();
        assert!(
            (mean - expected).norm() < 1e-4,
            "mean {mean:?} should approach rate plus bias {expected:?}"
        );
    }

    #[test]
    fn gyro_clips_at_full_scale_rather_than_reporting_nonsense() {
        let mut s = SensorSuite::new(2);
        let insane = Vec3::new(1000.0, 0.0, 0.0);
        let read = s.read_gyro(insane, 0.1);
        assert!((read.x - s.gyro.full_scale).abs() < 1e-9);
    }

    #[test]
    fn gyro_bias_drifts_over_time() {
        let mut s = SensorSuite::new(3);
        let b0 = s.true_bias();
        for _ in 0..100_000 {
            s.advance_bias(0.1);
        }
        assert!(
            (s.true_bias() - b0).norm() > 1e-7,
            "bias should random-walk away from its start"
        );
    }

    /// The measurement that justifies the whole interleave.
    #[test]
    fn torquers_swamp_the_magnetometer() {
        let mut s = SensorSuite::new(4);
        let earth = Vec3::new(3.0e-5, 0.0, 0.0);
        let clean = s.read_magnetometer(earth, Vec3::zero());
        let dirty = s.read_magnetometer(earth, Vec3::new(0.0, 0.2, 0.0));

        let clean_err = (clean - earth).norm() / earth.norm();
        let dirty_err = (dirty - earth).norm() / earth.norm();
        assert!(
            clean_err < 0.05,
            "clean reading should be good: {clean_err}"
        );
        assert!(
            dirty_err > 0.5,
            "a live torquer must dominate the reading, error was only {dirty_err}"
        );
        // And the direction is wrong by a large angle, not just the magnitude.
        let angle = clean
            .normalized()
            .unwrap()
            .dot(dirty.normalized().unwrap())
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees();
        assert!(
            angle > 30.0,
            "contaminated field points {angle} degrees off; the estimator would \
             chase the spacecraft's own coil"
        );
    }

    #[test]
    fn sun_sensor_is_dark_in_eclipse() {
        let mut s = SensorSuite::new(5);
        assert!(s.read_sun_sensor(Vec3::unit_x(), true).is_none());
        assert!(s.read_sun_sensor(Vec3::unit_x(), false).is_some());
    }

    #[test]
    fn sun_sensor_returns_a_unit_vector_near_truth() {
        let mut s = SensorSuite::new(6);
        let truth = Vec3::new(0.0, 0.0, 1.0);
        let mut worst: f64 = 0.0;
        for _ in 0..1000 {
            let m = s.read_sun_sensor(truth, false).expect("lit");
            assert!((m.norm() - 1.0).abs() < 1e-12);
            worst = worst.max(m.dot(truth).clamp(-1.0, 1.0).acos().to_degrees());
        }
        assert!(
            (1.0..15.0).contains(&worst),
            "coarse sun sensor error should be a few degrees, worst was {worst}"
        );
    }
}
