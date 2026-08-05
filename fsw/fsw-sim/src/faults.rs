//! Fault injection: breaking things on purpose, on a schedule.
//!
//! # What this is for, and what it is not
//!
//! The acceptance scenarios so far all assume the hardware works. They measure
//! how well the flight software flies, not whether it survives. Phase 4's fault
//! injection asks the other question: when a sensor stops reporting, or reports
//! the same number forever, or the wheels lose most of their storage mid-plan,
//! does the vehicle **notice, degrade safely, and recover** — or does it fly on
//! confidently into a wall?
//!
//! That last case is not hypothetical here. [`crate::modes`]'s own
//! documentation records an eclipse start where the filter reported 0.18 degrees
//! of uncertainty while being 32 degrees wrong, entered Nominal, and closed the
//! wheel loop around a wrong attitude. A small covariance means "consistent with
//! what I have seen", not "correct". The faults below are chosen to attack
//! exactly that gap.
//!
//! # Why a schedule rather than random injection
//!
//! Every fault has a fixed window, and the scenario is seeded. A fault that
//! appears at a random time produces a test that fails once a fortnight and
//! cannot be bisected. These are reproducible: same seed, same fault, same
//! cycle, forever.
//!
//! # Stuck-at is the interesting one
//!
//! A dropout is easy: the reading is gone, and every consumer already has a
//! path for missing data because eclipse makes the sun sensor vanish twice an
//! orbit. **Stuck-at is harder, because the data looks fine.** A magnetometer
//! frozen at its last value is perfectly plausible, self-consistent, and wrong,
//! and it is exactly what drives a covariance-only mode gate into the failure
//! above.

use fsw_core::linalg::Vec3;

/// One injected fault and when it is active.
#[derive(Debug, Clone, Copy)]
pub struct FaultWindow {
    pub kind: FaultKind,
    /// Scenario-relative start and end, seconds. Half-open: `[start, end)`.
    pub start_s: f64,
    pub end_s: f64,
}

impl FaultWindow {
    pub fn active(&self, t_s: f64) -> bool {
        t_s >= self.start_s && t_s < self.end_s
    }
}

/// What breaks.
///
/// `PartialEq` only: two parameterised faults carry floats, and an `Eq` on
/// those would invite comparing them exactly. Matching is done on the
/// discriminant instead, so a fault is identified by *what* it is rather than
/// by the magnitude it happens to carry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FaultKind {
    /// The magnetometer stops reporting. Detumble depends on it exclusively,
    /// and the estimator loses its only always-available reference.
    MagnetometerDropout,
    /// The magnetometer reports its last good sample forever. Plausible,
    /// self-consistent and wrong — the case a covariance test cannot catch.
    MagnetometerStuck,
    /// The gyro stops reporting; propagation has to coast.
    GyroDropout,
    /// The gyro reports a constant offset — a hard bias step rather than the
    /// slow random walk the estimator is designed to track.
    GyroBiasStep { rad_s: f64 },
    /// The sun sensor stops reporting outside eclipse, so the two-vector fix
    /// the mode gate requires is unavailable while the vehicle is in daylight.
    SunSensorDropout,
    /// Wheel storage collapses to a fraction of nameplate mid-campaign.
    WheelStorageLoss { fraction: f64 },
}

impl FaultKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::MagnetometerDropout => "magnetometer_dropout",
            Self::MagnetometerStuck => "magnetometer_stuck",
            Self::GyroDropout => "gyro_dropout",
            Self::GyroBiasStep { .. } => "gyro_bias_step",
            Self::SunSensorDropout => "sun_sensor_dropout",
            Self::WheelStorageLoss { .. } => "wheel_storage_loss",
        }
    }
}

/// A schedule of faults, applied to sensor readings as they are taken.
///
/// Deliberately sits *outside* the sensor models rather than inside them: a
/// fault is not a property of a sensor, and mixing the two would make it
/// possible to accidentally ship a "faulty" sensor model into a clean run.
#[derive(Debug, Clone, Default)]
pub struct FaultInjector {
    windows: Vec<FaultWindow>,
    /// Last magnetometer reading, held so a stuck fault has something to
    /// repeat. `None` until the first good sample.
    held_mag: Option<Vec3<f64>>,
}

impl FaultInjector {
    pub fn new(windows: Vec<FaultWindow>) -> Self {
        Self {
            windows,
            held_mag: None,
        }
    }

    pub fn windows(&self) -> &[FaultWindow] {
        &self.windows
    }

    /// Is a fault of this kind active? Compares on the discriminant, so a
    /// parameterised fault matches regardless of its payload.
    pub fn active(&self, t_s: f64, kind: FaultKind) -> bool {
        self.windows.iter().any(|w| {
            w.active(t_s) && core::mem::discriminant(&w.kind) == core::mem::discriminant(&kind)
        })
    }

    fn find(&self, t_s: f64, kind: FaultKind) -> Option<FaultKind> {
        self.windows
            .iter()
            .find(|w| {
                w.active(t_s) && core::mem::discriminant(&w.kind) == core::mem::discriminant(&kind)
            })
            .map(|w| w.kind)
    }

    /// Names of every fault active now, for telemetry.
    pub fn active_names(&self, t_s: f64) -> Vec<&'static str> {
        self.windows
            .iter()
            .filter(|w| w.active(t_s))
            .map(|w| w.kind.name())
            .collect()
    }

    /// Apply magnetometer faults. `None` means the flight software gets no
    /// sample this cycle.
    pub fn magnetometer(&mut self, t_s: f64, reading: Vec3<f64>) -> Option<Vec3<f64>> {
        if self.active(t_s, FaultKind::MagnetometerDropout) {
            return None;
        }
        if self.active(t_s, FaultKind::MagnetometerStuck) {
            // Repeat the last good sample. If the fault starts before any good
            // sample exists there is nothing to hold, and a dropout is the
            // honest representation of that.
            return self.held_mag;
        }
        self.held_mag = Some(reading);
        Some(reading)
    }

    /// Apply gyro faults. `None` means no sample this cycle.
    pub fn gyro(&mut self, t_s: f64, reading: Vec3<f64>) -> Option<Vec3<f64>> {
        if self.active(t_s, FaultKind::GyroDropout) {
            return None;
        }
        match self.find(t_s, FaultKind::GyroBiasStep { rad_s: 0.0 }) {
            Some(FaultKind::GyroBiasStep { rad_s }) => Some(reading + Vec3::splat(rad_s)),
            _ => Some(reading),
        }
    }

    /// Apply sun-sensor faults on top of eclipse.
    pub fn sun_sensor(&mut self, t_s: f64, reading: Option<Vec3<f64>>) -> Option<Vec3<f64>> {
        if self.active(t_s, FaultKind::SunSensorDropout) {
            return None;
        }
        reading
    }

    /// Wheel storage available now, as a fraction of nameplate.
    pub fn wheel_storage_scale(&self, t_s: f64) -> f64 {
        match self.find(t_s, FaultKind::WheelStorageLoss { fraction: 1.0 }) {
            Some(FaultKind::WheelStorageLoss { fraction }) => fraction,
            _ => 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inj(kind: FaultKind) -> FaultInjector {
        FaultInjector::new(vec![FaultWindow {
            kind,
            start_s: 10.0,
            end_s: 20.0,
        }])
    }

    #[test]
    fn windows_are_half_open() {
        let w = FaultWindow {
            kind: FaultKind::GyroDropout,
            start_s: 10.0,
            end_s: 20.0,
        };
        assert!(!w.active(9.9));
        assert!(w.active(10.0));
        assert!(w.active(19.9));
        assert!(!w.active(20.0));
    }

    #[test]
    fn dropout_removes_the_sample_only_inside_the_window() {
        let mut f = inj(FaultKind::MagnetometerDropout);
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert!(f.magnetometer(5.0, v).is_some());
        assert!(f.magnetometer(15.0, v).is_none());
        assert!(f.magnetometer(25.0, v).is_some());
    }

    #[test]
    fn stuck_repeats_the_last_good_sample() {
        let mut f = inj(FaultKind::MagnetometerStuck);
        let good = Vec3::new(1.0, 0.0, 0.0);
        assert_eq!(f.magnetometer(5.0, good), Some(good));
        // Inside the window the true field has moved on, but the reading
        // has not — and nothing about the value itself says so.
        let moved = Vec3::new(0.0, 1.0, 0.0);
        assert_eq!(f.magnetometer(15.0, moved), Some(good));
        assert_eq!(f.magnetometer(25.0, moved), Some(moved));
    }

    #[test]
    fn stuck_before_any_good_sample_is_a_dropout() {
        let mut f = FaultInjector::new(vec![FaultWindow {
            kind: FaultKind::MagnetometerStuck,
            start_s: 0.0,
            end_s: 10.0,
        }]);
        assert!(f.magnetometer(1.0, Vec3::new(1.0, 0.0, 0.0)).is_none());
    }

    #[test]
    fn parameterised_faults_match_on_kind_not_payload() {
        let f = FaultInjector::new(vec![FaultWindow {
            kind: FaultKind::WheelStorageLoss { fraction: 0.2 },
            start_s: 0.0,
            end_s: 10.0,
        }]);
        assert_eq!(f.wheel_storage_scale(5.0), 0.2);
        assert_eq!(f.wheel_storage_scale(15.0), 1.0);
    }

    #[test]
    fn a_clean_injector_changes_nothing() {
        let mut f = FaultInjector::default();
        let v = Vec3::new(1.0, 2.0, 3.0);
        assert_eq!(f.magnetometer(0.0, v), Some(v));
        assert_eq!(f.gyro(0.0, v), Some(v));
        assert_eq!(f.sun_sensor(0.0, Some(v)), Some(v));
        assert_eq!(f.wheel_storage_scale(0.0), 1.0);
        assert!(f.active_names(0.0).is_empty());
    }
}
