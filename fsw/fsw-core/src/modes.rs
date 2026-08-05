//! The flight computer's control loop and mode logic.
//!
//! This is the thing that runs at 10 Hz forever. It lives in `fsw-core` rather
//! than in the firmware crate because it must be runnable on the host at
//! `cargo test` speed *and* on the emulated MCU unchanged — that is the whole
//! basis for calling a native-versus-emulated difference a finding.
//!
//! # Modes
//!
//! ```text
//!     Detumble  --- rate below threshold, sustained ---> Acquire
//!     Acquire   --- estimator converged --------------> Nominal
//!     Nominal   --- rate exceeds threshold -----------> Detumble
//! ```
//!
//! **Detumble** uses magnetorquers and the magnetometer only. No estimator, no
//! wheels. It has to work when the vehicle is spinning too fast for the filter
//! to converge, which is exactly when nothing else can be trusted.
//!
//! **Acquire** runs the estimator but leaves the wheels idle, so a filter that
//! has not converged cannot command a slew based on a wrong attitude.
//!
//! Leaving Acquire requires **a deterministic two-vector fix**, not merely a
//! small covariance. That distinction is load-bearing and was found the hard
//! way. A magnetometer alone constrains two of three attitude degrees of
//! freedom — rotation about **B** is unobservable — but the filter's
//! covariance does not stay honest about that: as the body tumbles, different
//! directions become momentarily observable and the variance collapses in all
//! three. Measured behaviour of an eclipse start with the covariance test
//! alone: the filter reported a 0.18 degree uncertainty while being **32
//! degrees wrong**, entered Nominal, and closed the wheel loop around it.
//!
//! A small covariance means "consistent with what I have seen". It does not
//! mean "correct". Requiring a fix from two non-parallel references is what
//! makes the difference, and it is why the vehicle waits for sunrise rather
//! than trusting a confident number.
//!
//! **Nominal** is closed-loop pointing with wheels, plus magnetic momentum
//! dumping when the geometry allows it.
//!
//! The hysteresis on the rate threshold is not cosmetic: without it, a vehicle
//! sitting near the boundary chatters between magnetic and wheel control, and
//! the two fight.

use crate::attitude::Quat;
use crate::control::{
    AttitudeController, BDotDetumble, ControlOutput, TorquerInterleave, TorquerLimits, TorquerPhase,
};
use crate::linalg::Vec3;
use crate::mekf::{Mekf, MekfConfig, UpdateStats};
use crate::real::Real;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Magnetic detumble. Wheels idle.
    Detumble,
    /// Estimator running, wheels still idle.
    Acquire,
    /// Closed-loop pointing.
    Nominal,
}

/// Thresholds governing mode transitions.
#[derive(Debug, Clone, Copy)]
pub struct ModeConfig<T> {
    /// Leave Detumble below this rate, rad/s.
    pub detumble_exit_rate: T,
    /// Re-enter Detumble above this rate, rad/s. Must exceed the exit
    /// threshold, or the loop chatters.
    pub detumble_entry_rate: T,
    /// Leave Acquire once the filter's 1-sigma attitude uncertainty is below
    /// this, rad.
    pub acquire_exit_sigma: T,
    /// Consecutive cycles a condition must hold before the mode changes.
    pub dwell_cycles: u32,
    /// Attitude uncertainty to assign to a TRIAD seed, rad. Roughly the
    /// coarse sun sensor's own accuracy, since TRIAD is no better than its
    /// worst input.
    pub coarse_fix_sigma: T,
    /// Gyro bias uncertainty to restore on a coarse fix, rad/s. See
    /// [`crate::mekf::Mekf::seed`] for why this is inflated rather than left
    /// wherever the filter had driven it.
    pub coarse_fix_bias_sigma: T,
    /// Consecutive cycles of *rejected* vector measurements after which the
    /// filter's own state is distrusted and a re-acquisition is forced.
    ///
    /// # Why rejecting measurements can be the wrong answer
    ///
    /// The estimator gates measurements on their innovation, which is right
    /// when a sensor glitches: one wild magnetometer sample should not drag
    /// the attitude. But the gate cannot tell *which* side is wrong. If the
    /// gyro develops a hard bias, the propagated attitude walks away from
    /// truth, every perfectly good vector measurement then looks like an
    /// outlier, and the filter rejects them all — protecting a wrong state
    /// with the mechanism designed to protect a right one. It ends up
    /// confidently, permanently wrong, which is the exact failure the
    /// two-vector mode gate exists to prevent elsewhere.
    ///
    /// Sustained rejection is therefore read as evidence against the
    /// propagation rather than against the sensors: drop the fix, idle the
    /// wheels, and re-acquire from geometry.
    ///
    /// Found by fault injection (`fsw-sim/tests/phase4_faults.rs`); before
    /// this existed, a 0.3 deg/s gyro bias step left the estimator 180 degrees
    /// out and it never recovered.
    pub reacquire_after_rejections: u32,
}

impl<T: Real> Default for ModeConfig<T> {
    fn default() -> Self {
        Self {
            // 0.5 deg/s is the phase 1 detumble requirement.
            detumble_exit_rate: T::lit(0.008_727),
            // 3 deg/s: wheels cannot usefully fight more than this.
            detumble_entry_rate: T::lit(0.052_36),
            // ~1.7 degrees.
            acquire_exit_sigma: T::lit(0.03),
            dwell_cycles: 20,
            // ~5 degrees.
            coarse_fix_sigma: T::lit(0.09),
            coarse_fix_bias_sigma: T::lit(1.0e-3),
            // 30 s at 10 Hz. Long enough that an eclipse boundary or a burst
            // of torquer contamination cannot trigger it, short enough that a
            // genuinely wrong attitude is not flown for long.
            reacquire_after_rejections: 300,
        }
    }
}

/// What the loop did this cycle. Everything here is downlinked in phase 2.
#[derive(Debug, Clone, Copy)]
pub struct LoopReport<T> {
    pub mode: Mode,
    pub control: ControlOutput<T>,
    pub estimator: UpdateStats,
    /// Estimated body rate magnitude, rad/s.
    pub rate_estimate: T,
    /// Filter 1-sigma attitude uncertainty, rad.
    pub attitude_sigma: T,
    /// True if the magnetometer sample this cycle was usable.
    pub magnetometer_valid: bool,
}

/// Everything the flight computer needs to fly attitude.
pub struct FlightComputer<T: Real> {
    pub mekf: Mekf<T>,
    pub controller: AttitudeController<T>,
    pub bdot: BDotDetumble<T>,
    pub interleave: TorquerInterleave,
    pub modes: ModeConfig<T>,
    /// Wheel momentum as the flight computer believes it to be.
    ///
    /// Integrated from the commanded torque rather than read from a
    /// tachometer, which is not modelled. Phase 3's campaign manager reads
    /// this to decide whether a commanded drag hold is feasible, so it is
    /// public and is updated by the caller after each cycle.
    pub wheel_momentum: Vec3<T>,
    mode: Mode,
    dwell: u32,
    coarse_fix: bool,
    /// Consecutive cycles in which a vector measurement was offered and every
    /// one of them was rejected. Reset by any acceptance.
    rejection_streak: u32,
    /// Number of times the filter has been forced to re-acquire because its
    /// own state stopped being consistent with the measurements. Downlinked:
    /// a vehicle re-acquiring repeatedly has a hardware problem, and the
    /// ground should see that rather than infer it.
    reacquisitions: u32,
    /// Last magnetometer sample taken with the torquers off and settled.
    last_valid_mag: Option<Vec3<T>>,
    /// Dipole currently commanded, held so the caller knows what to energise
    /// during the driving phase.
    commanded_dipole: Vec3<T>,
}

impl<T: Real> FlightComputer<T> {
    pub fn new() -> Self {
        Self {
            mekf: Mekf::new(MekfConfig::default()),
            controller: AttitudeController::default(),
            bdot: BDotDetumble::default(),
            interleave: TorquerInterleave::default(),
            modes: ModeConfig::default(),
            wheel_momentum: Vec3::zero(),
            rejection_streak: 0,
            reacquisitions: 0,
            mode: Mode::Detumble,
            dwell: 0,
            coarse_fix: false,
            last_valid_mag: None,
            commanded_dipole: Vec3::zero(),
        }
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Force a mode. Used by tests and, in phase 4, by safe-mode recovery.
    pub fn set_mode(&mut self, mode: Mode) {
        if mode != self.mode {
            self.mode = mode;
            self.dwell = 0;
            self.bdot.reset();
        }
    }

    /// The dipole the torquers should be driven with during the driving phase
    /// of the current cycle.
    pub fn commanded_dipole(&self) -> Vec3<T> {
        self.commanded_dipole
    }

    /// Dipole to actually apply at `t_ms`, honouring the interleave.
    ///
    /// Zero outside the driving phase. The caller applies this to the physical
    /// torquers *and* passes it to the magnetometer model, which is what makes
    /// the contamination self-consistent.
    pub fn dipole_at(&self, t_ms: u64) -> Vec3<T> {
        match self.interleave.phase(t_ms) {
            TorquerPhase::Driving => self.commanded_dipole,
            _ => Vec3::zero(),
        }
    }

    /// Offer a magnetometer sample. Accepted only when the interleave says the
    /// torquers are off and the field has settled.
    ///
    /// Returns whether it was taken. A rejected sample is not a failure — it
    /// is the mechanism working.
    pub fn offer_magnetometer(&mut self, b_body: Vec3<T>, t_ms: u64) -> bool {
        if self.interleave.magnetometer_valid(t_ms) {
            self.last_valid_mag = Some(b_body);
            true
        } else {
            false
        }
    }

    /// Has a deterministic two-vector fix been taken yet?
    ///
    /// Deliberately separate from the filter's own `is_initialised`, which
    /// goes true on the first accepted measurement of *any* kind. Conflating
    /// them means that a single magnetometer update — which cannot determine
    /// attitude on its own — permanently blocks the TRIAD seed that could.
    pub fn has_coarse_fix(&self) -> bool {
        self.coarse_fix
    }

    /// How many times the filter has been forced to re-acquire.
    pub fn reacquisitions(&self) -> u32 {
        self.reacquisitions
    }

    /// Seed the estimator from two vector observations, if the geometry allows.
    ///
    /// Idempotent: once a fix has been taken this does nothing, so a caller
    /// can offer measurements every cycle without special-casing.
    pub fn coarse_initialise(
        &mut self,
        mag_ref: Vec3<T>,
        sun_ref: Vec3<T>,
        mag_body: Vec3<T>,
        sun_body: Vec3<T>,
    ) -> bool {
        if self.coarse_fix {
            return false;
        }
        match crate::mekf::triad(mag_ref, sun_ref, mag_body, sun_body) {
            Some(q) => {
                // TRIAD is only as good as the coarser of the two sensors, so
                // the seed is declared good to roughly the sun sensor's own
                // accuracy rather than to anything better.
                self.mekf.seed(
                    q,
                    self.modes.coarse_fix_sigma,
                    self.modes.coarse_fix_bias_sigma,
                );
                self.coarse_fix = true;
                true
            }
            None => false,
        }
    }

    /// One 10 Hz control cycle.
    ///
    /// `mag_ref_teme` and `sun_ref_teme` are the onboard model's predictions;
    /// `sun_body` is `None` in eclipse.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        t_ms: u64,
        dt: T,
        gyro: Vec3<T>,
        mag_ref_teme: Vec3<T>,
        sun_ref_teme: Vec3<T>,
        sun_body: Option<Vec3<T>>,
        q_cmd: Quat<T>,
    ) -> LoopReport<T> {
        let mag_body = self.last_valid_mag;
        let magnetometer_valid = mag_body.is_some();

        // The estimator runs in every mode, including Detumble, so that by the
        // time the rate is low enough to hand over to the wheels the filter
        // has already had orbits of magnetometer data to work with.
        let estimator = self.mekf.step(
            gyro,
            dt,
            mag_body.map(|_| mag_ref_teme),
            mag_body,
            sun_body.map(|_| sun_ref_teme),
            sun_body,
        );

        let omega_est = self.mekf.rate_estimate(gyro);
        let rate = omega_est.norm();
        let sigma = self.mekf.attitude_sigma();

        // --- is the filter's own state still consistent with the world? ---
        // Rejections only count when there was something to reject: in
        // eclipse with no magnetometer sample, nothing was offered and
        // silence is not evidence.
        let offered = estimator.mag_accepted
            || estimator.mag_rejected
            || estimator.sun_accepted
            || estimator.sun_rejected;
        let accepted = estimator.mag_accepted || estimator.sun_accepted;
        if offered {
            if accepted {
                self.rejection_streak = 0;
            } else {
                self.rejection_streak = self.rejection_streak.saturating_add(1);
            }
        }
        if self.coarse_fix && self.rejection_streak >= self.modes.reacquire_after_rejections {
            // Every measurement has disagreed for long enough that the cheaper
            // explanation is the propagation, not the sensors. Give up the fix
            // and fall back to Acquire, which idles the wheels: whatever is
            // wrong, closing a control loop around this attitude makes it
            // worse.
            self.coarse_fix = false;
            self.rejection_streak = 0;
            self.reacquisitions = self.reacquisitions.saturating_add(1);
            self.mode = Mode::Acquire;
            self.dwell = 0;
            // Reopen the filter so a fresh fix can actually take hold. Without
            // this the covariance stays tight around the wrong state and the
            // next good measurement is rejected too.
            self.mekf.inflate(
                self.modes.coarse_fix_sigma,
                self.modes.coarse_fix_bias_sigma,
            );
        }

        self.update_mode(rate, sigma);

        let control = match self.mode {
            Mode::Detumble => {
                // Magnetic only. The gyro is used for the mode decision but
                // not for control: B-dot deliberately depends on nothing but
                // the magnetometer.
                let dipole = match mag_body {
                    Some(b) => self.bdot.update(
                        b,
                        t_ms,
                        &TorquerLimits {
                            max_dipole: self.controller.torquers.max_dipole,
                        },
                    ),
                    None => self.commanded_dipole,
                };
                ControlOutput {
                    wheel_torque: Vec3::zero(),
                    dipole,
                    wheel_torque_saturated: false,
                    momentum_fraction: self.controller.wheels.saturation_fraction(Vec3::zero()),
                    attitude_error_rad: T::zero(),
                }
            }
            Mode::Acquire => {
                // Estimator converging; keep damping magnetically but do not
                // slew on an attitude that is not yet trustworthy.
                let dipole = match mag_body {
                    Some(b) => self.bdot.update(
                        b,
                        t_ms,
                        &TorquerLimits {
                            max_dipole: self.controller.torquers.max_dipole,
                        },
                    ),
                    None => Vec3::zero(),
                };
                ControlOutput {
                    wheel_torque: Vec3::zero(),
                    dipole,
                    wheel_torque_saturated: false,
                    momentum_fraction: T::zero(),
                    attitude_error_rad: self.mekf.q.angle_to(q_cmd),
                }
            }
            Mode::Nominal => self.controller.update(
                self.mekf.q,
                omega_est,
                q_cmd,
                self.wheel_momentum,
                mag_body,
                &self.interleave,
            ),
        };

        self.commanded_dipole = control.dipole;

        LoopReport {
            mode: self.mode,
            control,
            estimator,
            rate_estimate: rate,
            attitude_sigma: sigma,
            magnetometer_valid,
        }
    }

    fn update_mode(&mut self, rate: T, sigma: T) {
        let next = match self.mode {
            Mode::Detumble => {
                if rate < self.modes.detumble_exit_rate {
                    Some(Mode::Acquire)
                } else {
                    None
                }
            }
            Mode::Acquire => {
                if rate > self.modes.detumble_entry_rate {
                    Some(Mode::Detumble)
                } else if self.coarse_fix && sigma < self.modes.acquire_exit_sigma {
                    Some(Mode::Nominal)
                } else {
                    None
                }
            }
            Mode::Nominal => {
                if rate > self.modes.detumble_entry_rate {
                    Some(Mode::Detumble)
                } else {
                    None
                }
            }
        };

        match next {
            Some(m) => {
                self.dwell += 1;
                if self.dwell >= self.modes.dwell_cycles {
                    self.mode = m;
                    self.dwell = 0;
                    self.bdot.reset();
                }
            }
            None => self.dwell = 0,
        }
    }
}

impl<T: Real> Default for FlightComputer<T> {
    fn default() -> Self {
        Self::new()
    }
}
