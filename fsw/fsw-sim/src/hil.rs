//! The simulator half of the HIL link.
//!
//! Connects as a TCP client to the socket terminal Renode exposes for the
//! emulated UART, then serves queries: for each one, integrate the physics to
//! exactly the requested timestamp and reply with sensor readings.
//!
//! # Why this reuses `Scenario` rather than reimplementing it
//!
//! The whole claim of phase 2 is that phase 1's *scenarios* reproduce under
//! emulation. If the HIL path integrated the physics differently from the
//! native path, a divergence would be unattributable — the point of the
//! exercise is that the only difference between the two runs is which CPU
//! executes `fsw-core`. So this is a different **driver** for the same
//! integrator, not a second simulator.
//!
//! # Sub-stepping stays here
//!
//! One exchange per 100 ms control cycle, not per 10 ms physics step. The
//! simulator runs its own ten sub-steps, applying the commanded dipole only
//! during the interleave's driving phase and taking the magnetometer sample in
//! the sampling window — exactly what the native runner does. Ten times fewer
//! round trips for identical physics, which matters when a 72-hour campaign is
//! 2.6 million exchanges.

use crate::dynamics::{self, AttitudeState, VehicleModel};
use crate::orbit::Orbit;
use crate::scenario::{Sample, CONTROL_DT, PHYSICS_DT};
use crate::sensors::SensorSuite;
use fsw_core::attitude::Quat;
use fsw_core::control::TorquerInterleave;
use fsw_core::linalg::Vec3;
use fsw_proto::hil;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const SUBSTEPS: u32 = 10;

/// Physics state driven by HIL queries.
pub struct HilSimulator {
    pub orbit: Orbit,
    pub vehicle: VehicleModel,
    pub state: AttitudeState,
    pub sensors: SensorSuite,
    pub interleave: TorquerInterleave,
    pub f107: f64,
    pub ap: f64,
    pub q_cmd: Quat<f64>,
    /// Absolute time of the next expected query.
    pub t_ms: u64,
    /// Where the run began, for relative sample timestamps.
    pub start_t_ms: u64,
    /// Stop and set END_OF_RUN once the firmware's clock passes this.
    pub end_t_ms: u64,
    /// Truth plus the firmware's downlinked estimate, scored host-side.
    pub samples: Vec<Sample>,
    pub sample_every: u32,
    /// Housekeeping telemetry, as reported by the firmware.
    pub worst_cycle_cycles: u32,
    pub deadline_misses: u32,
    pub stack_high_water: u32,
    cycle: u64,
}

impl HilSimulator {
    pub fn new(initial_rate: Vec3<f64>, seed: u64, offset_s: f64, duration_s: f64) -> Self {
        let orbit = Orbit::flock_4g15();
        let t_ms = orbit.epoch_ms() + (offset_s * 1000.0) as u64;
        Self {
            orbit,
            vehicle: VehicleModel::default(),
            state: AttitudeState {
                q: Quat::from_axis_angle(Vec3::new(0.3, -0.6, 0.74), 1.0),
                omega: initial_rate,
                wheel_momentum: Vec3::zero(),
            },
            sensors: SensorSuite::new(seed),
            interleave: TorquerInterleave::default(),
            f107: 140.0,
            ap: 9.0,
            q_cmd: Quat::identity(),
            t_ms,
            start_t_ms: t_ms,
            end_t_ms: t_ms + (duration_s * 1000.0) as u64,
            samples: Vec::new(),
            sample_every: 10,
            worst_cycle_cycles: 0,
            deadline_misses: 0,
            stack_high_water: 0,
            cycle: 0,
        }
    }

    /// Serve one query. Returns the reply to send back.
    ///
    /// The query's `t_ms` is authoritative: the firmware owns the clock and
    /// this integrates to whatever it says. A mismatch against the simulator's
    /// own expectation is a broken lockstep and is reported rather than
    /// papered over, because silently integrating to a different instant than
    /// the firmware believes is the one failure this design exists to prevent.
    pub fn serve(&mut self, q: &hil::Query) -> Result<hil::Reply, String> {
        // Time handshake: answer with the mission time and integrate nothing.
        // The firmware cannot know where in the orbit the scenario starts.
        if q.flags & hil::FLAG_TIME_REQUEST != 0 {
            return Ok(hil::Reply {
                t_ms: self.t_ms,
                ..Default::default()
            });
        }
        if q.t_ms != self.t_ms {
            return Err(format!(
                "lockstep broken: firmware asked for t={} but the simulator is at t={}",
                q.t_ms, self.t_ms
            ));
        }

        let Some(orbit_state) = self.orbit.state_at(self.t_ms) else {
            return Err("SGP4 refused the epoch".into());
        };

        let commanded_dipole = Vec3::new(q.dipole[0], q.dipole[1], q.dipole[2]);
        let wheel_torque = Vec3::new(q.wheel_torque[0], q.wheel_torque[1], q.wheel_torque[2]);

        // Sensors the firmware reads at the top of its cycle, sampled before
        // this cycle's physics runs.
        let env =
            dynamics::sample_environment(&self.state, &orbit_state, self.t_ms, self.f107, self.ap);
        let gyro = self.sensors.read_gyro(self.state.omega, CONTROL_DT);
        let sun_body_true = self.state.q.rotate_inv(env.sun_teme);
        let sun_body = self.sensors.read_sun_sensor(sun_body_true, env.eclipsed);

        // ---- physics, ten sub-steps, interleave live ----------------------
        let mut mag_sample: Option<Vec3<f64>> = None;
        for sub in 0..SUBSTEPS {
            let sub_t_ms = self.t_ms + (sub as u64 * (PHYSICS_DT * 1000.0) as u64);
            let driving =
                self.interleave.phase(sub_t_ms) == fsw_core::control::TorquerPhase::Driving;
            let dipole = if driving {
                commanded_dipole
            } else {
                Vec3::zero()
            };

            let env_sub = dynamics::sample_environment(
                &self.state,
                &orbit_state,
                sub_t_ms,
                self.f107,
                self.ap,
            );
            let magnetic_torque = dipole.cross(env_sub.b_body);
            let disturbances = self
                .vehicle
                .disturbances(&self.state, &orbit_state, &env_sub);

            let applied = limit_by_momentum(wheel_torque, self.state.wheel_momentum, 0.02);
            self.state = dynamics::integrate(
                &self.state,
                &self.vehicle.mass,
                disturbances.total() + magnetic_torque,
                applied,
                PHYSICS_DT,
            );
            self.sensors.advance_bias(PHYSICS_DT);

            let measured = self.sensors.read_magnetometer(env_sub.b_body, dipole);
            if self.interleave.magnetometer_valid(sub_t_ms) {
                mag_sample = Some(measured);
            }
        }

        // ---- score against truth ------------------------------------------
        // The firmware downlinks its own estimate in the query, so the
        // emulated run is scored exactly like the native one: same truth, same
        // comparison, same `Sample` type.
        let q_est = Quat::new(q.q_est[0], q.q_est[1], q.q_est[2], q.q_est[3]);
        self.worst_cycle_cycles = self.worst_cycle_cycles.max(q.worst_cycle_cycles);
        self.deadline_misses = self.deadline_misses.max(q.deadline_misses);
        self.stack_high_water = self.stack_high_water.max(q.stack_high_water);

        if self.cycle % self.sample_every as u64 == 0 {
            self.samples.push(Sample {
                t_s: (self.t_ms - self.start_t_ms) as f64 / 1000.0,
                mode: mode_from_code(q.mode),
                q_true: self.state.q,
                // Zero, not identity, before the firmware has an estimate at
                // all: a zero quaternion is not a rotation, so it cannot be
                // mistaken for one. It travels alongside the NaN error below,
                // and both mean the same thing.
                q_est: if q_est.norm() > 0.5 {
                    q_est.normalized()
                } else {
                    Quat::new(0.0, 0.0, 0.0, 0.0)
                },
                q_cmd: self.q_cmd,
                omega_true: self.state.omega,
                rate_true: self.state.omega.norm(),
                pointing_error_rad: self.state.q.angle_to(self.q_cmd),
                estimator_error_rad: if q_est.norm() > 0.5 {
                    q_est.normalized().angle_to(self.state.q)
                } else {
                    // Before the firmware has an estimate at all.
                    f64::NAN
                },
                attitude_sigma_rad: q.attitude_sigma,
                // The firmware does not downlink its bias estimate; not needed
                // for any phase 2 acceptance criterion.
                bias_error_rad_s: f64::NAN,
                wheel_momentum_fraction: self.state.wheel_momentum.abs().x.max(
                    self.state
                        .wheel_momentum
                        .abs()
                        .y
                        .max(self.state.wheel_momentum.abs().z),
                ) / 0.02,
                eclipsed: env.eclipsed,
                magnetometer_valid: mag_sample.is_some(),
                area_m2: self.vehicle.current_area(&self.state, &env),
                // The HIL transport injects no faults: what is under test here
                // is the real firmware binary over the real link, and adding a
                // second variable would make a divergence unattributable.
                // Fault injection is a native-scenario feature.
                fault: None,
                // Not carried in the telemetry frame, so the host cannot
                // report it for an emulated run without inventing it.
                reacquisitions: 0,
            });
        }
        self.cycle += 1;

        let reply_t = self.t_ms;
        self.t_ms += (CONTROL_DT * 1000.0) as u64;

        let mut flags = 0u8;
        if sun_body.is_some() {
            flags |= hil::FLAG_SUN_VALID;
        }
        if mag_sample.is_some() {
            flags |= hil::FLAG_MAG_VALID;
        }
        if env.eclipsed {
            flags |= hil::FLAG_ECLIPSE;
        }
        if self.t_ms >= self.end_t_ms {
            flags |= hil::FLAG_END_OF_RUN;
        }

        Ok(hil::Reply {
            t_ms: reply_t,
            gyro: [gyro.x, gyro.y, gyro.z],
            mag_body: mag_sample.map(|m| [m.x, m.y, m.z]).unwrap_or([0.0; 3]),
            sun_body: sun_body.map(|s| [s.x, s.y, s.z]).unwrap_or([0.0; 3]),
            flags,
        })
    }

    pub fn finished(&self) -> bool {
        self.t_ms >= self.end_t_ms
    }
}

fn mode_from_code(c: u8) -> fsw_core::modes::Mode {
    match c {
        0 => fsw_core::modes::Mode::Detumble,
        1 => fsw_core::modes::Mode::Acquire,
        _ => fsw_core::modes::Mode::Nominal,
    }
}

fn limit_by_momentum(torque: Vec3<f64>, momentum: Vec3<f64>, max_h: f64) -> Vec3<f64> {
    let mut out = torque;
    for i in 0..3 {
        let h = momentum[i];
        let t = out[i];
        if (h <= -max_h && t > 0.0) || (h >= max_h && t < 0.0) {
            out[i] = 0.0;
        }
    }
    out
}

/// Connect to Renode's socket terminal and serve until the run ends.
///
/// Retries the connection: Renode has to have created the terminal and started
/// the machine before anything can attach, and racing that is the most common
/// way this harness fails for a reason unrelated to the software under test.
pub fn serve_over_tcp(
    sim: &mut HilSimulator,
    addr: &str,
    connect_timeout: Duration,
) -> Result<HilOutcome, String> {
    let deadline = std::time::Instant::now() + connect_timeout;
    let mut query_buf = [0u8; hil::QUERY_BYTES];
    let mut reply_buf = [0u8; hil::REPLY_BYTES];

    // Attaching to the emulator is racy in two distinct ways, and both have to
    // be absorbed here rather than by sleeping and hoping.
    //
    // The port is not listening until Renode has parsed its script, which takes
    // seconds — that gives a refused connection. And a connection accepted
    // while Renode is still wiring the terminal to the UART gets reset the
    // moment it is. So it is not enough to retry the *connect*: the first read
    // has to succeed too, and a reset during it means try the whole thing
    // again.
    // Re-attaching is deliberately slow. Renode's terminal accepts one client,
    // and a rapid connect/abandon cycle leaves it not listening at all — so
    // hammering the port turns a transient race into a permanent failure.
    let mut attach_attempts = 0;
    let mut stream = loop {
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "gave up attaching to {addr} after {attach_attempts} attempts"
            ));
        }
        let Ok(s) = TcpStream::connect(addr) else {
            std::thread::sleep(Duration::from_millis(200));
            continue;
        };
        attach_attempts += 1;
        if s.set_nodelay(true).is_err() {
            continue;
        }
        // Without Nagle disabled every 124-byte query would sit in a kernel
        // buffer waiting for more data that never comes, and each exchange
        // would pay a delayed-ACK penalty of tens of milliseconds.
        if s.set_read_timeout(Some(Duration::from_secs(120))).is_err() {
            continue;
        }
        let mut probe = s;
        match probe.read_exact(&mut query_buf) {
            Ok(()) => break probe,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::ConnectionReset
                        | std::io::ErrorKind::ConnectionAborted
                        | std::io::ErrorKind::UnexpectedEof
                ) =>
            {
                std::thread::sleep(Duration::from_millis(1000));
            }
            Err(e) => return Err(format!("first read from {addr} failed: {e}")),
        }
    };

    // The loop below re-reads at the top, so the query already in the buffer
    // has to be served before entering it.
    let mut exchanges: u64 = 0;
    {
        let q = hil::Query::decode(&query_buf)
            .map_err(|e| format!("bad first query: {}", e.reason()))?;
        let reply = sim.serve(&q)?;
        reply
            .encode(&mut reply_buf)
            .map_err(|e| format!("cannot encode reply: {}", e.reason()))?;
        stream
            .write_all(&reply_buf)
            .map_err(|e| format!("write failed: {e}"))?;
        exchanges += 1;
        if reply.end_of_run() {
            return Ok(HilOutcome {
                exchanges,
                ended_cleanly: true,
                note: "scenario complete".into(),
            });
        }
    }

    loop {
        match stream.read_exact(&mut query_buf) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Ok(HilOutcome {
                    exchanges,
                    ended_cleanly: sim.finished(),
                    note: "firmware closed the link".into(),
                });
            }
            Err(e) => return Err(format!("read failed after {exchanges} exchanges: {e}")),
        }

        let q = hil::Query::decode(&query_buf)
            .map_err(|e| format!("bad query at exchange {exchanges}: {}", e.reason()))?;
        let reply = sim.serve(&q)?;
        reply
            .encode(&mut reply_buf)
            .map_err(|e| format!("cannot encode reply: {}", e.reason()))?;
        stream
            .write_all(&reply_buf)
            .map_err(|e| format!("write failed: {e}"))?;
        exchanges += 1;

        if reply.end_of_run() {
            return Ok(HilOutcome {
                exchanges,
                ended_cleanly: true,
                note: "scenario complete".into(),
            });
        }
    }
}

#[derive(Debug)]
pub struct HilOutcome {
    pub exchanges: u64,
    pub ended_cleanly: bool,
    pub note: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The simulator half must work without an emulator at all. If the loop
    /// only closes over TCP, every failure looks like a networking problem.
    #[test]
    fn serves_queries_in_process_without_any_transport() {
        let mut sim = HilSimulator::new(Vec3::new(0.01, -0.005, 0.002), 4242, 1000.0, 30.0);
        let mut t = sim.t_ms;
        let mut served = 0;
        loop {
            let q = hil::Query {
                t_ms: t,
                q_est: [1.0, 0.0, 0.0, 0.0],
                ..Default::default()
            };
            let r = sim.serve(&q).expect("serves");
            assert_eq!(r.t_ms, t, "reply must echo the query's timestamp");
            served += 1;
            if r.end_of_run() {
                break;
            }
            t += 100;
            assert!(served < 1000, "run did not terminate");
        }
        assert_eq!(served, 300, "30 s at 10 Hz is 300 exchanges");
    }

    #[test]
    fn a_query_from_the_wrong_instant_is_refused() {
        let mut sim = HilSimulator::new(Vec3::zero(), 1, 1000.0, 10.0);
        let wrong = hil::Query {
            t_ms: sim.t_ms + 12_345,
            ..Default::default()
        };
        let err = sim.serve(&wrong).expect_err("must refuse");
        assert!(err.contains("lockstep"), "{err}");
    }

    /// The magnetometer flag must reflect the interleave, or the firmware
    /// would trust a sample taken while the torquers were live.
    #[test]
    fn magnetometer_validity_follows_the_interleave() {
        let mut sim = HilSimulator::new(Vec3::zero(), 7, 1000.0, 5.0);
        let q = hil::Query {
            t_ms: sim.t_ms,
            dipole: [0.2, 0.0, 0.0],
            ..Default::default()
        };
        let r = sim.serve(&q).expect("serves");
        assert!(
            r.mag_valid(),
            "a full cycle always contains one sampling window"
        );
    }
}
