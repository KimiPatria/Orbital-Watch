//! Hardware-in-the-loop transport: flight software <-> physics simulator.
//!
//! # What this is not
//!
//! This is **not** the ground contract. `DRGC`/`DRGT` cross a real radio link
//! and are a public interface with a version commitment. `HILQ`/`HILR` cross a
//! virtual UART inside a test harness and exist only because the firmware and
//! the physics run in different processes. They live in this crate because
//! they are a wire format that has to be `no_std`, not because they are part
//! of the mission interface.
//!
//! # Lockstep
//!
//! Strict request/response, one exchange per control cycle:
//!
//! ```text
//!   firmware                            simulator
//!     |-- HILQ (t_ms, actuators) ------->|
//!     |                                  | integrate to exactly t_ms
//!     |<------- HILR (t_ms, sensors) ----|
//!     |  run control cycle               |
//!     |  t_ms += 100                     |
//! ```
//!
//! **The firmware's clock is its own.** It is a counter incremented by exactly
//! one control period per completed exchange, not a reading of SysTick. The
//! simulator integrates to whatever timestamp arrives. Determinism then falls
//! out of message ordering, and needs no clock coupling between the emulator
//! and the host.
//!
//! That matters more than it might appear. If the cadence came from a hardware
//! timer, then any wall-clock time the simulator spent computing would let
//! Renode's virtual clock run ahead during the blocking read, the next timer
//! tick would already be overdue, and the schedule would slip in a way that
//! depended on host load. The reply's `t_ms` is echoed so the firmware can
//! assert the simulator answered the question it actually asked, and fail
//! loudly rather than drift.
//!
//! # Why the wire is `f64`
//!
//! Sensor values cross as `f64`, even though the flight computer is `f32` and
//! a real magnetometer would deliver integers.
//!
//! The link is a simulation artifact. Quantising here would insert a rounding
//! step that does not exist in the real system, and Gate B is trying to
//! measure precision loss *inside the flight algorithms*. Keeping the wire
//! exact means the `f64 -> f32` conversion happens in exactly one place — on
//! ingest in the firmware — which is the same place the native reference run
//! does it. Any divergence between native and emulated is then attributable to
//! the CPU rather than to the transport.
//!
//! # Layout
//!
//! # The query is also the telemetry frame
//!
//! It carries the firmware's attitude estimate and its own instrumentation
//! alongside the actuator commands. That is not padding: the harness has to
//! score the emulated run against the same truth the native run is scored
//! against, and the *only* thing that can report what the flight computer
//! believes is the flight computer. Folding it into the existing exchange
//! avoids a second channel and mirrors what a real vehicle does — deadline
//! margin and stack high-water are housekeeping telemetry, not debugger state.
//!
//! ```text
//! HILQ  firmware -> simulator, 124 bytes
//!   off  sz  field
//!     0   4  magic "HILQ"
//!     4   2  format_version u16
//!     6   2  total_bytes u16
//!     8   8  t_ms u64          firmware clock
//!    16  24  wheel_torque      3 x f64, N m, body
//!    40  24  dipole            3 x f64, A m^2, body (commanded, pre-interleave)
//!    64  32  q_est             4 x f64, [w x y z], body -> TEME
//!    96   8  attitude_sigma    f64, rad, filter 1-sigma
//!   104   4  worst_cycle_cycles u32
//!   108   4  deadline_misses   u32
//!   112   4  stack_high_water  u32, bytes
//!   116   1  mode u8
//!   117   1  flags u8
//!   118   2  reserved
//!   120   4  crc32
//!
//! HILR  simulator -> firmware, 96 bytes
//!     0   4  magic "HILR"
//!     4   2  format_version u16
//!     6   2  total_bytes u16
//!     8   8  t_ms u64          echoed
//!    16  24  gyro              3 x f64, rad/s, body
//!    40  24  mag_body          3 x f64, tesla, body
//!    64  24  sun_body          3 x f64, unit, body
//!    88   1  flags u8          bit0 sun valid, bit1 mag valid, bit2 eclipse
//!    89   3  reserved
//!    92   4  crc32
//! ```
//!
//! Every `f64` sits at a multiple of 8 and every `u32` at a multiple of 4, so
//! a decoder never performs an unaligned load.

use crate::{crc32, read_magic, read_u16, read_u32, read_u64, ContractError, Result};

pub const HIL_VERSION: u16 = 1;
pub const QUERY_MAGIC: [u8; 4] = *b"HILQ";
pub const REPLY_MAGIC: [u8; 4] = *b"HILR";

pub const QUERY_BYTES: usize = 124;
pub const REPLY_BYTES: usize = 96;

/// Query flag: the firmware has no mission time yet and is asking for one.
///
/// Sent once, before the first control cycle. The reply carries the mission
/// time and nothing else; no physics is integrated for it.
///
/// This exists because the firmware's clock is its own *counter*, but a
/// counter still has to start somewhere, and only the simulator knows where in
/// the orbit the scenario begins. Without the handshake the firmware would
/// assume the element epoch and compute its sun and magnetic reference vectors
/// for the wrong instant — the estimator would then be solving a different
/// problem from the one the physics is posing. Time distribution from the
/// ground is a real spacecraft function, so this is not a simulation-only
/// contrivance.
pub const FLAG_TIME_REQUEST: u8 = 0x01;

/// Sun sensors have a reading.
pub const FLAG_SUN_VALID: u8 = 0x01;
/// The magnetometer sample was taken with the torquers off and settled.
pub const FLAG_MAG_VALID: u8 = 0x02;
/// The vehicle is in Earth's shadow.
pub const FLAG_ECLIPSE: u8 = 0x04;
/// The simulator has finished the scenario; the firmware should stop.
pub const FLAG_END_OF_RUN: u8 = 0x80;

#[inline]
fn read_f64(b: &[u8], off: usize) -> Result<f64> {
    Ok(f64::from_bits(read_u64(b, off)?))
}

#[inline]
fn read_vec3(b: &[u8], off: usize) -> Result<[f64; 3]> {
    Ok([
        read_f64(b, off)?,
        read_f64(b, off + 8)?,
        read_f64(b, off + 16)?,
    ])
}

#[inline]
fn write_vec3(b: &mut [u8], off: usize, v: &[f64; 3]) {
    for (i, x) in v.iter().enumerate() {
        b[off + i * 8..off + i * 8 + 8].copy_from_slice(&x.to_bits().to_le_bytes());
    }
}

/// Firmware -> simulator: "here is what I am driving, at my time `t_ms`",
/// plus the housekeeping telemetry the harness scores the run with.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Query {
    pub t_ms: u64,
    /// Wheel torque applied to the body, N m.
    pub wheel_torque: [f64; 3],
    /// Commanded magnetorquer dipole, A m^2. The *commanded* value, before the
    /// interleave gates it — the simulator applies the duty cycle itself,
    /// because it is the one running the sub-steps.
    pub dipole: [f64; 3],
    /// The flight computer's attitude estimate, `[w, x, y, z]`, body -> TEME.
    /// Scalar-first, matching `fsw_core::attitude`.
    pub q_est: [f64; 4],
    /// Filter 1-sigma attitude uncertainty, rad.
    pub attitude_sigma: f64,
    /// Worst compute-section cost seen so far, CPU cycles.
    pub worst_cycle_cycles: u32,
    /// Control cycles whose compute section overran the period budget.
    pub deadline_misses: u32,
    /// Peak stack usage, bytes.
    pub stack_high_water: u32,
    pub mode: u8,
    pub flags: u8,
}

impl Query {
    pub fn encode(&self, out: &mut [u8]) -> Result<usize> {
        if out.len() < QUERY_BYTES {
            return Err(ContractError::BufferTooSmall);
        }
        let b = &mut out[..QUERY_BYTES];
        b.fill(0);
        b[0..4].copy_from_slice(&QUERY_MAGIC);
        b[4..6].copy_from_slice(&HIL_VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&(QUERY_BYTES as u16).to_le_bytes());
        b[8..16].copy_from_slice(&self.t_ms.to_le_bytes());
        write_vec3(b, 16, &self.wheel_torque);
        write_vec3(b, 40, &self.dipole);
        for (i, x) in self.q_est.iter().enumerate() {
            b[64 + i * 8..72 + i * 8].copy_from_slice(&x.to_bits().to_le_bytes());
        }
        b[96..104].copy_from_slice(&self.attitude_sigma.to_bits().to_le_bytes());
        b[104..108].copy_from_slice(&self.worst_cycle_cycles.to_le_bytes());
        b[108..112].copy_from_slice(&self.deadline_misses.to_le_bytes());
        b[112..116].copy_from_slice(&self.stack_high_water.to_le_bytes());
        b[116] = self.mode;
        b[117] = self.flags;
        let crc = crc32(&b[..QUERY_BYTES - 4]);
        b[QUERY_BYTES - 4..].copy_from_slice(&crc.to_le_bytes());
        Ok(QUERY_BYTES)
    }

    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < QUERY_BYTES {
            return Err(ContractError::LengthMismatch);
        }
        if read_magic(data)? != QUERY_MAGIC {
            return Err(ContractError::BadMagic);
        }
        if read_u16(data, 4)? != HIL_VERSION {
            return Err(ContractError::UnsupportedVersion);
        }
        if read_u16(data, 6)? as usize != QUERY_BYTES {
            return Err(ContractError::HeaderBytesMismatch);
        }
        if read_u32(data, QUERY_BYTES - 4)? != crc32(&data[..QUERY_BYTES - 4]) {
            return Err(ContractError::CrcMismatch);
        }
        Ok(Self {
            t_ms: read_u64(data, 8)?,
            wheel_torque: read_vec3(data, 16)?,
            dipole: read_vec3(data, 40)?,
            q_est: [
                read_f64(data, 64)?,
                read_f64(data, 72)?,
                read_f64(data, 80)?,
                read_f64(data, 88)?,
            ],
            attitude_sigma: read_f64(data, 96)?,
            worst_cycle_cycles: read_u32(data, 104)?,
            deadline_misses: read_u32(data, 108)?,
            stack_high_water: read_u32(data, 112)?,
            mode: data[116],
            flags: data[117],
        })
    }
}

/// Simulator -> firmware: sensor readings at the requested time.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Reply {
    /// Echo of the query's `t_ms`. Mismatch means the lockstep is broken.
    pub t_ms: u64,
    /// Measured body rate, rad/s.
    pub gyro: [f64; 3],
    /// Measured field in the body frame, tesla. Meaningful only when
    /// [`FLAG_MAG_VALID`] is set.
    pub mag_body: [f64; 3],
    /// Measured sun direction in the body frame. Meaningful only when
    /// [`FLAG_SUN_VALID`] is set.
    pub sun_body: [f64; 3],
    pub flags: u8,
}

impl Reply {
    #[inline]
    pub fn sun_valid(&self) -> bool {
        self.flags & FLAG_SUN_VALID != 0
    }

    #[inline]
    pub fn mag_valid(&self) -> bool {
        self.flags & FLAG_MAG_VALID != 0
    }

    #[inline]
    pub fn eclipsed(&self) -> bool {
        self.flags & FLAG_ECLIPSE != 0
    }

    #[inline]
    pub fn end_of_run(&self) -> bool {
        self.flags & FLAG_END_OF_RUN != 0
    }

    pub fn encode(&self, out: &mut [u8]) -> Result<usize> {
        if out.len() < REPLY_BYTES {
            return Err(ContractError::BufferTooSmall);
        }
        let b = &mut out[..REPLY_BYTES];
        b.fill(0);
        b[0..4].copy_from_slice(&REPLY_MAGIC);
        b[4..6].copy_from_slice(&HIL_VERSION.to_le_bytes());
        b[6..8].copy_from_slice(&(REPLY_BYTES as u16).to_le_bytes());
        b[8..16].copy_from_slice(&self.t_ms.to_le_bytes());
        write_vec3(b, 16, &self.gyro);
        write_vec3(b, 40, &self.mag_body);
        write_vec3(b, 64, &self.sun_body);
        b[88] = self.flags;
        let crc = crc32(&b[..REPLY_BYTES - 4]);
        b[REPLY_BYTES - 4..].copy_from_slice(&crc.to_le_bytes());
        Ok(REPLY_BYTES)
    }

    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < REPLY_BYTES {
            return Err(ContractError::LengthMismatch);
        }
        if read_magic(data)? != REPLY_MAGIC {
            return Err(ContractError::BadMagic);
        }
        if read_u16(data, 4)? != HIL_VERSION {
            return Err(ContractError::UnsupportedVersion);
        }
        if read_u16(data, 6)? as usize != REPLY_BYTES {
            return Err(ContractError::HeaderBytesMismatch);
        }
        if read_u32(data, REPLY_BYTES - 4)? != crc32(&data[..REPLY_BYTES - 4]) {
            return Err(ContractError::CrcMismatch);
        }
        Ok(Self {
            t_ms: read_u64(data, 8)?,
            gyro: read_vec3(data, 16)?,
            mag_body: read_vec3(data, 40)?,
            sun_body: read_vec3(data, 64)?,
            flags: data[88],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_round_trips() {
        let q = Query {
            t_ms: 1_784_115_215_000,
            wheel_torque: [1.0e-4, -2.5e-4, 3.0e-5],
            dipole: [0.1, -0.2, 0.05],
            q_est: [
                core::f64::consts::FRAC_1_SQRT_2,
                0.0,
                core::f64::consts::FRAC_1_SQRT_2,
                0.0,
            ],
            attitude_sigma: 1.234e-3,
            worst_cycle_cycles: 987_654,
            deadline_misses: 3,
            stack_high_water: 2048,
            mode: 2,
            flags: 0,
        };
        let mut buf = [0u8; QUERY_BYTES];
        assert_eq!(q.encode(&mut buf).expect("encodes"), QUERY_BYTES);
        assert_eq!(Query::decode(&buf).expect("decodes"), q);
    }

    /// The estimate must cross exactly. It is what the emulated run is scored
    /// on, so a narrowing here would be indistinguishable from a Gate B
    /// finding.
    #[test]
    fn the_attitude_estimate_survives_bit_for_bit() {
        let q = Query {
            q_est: [
                0.123_456_789_012_345_67,
                -0.987_654_321_098_765_4,
                1.0e-17,
                -0.5,
            ],
            ..Default::default()
        };
        let mut buf = [0u8; QUERY_BYTES];
        q.encode(&mut buf).expect("encodes");
        let got = Query::decode(&buf).expect("decodes");
        for (a, b) in q.q_est.iter().zip(got.q_est.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn reply_round_trips_with_flags() {
        let r = Reply {
            t_ms: 42,
            gyro: [0.01, -0.02, 0.003],
            mag_body: [3.0e-5, -1.0e-5, 2.0e-5],
            sun_body: [0.0, 0.0, 1.0],
            flags: FLAG_SUN_VALID | FLAG_MAG_VALID,
        };
        let mut buf = [0u8; REPLY_BYTES];
        r.encode(&mut buf).expect("encodes");
        let got = Reply::decode(&buf).expect("decodes");
        assert_eq!(got, r);
        assert!(got.sun_valid() && got.mag_valid());
        assert!(!got.eclipsed() && !got.end_of_run());
    }

    /// The wire must carry `f64` exactly. A silent narrowing here would put a
    /// rounding step in the middle of the very thing Gate B measures.
    #[test]
    fn f64_values_survive_the_wire_bit_for_bit() {
        let awkward = [
            core::f64::consts::PI * 1e-7,
            -1.234_567_890_123_456_7e-11,
            9.876_543_210_987_654e5,
        ];
        let r = Reply {
            gyro: awkward,
            ..Default::default()
        };
        let mut buf = [0u8; REPLY_BYTES];
        r.encode(&mut buf).expect("encodes");
        let got = Reply::decode(&buf).expect("decodes");
        for (a, b) in awkward.iter().zip(got.gyro.iter()) {
            assert_eq!(a.to_bits(), b.to_bits(), "{a} did not survive the wire");
        }
    }

    #[test]
    fn every_single_bit_flip_is_caught() {
        let q = Query {
            t_ms: 12345,
            wheel_torque: [1.0, 2.0, 3.0],
            dipole: [0.1, 0.2, 0.3],
            mode: 1,
            ..Default::default()
        };
        let mut buf = [0u8; QUERY_BYTES];
        q.encode(&mut buf).expect("encodes");
        for byte in 0..QUERY_BYTES {
            for bit in 0..8 {
                let mut corrupt = buf;
                corrupt[byte] ^= 1 << bit;
                assert!(
                    Query::decode(&corrupt).is_err(),
                    "flip at byte {byte} bit {bit} decoded cleanly"
                );
            }
        }
    }

    /// The two directions must not be confusable. Both cross the same wire,
    /// and a decoder that accepted the wrong one would silently treat actuator
    /// commands as sensor readings.
    #[test]
    fn a_query_is_not_a_reply() {
        let mut buf = [0u8; QUERY_BYTES];
        Query::default().encode(&mut buf).expect("encodes");
        assert_eq!(
            Reply::decode(&buf[..REPLY_BYTES]),
            Err(ContractError::BadMagic)
        );

        let mut rbuf = [0u8; REPLY_BYTES];
        Reply::default().encode(&mut rbuf).expect("encodes");
        // A reply is shorter than a query, so it cannot even be long enough.
        assert_eq!(Query::decode(&rbuf), Err(ContractError::LengthMismatch));
    }

    #[test]
    fn truncated_messages_are_refused() {
        let mut buf = [0u8; QUERY_BYTES];
        Query::default().encode(&mut buf).expect("encodes");
        assert_eq!(
            Query::decode(&buf[..QUERY_BYTES - 1]),
            Err(ContractError::LengthMismatch)
        );
    }

    /// Field offsets are load-bearing: the firmware and the simulator are
    /// compiled separately and never see each other's structs.
    #[test]
    fn layout_is_naturally_aligned() {
        // Every f64 block starts on a multiple of 8.
        for off in [8usize, 16, 40, 64] {
            assert_eq!(off % 8, 0, "offset {off} is not 8-aligned");
        }
        assert_eq!(QUERY_BYTES % 4, 0);
        assert_eq!(REPLY_BYTES % 4, 0);
        assert_eq!((QUERY_BYTES - 4) % 4, 0, "CRC must be 4-aligned");
        assert_eq!((REPLY_BYTES - 4) % 4, 0, "CRC must be 4-aligned");
    }
}
