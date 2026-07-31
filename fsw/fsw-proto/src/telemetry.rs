//! `DRGT` -- the campaign telemetry downlink.
//!
//! Wire layout, v1. 32-byte header, 16 bytes per sample, 4-byte trailing CRC:
//!
//! ```text
//!   off  sz  field            notes
//!     0   4  magic            b"DRGT"
//!     4   2  format_version   u16, = 1
//!     6   2  header_bytes     u16, = 32
//!     8   4  satellite_id     u32
//!    12   4  plan_id          u32, plan being executed (0 = none)
//!    16   8  epoch_ms         u64, time of first sample
//!    24   2  sample_count     u16, <= MAX_SAMPLES
//!    26   1  status           u8,  vehicle-level status
//!    27   1  flags            u8
//!    28   4  reserved         u32
//!   -- sample_count x 16 bytes --
//!     0   4  t_s              u32, offset from epoch
//!     4   2  commanded_cm2    u16
//!     6   2  achieved_cm2     u16
//!     8   4  area_time_cm2_s  u32, cumulative INT(A dt), wraps mod 2^32
//!    12   1  segment_index    u8,  255 = not executing a segment
//!    13   1  status           u8,  per-sample status
//!    14   2  reserved         u16
//!   -- trailer --
//!     0   4  crc32            u32
//! ```
//!
//! # Why the cumulative integral
//!
//! Along-track displacement depends on the integral of achieved area over
//! time and on nothing else, so that is what gets reported rather than the
//! instantaneous area. The ground differences consecutive counters and
//! compares against the planned integral; past a threshold the campaign is
//! marked diverged and re-planned.
//!
//! The counter is `u32` and is **allowed to wrap**. That is not an oversight:
//! the ground only ever differences two counters, and wrapping subtraction is
//! correct across a rollover. A decoder that widens or saturates instead of
//! wrapping produces a wrong displacement exactly once per rollover, which is
//! the kind of bug that surfaces as an unexplained diverged campaign.
//!
//! # Why decoding borrows instead of collecting
//!
//! `MAX_SAMPLES` is 512, so a materialised `[TelemetrySample; 512]` would be
//! 8 KB -- 6% of this part's RAM, for a message flight software mostly
//! *writes* rather than reads. [`TelemetryFrame`] borrows the buffer and
//! iterates instead.

use crate::*;

/// One reported instant of campaign execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TelemetrySample {
    pub t_s: u32,
    pub commanded_cm2: u16,
    pub achieved_cm2: u16,
    /// Cumulative integral of achieved area, `cm^2 * s`, wrapping mod 2^32.
    pub area_time_cm2_s: u32,
    /// 255 means "not executing a segment".
    pub segment_index: u8,
    pub status: u8,
}

/// Sentinel for `segment_index` when no segment is being executed.
pub const SEGMENT_INDEX_NONE: u8 = 0xFF;

impl TelemetrySample {
    #[inline]
    pub fn commanded_m2(&self) -> f32 {
        cm2_to_m2(self.commanded_cm2)
    }

    #[inline]
    pub fn achieved_m2(&self) -> f32 {
        cm2_to_m2(self.achieved_cm2)
    }
}

/// The fixed part of a telemetry frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TelemetryHeader {
    pub satellite_id: u32,
    pub plan_id: u32,
    pub epoch_ms: u64,
    pub sample_count: u16,
    pub status: u8,
    pub flags: u8,
}

/// A validated telemetry frame, borrowing the buffer it was decoded from.
#[derive(Debug, Clone, Copy)]
pub struct TelemetryFrame<'a> {
    pub header: TelemetryHeader,
    body: &'a [u8],
}

impl<'a> TelemetryFrame<'a> {
    /// Decode and fully validate. Same check order as `contract.py`.
    pub fn decode(data: &'a [u8]) -> Result<Self> {
        if data.len() < TELEMETRY_HEADER_BYTES + CRC_BYTES {
            return Err(ContractError::LengthMismatch);
        }
        if read_magic(data)? != TELEMETRY_MAGIC {
            return Err(ContractError::BadMagic);
        }
        if read_u16(data, 4)? != FORMAT_VERSION {
            return Err(ContractError::UnsupportedVersion);
        }
        if read_u16(data, 6)? as usize != TELEMETRY_HEADER_BYTES {
            return Err(ContractError::HeaderBytesMismatch);
        }

        let sample_count = read_u16(data, 24)?;
        if sample_count as usize > MAX_SAMPLES {
            return Err(ContractError::SampleCountExceedsMax);
        }

        let expected =
            TELEMETRY_HEADER_BYTES + sample_count as usize * TELEMETRY_SAMPLE_BYTES + CRC_BYTES;
        if data.len() != expected {
            return Err(ContractError::LengthMismatch);
        }

        let got_crc = read_u32(data, expected - CRC_BYTES)?;
        if got_crc != crc32(&data[..expected - CRC_BYTES]) {
            return Err(ContractError::CrcMismatch);
        }

        let frame = Self {
            header: TelemetryHeader {
                satellite_id: read_u32(data, 8)?,
                plan_id: read_u32(data, 12)?,
                epoch_ms: read_u64(data, 16)?,
                sample_count,
                status: read_u8(data, 26)?,
                flags: read_u8(data, 27)?,
            },
            body: &data[TELEMETRY_HEADER_BYTES..expected - CRC_BYTES],
        };

        // Timestamps must strictly increase, or differencing the cumulative
        // counters is meaningless.
        let mut last: Option<u32> = None;
        for s in frame.samples() {
            let s = s?;
            if let Some(prev) = last {
                if s.t_s <= prev {
                    return Err(ContractError::TimestampsNotIncreasing);
                }
            }
            last = Some(s.t_s);
        }
        Ok(frame)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.header.sample_count as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn sample(&self, i: usize) -> Result<TelemetrySample> {
        if i >= self.len() {
            return Err(ContractError::LengthMismatch);
        }
        let off = i * TELEMETRY_SAMPLE_BYTES;
        Ok(TelemetrySample {
            t_s: read_u32(self.body, off)?,
            commanded_cm2: read_u16(self.body, off + 4)?,
            achieved_cm2: read_u16(self.body, off + 6)?,
            area_time_cm2_s: read_u32(self.body, off + 8)?,
            segment_index: read_u8(self.body, off + 12)?,
            status: read_u8(self.body, off + 13)?,
        })
    }

    pub fn samples(&self) -> impl Iterator<Item = Result<TelemetrySample>> + '_ {
        (0..self.len()).map(move |i| self.sample(i))
    }

    /// Achieved area-time across the reported span, in `cm^2 * s`.
    ///
    /// Wrapping subtraction, deliberately: the counter rolls over and the
    /// difference stays correct across the rollover.
    pub fn achieved_area_time_cm2_s(&self) -> Result<Option<u32>> {
        if self.len() < 2 {
            return Ok(None);
        }
        let first = self.sample(0)?;
        let last = self.sample(self.len() - 1)?;
        Ok(Some(
            last.area_time_cm2_s.wrapping_sub(first.area_time_cm2_s),
        ))
    }
}

/// Incremental telemetry encoder writing into a caller-supplied buffer.
///
/// Flight software builds frames a sample at a time as the campaign runs, so
/// there is never a moment where a full frame's worth of samples has to exist
/// in RAM twice.
pub struct TelemetryWriter<'a> {
    buf: &'a mut [u8],
    count: u16,
    last_t_s: Option<u32>,
}

impl<'a> TelemetryWriter<'a> {
    /// Start a frame. Fails if `buf` cannot hold even an empty one.
    pub fn new(
        buf: &'a mut [u8],
        satellite_id: u32,
        plan_id: u32,
        epoch_ms: u64,
        status: u8,
        flags: u8,
    ) -> Result<Self> {
        if buf.len() < TELEMETRY_HEADER_BYTES + CRC_BYTES {
            return Err(ContractError::BufferTooSmall);
        }
        buf[..TELEMETRY_HEADER_BYTES].fill(0);
        buf[0..4].copy_from_slice(&TELEMETRY_MAGIC);
        buf[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&(TELEMETRY_HEADER_BYTES as u16).to_le_bytes());
        buf[8..12].copy_from_slice(&satellite_id.to_le_bytes());
        buf[12..16].copy_from_slice(&plan_id.to_le_bytes());
        buf[16..24].copy_from_slice(&epoch_ms.to_le_bytes());
        // sample_count at 24..26 is written by `finish`.
        buf[26] = status;
        buf[27] = flags;
        Ok(Self {
            buf,
            count: 0,
            last_t_s: None,
        })
    }

    /// How many more samples will fit.
    pub fn capacity_remaining(&self) -> usize {
        let used =
            TELEMETRY_HEADER_BYTES + self.count as usize * TELEMETRY_SAMPLE_BYTES + CRC_BYTES;
        let by_buffer = self.buf.len().saturating_sub(used) / TELEMETRY_SAMPLE_BYTES;
        let by_contract = MAX_SAMPLES - self.count as usize;
        by_buffer.min(by_contract)
    }

    /// Append a sample. Rejects a non-increasing timestamp at the point of
    /// writing rather than producing a frame the ground would refuse.
    pub fn push(&mut self, s: &TelemetrySample) -> Result<()> {
        if self.count as usize >= MAX_SAMPLES {
            return Err(ContractError::SampleCountExceedsMax);
        }
        if let Some(prev) = self.last_t_s {
            if s.t_s <= prev {
                return Err(ContractError::TimestampsNotIncreasing);
            }
        }
        let off = TELEMETRY_HEADER_BYTES + self.count as usize * TELEMETRY_SAMPLE_BYTES;
        if self.buf.len() < off + TELEMETRY_SAMPLE_BYTES + CRC_BYTES {
            return Err(ContractError::BufferTooSmall);
        }
        self.buf[off..off + 4].copy_from_slice(&s.t_s.to_le_bytes());
        self.buf[off + 4..off + 6].copy_from_slice(&s.commanded_cm2.to_le_bytes());
        self.buf[off + 6..off + 8].copy_from_slice(&s.achieved_cm2.to_le_bytes());
        self.buf[off + 8..off + 12].copy_from_slice(&s.area_time_cm2_s.to_le_bytes());
        self.buf[off + 12] = s.segment_index;
        self.buf[off + 13] = s.status;
        self.buf[off + 14] = 0;
        self.buf[off + 15] = 0;
        self.count += 1;
        self.last_t_s = Some(s.t_s);
        Ok(())
    }

    /// Stamp the sample count and CRC, returning the finished frame.
    pub fn finish(self) -> &'a [u8] {
        let total =
            TELEMETRY_HEADER_BYTES + self.count as usize * TELEMETRY_SAMPLE_BYTES + CRC_BYTES;
        self.buf[24..26].copy_from_slice(&self.count.to_le_bytes());
        let crc = crc32(&self.buf[..total - CRC_BYTES]);
        self.buf[total - CRC_BYTES..total].copy_from_slice(&crc.to_le_bytes());
        &self.buf[..total]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_round_trips_through_the_decoder() {
        let mut buf = [0u8; 256];
        let mut w = TelemetryWriter::new(&mut buf, 62678, 1, 1_772_323_200_000, STATUS_NOMINAL, 0)
            .expect("header fits");
        for i in 0..4u32 {
            w.push(&TelemetrySample {
                t_s: i * 600,
                commanded_cm2: 1000,
                achieved_cm2: 990 + i as u16,
                area_time_cm2_s: i * 594_000,
                segment_index: 0,
                status: STATUS_NOMINAL,
            })
            .expect("fits");
        }
        let frame_bytes = w.finish();

        let frame = TelemetryFrame::decode(frame_bytes).expect("decodes");
        assert_eq!(frame.header.satellite_id, 62678);
        assert_eq!(frame.len(), 4);
        assert_eq!(frame.sample(2).expect("present").achieved_cm2, 992);
        assert_eq!(
            frame.achieved_area_time_cm2_s().expect("ok"),
            Some(3 * 594_000)
        );
    }

    #[test]
    fn empty_frame_is_legal() {
        let mut buf = [0u8; 64];
        let w = TelemetryWriter::new(&mut buf, 1, 0, 0, STATUS_NO_PLAN, 0).expect("fits");
        let bytes = w.finish();
        assert_eq!(bytes.len(), TELEMETRY_HEADER_BYTES + CRC_BYTES);
        let frame = TelemetryFrame::decode(bytes).expect("decodes");
        assert!(frame.is_empty());
        assert_eq!(frame.achieved_area_time_cm2_s().expect("ok"), None);
    }

    /// The property the divergence check depends on.
    #[test]
    fn cumulative_counter_difference_survives_wraparound() {
        let mut buf = [0u8; 128];
        let mut w = TelemetryWriter::new(&mut buf, 1, 1, 0, STATUS_NOMINAL, 0).expect("fits");
        w.push(&TelemetrySample {
            t_s: 0,
            area_time_cm2_s: 0xFFFF_FF00,
            ..Default::default()
        })
        .expect("fits");
        w.push(&TelemetrySample {
            t_s: 600,
            // Wrapped past 2^32.
            area_time_cm2_s: 0xFFFF_FF00u32.wrapping_add(600_000),
            ..Default::default()
        })
        .expect("fits");
        let bytes = w.finish();

        let frame = TelemetryFrame::decode(bytes).expect("decodes");
        assert_eq!(
            frame.achieved_area_time_cm2_s().expect("ok"),
            Some(600_000),
            "wrapping subtraction must survive the rollover"
        );
    }

    #[test]
    fn non_increasing_timestamps_are_refused_at_write_time() {
        let mut buf = [0u8; 128];
        let mut w = TelemetryWriter::new(&mut buf, 1, 1, 0, STATUS_NOMINAL, 0).expect("fits");
        w.push(&TelemetrySample {
            t_s: 100,
            ..Default::default()
        })
        .expect("fits");
        assert_eq!(
            w.push(&TelemetrySample {
                t_s: 100,
                ..Default::default()
            }),
            Err(ContractError::TimestampsNotIncreasing)
        );
    }

    #[test]
    fn a_full_buffer_is_reported_not_overrun() {
        // Room for the header, CRC and exactly two samples.
        let mut buf = [0u8; TELEMETRY_HEADER_BYTES + 2 * TELEMETRY_SAMPLE_BYTES + CRC_BYTES];
        let mut w = TelemetryWriter::new(&mut buf, 1, 1, 0, STATUS_NOMINAL, 0).expect("fits");
        assert_eq!(w.capacity_remaining(), 2);
        w.push(&TelemetrySample {
            t_s: 1,
            ..Default::default()
        })
        .expect("fits");
        w.push(&TelemetrySample {
            t_s: 2,
            ..Default::default()
        })
        .expect("fits");
        assert_eq!(w.capacity_remaining(), 0);
        assert_eq!(
            w.push(&TelemetrySample {
                t_s: 3,
                ..Default::default()
            }),
            Err(ContractError::BufferTooSmall)
        );
    }
}
