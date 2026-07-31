//! Drag-campaign command and telemetry contract, v1 -- flight side.
//!
//! # What this is
//!
//! A hand-written `no_std` mirror of `backend/app/campaign/contract.py`. The
//! ground segment plans a schedule of frontal areas and encodes it as `DRGC`;
//! the flight software decodes it, executes it, and reports back as `DRGT`.
//!
//! # Why it is hand-written
//!
//! Generating this from the Python (or the Python from this) would make the
//! two agree by construction, which sounds like the safe option and is
//! actually the opposite: it would move the risk from "the two implementations
//! disagree" -- detectable -- to "the shared generator is wrong" -- not.
//!
//! What makes two hand-written decoders safe is that they are checked against
//! the same evidence: the golden vectors in `backend/tests/vectors/`, which
//! both sides decode independently. See `tests/golden_vectors.rs`.
//!
//! # Design constraints this format was built around
//!
//! * **No allocator.** `MAX_SEGMENTS` bounds the segment array statically, so
//!   an uplink is decoded into `[UplinkSegment; 16]` and nothing is allocated.
//!   A message claiming more segments is *rejected*, never truncated.
//! * **Integers on the wire and in the struct.** Areas are unsigned
//!   centimetres squared. This crate keeps them that way rather than
//!   converting to `f32` at decode time -- exact integer comparison is what
//!   lets the golden vectors verify parity without a tolerance, and `u16`
//!   caps any area at 6.55 m^2 by construction.
//! * **Naturally aligned, little-endian.** Every field sits at a multiple of
//!   its own width.
//!
//! # Safety properties the decoder enforces
//!
//! * A malformed uplink cannot command a physically impossible area: the
//!   vehicle's own bounds ride in the header and every segment is checked
//!   against them.
//! * Replayed and stale plans are refused by the strictly-increasing
//!   `plan_id` rule ([`accepts_plan`]).
//! * A lost link cannot strand the vehicle in a high-drag attitude:
//!   `valid_until_s` is a deadman, past which flight software reverts to
//!   `safe_area_cm2` without being told.
//! * Cancellation is an ordinary plan with `segment_count == 0` and the
//!   CANCEL flag, so it goes through the same CRC and ordering checks. There
//!   is no unauthenticated stop path.

#![no_std]
#![forbid(unsafe_code)]

pub mod hil;
pub mod telemetry;
pub mod uplink;

pub use telemetry::{TelemetryFrame, TelemetryHeader, TelemetrySample, TelemetryWriter};
pub use uplink::{accepts_plan, UplinkPlan, UplinkSegment};

/// Wire format version. A decoder for v1 must refuse anything else rather
/// than guess at field offsets.
pub const FORMAT_VERSION: u16 = 1;

pub const UPLINK_MAGIC: [u8; 4] = *b"DRGC";
pub const TELEMETRY_MAGIC: [u8; 4] = *b"DRGT";

pub const UPLINK_HEADER_BYTES: usize = 48;
pub const UPLINK_SEGMENT_BYTES: usize = 12;
pub const TELEMETRY_HEADER_BYTES: usize = 32;
pub const TELEMETRY_SAMPLE_BYTES: usize = 16;
pub const CRC_BYTES: usize = 4;

/// Static bounds. Flight software sizes its arrays from these, so they are
/// part of the contract rather than tuning knobs.
pub const MAX_SEGMENTS: usize = 16;
pub const MAX_SAMPLES: usize = 512;
pub const MAX_CAMPAIGN_S: u32 = 14 * 86_400;
pub const MIN_SEGMENT_S: u32 = 60;

/// Largest uplink a conforming decoder must accept.
pub const MAX_UPLINK_BYTES: usize =
    UPLINK_HEADER_BYTES + MAX_SEGMENTS * UPLINK_SEGMENT_BYTES + CRC_BYTES;

// Segment modes.
pub const MODE_HOLD_AREA: u8 = 0;
pub const MODE_SAFE: u8 = 1;

// Uplink flags.
pub const FLAG_CANCEL: u8 = 0x01;

// Vehicle / sample status codes.
pub const STATUS_NOMINAL: u8 = 0;
pub const STATUS_ACQUIRING: u8 = 1;
pub const STATUS_DEGRADED: u8 = 2;
pub const STATUS_REVERTED: u8 = 3;
pub const STATUS_REJECTED: u8 = 4;
pub const STATUS_NO_PLAN: u8 = 5;

/// CRC-32/ISO-HDLC -- the zlib polynomial, matching Python's `zlib.crc32`.
const CRC32: crc::Crc<u32> = crc::Crc::<u32>::new(&crc::CRC_32_ISO_HDLC);

#[inline]
pub fn crc32(data: &[u8]) -> u32 {
    CRC32.checksum(data)
}

/// Everything a conforming decoder must refuse, and why.
///
/// The `reason` strings are part of the cross-language test contract: the
/// golden-vector manifest records the same identifiers, so the two
/// implementations are checked to reject the same message for the *same*
/// reason rather than merely to reject it. Two decoders that both refuse a
/// message for different reasons are still diverging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContractError {
    LengthMismatch,
    BadMagic,
    UnsupportedVersion,
    HeaderBytesMismatch,
    SegmentCountExceedsMax,
    CrcMismatch,
    SatelliteIdOutOfRange,
    PlanIdOutOfRange,
    SafeAreaOutsideBounds,
    AreaMinAboveMax,
    ValidityWindowEmpty,
    ValidityWindowTooLong,
    CancelCarriesSegments,
    SegmentShorterThanMinimum,
    SegmentsOverlap,
    SegmentPastValidity,
    AreaOutsideVehicleBounds,
    UnknownMode,
    TimestampsNotIncreasing,
    SampleCountExceedsMax,
    /// A time field would overflow `u32`. Python's integers are unbounded, so
    /// this case exists only on the flight side -- which makes it exactly the
    /// kind of divergence the golden vectors cannot catch, and why the
    /// arithmetic here is checked rather than wrapping.
    TimeOverflow,
    BufferTooSmall,
}

impl ContractError {
    /// Stable identifier, matching the `reason` field in the golden-vector
    /// manifest.
    pub const fn reason(self) -> &'static str {
        match self {
            Self::LengthMismatch => "length_mismatch",
            Self::BadMagic => "bad_magic",
            Self::UnsupportedVersion => "unsupported_version",
            Self::HeaderBytesMismatch => "header_bytes_mismatch",
            Self::SegmentCountExceedsMax => "segment_count_exceeds_max",
            Self::CrcMismatch => "crc_mismatch",
            Self::SatelliteIdOutOfRange => "satellite_id_out_of_range",
            Self::PlanIdOutOfRange => "plan_id_out_of_range",
            Self::SafeAreaOutsideBounds => "safe_area_outside_bounds",
            Self::AreaMinAboveMax => "area_min_above_max",
            Self::ValidityWindowEmpty => "validity_window_empty",
            Self::ValidityWindowTooLong => "validity_window_too_long",
            Self::CancelCarriesSegments => "cancel_carries_segments",
            Self::SegmentShorterThanMinimum => "segment_shorter_than_minimum",
            Self::SegmentsOverlap => "segments_overlap",
            Self::SegmentPastValidity => "segment_past_validity",
            Self::AreaOutsideVehicleBounds => "area_outside_vehicle_bounds",
            Self::UnknownMode => "unknown_mode",
            Self::TimestampsNotIncreasing => "timestamps_not_increasing",
            Self::SampleCountExceedsMax => "sample_count_exceeds_max",
            Self::TimeOverflow => "time_overflow",
            Self::BufferTooSmall => "buffer_too_small",
        }
    }
}

pub type Result<T> = core::result::Result<T, ContractError>;

// ------------------------------------------------------- byte accessors ---
//
// Total, panic-free readers. Every one returns `LengthMismatch` rather than
// indexing, because a panic on the control path resets the flight computer
// into safe mode and a malformed uplink must never be able to cause that.

#[inline]
pub(crate) fn read_u8(b: &[u8], off: usize) -> Result<u8> {
    b.get(off).copied().ok_or(ContractError::LengthMismatch)
}

#[inline]
pub(crate) fn read_u16(b: &[u8], off: usize) -> Result<u16> {
    let s = b.get(off..off + 2).ok_or(ContractError::LengthMismatch)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
pub(crate) fn read_u32(b: &[u8], off: usize) -> Result<u32> {
    let s = b.get(off..off + 4).ok_or(ContractError::LengthMismatch)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

#[inline]
pub(crate) fn read_u64(b: &[u8], off: usize) -> Result<u64> {
    let s = b.get(off..off + 8).ok_or(ContractError::LengthMismatch)?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[inline]
pub(crate) fn read_magic(b: &[u8]) -> Result<[u8; 4]> {
    let s = b.get(0..4).ok_or(ContractError::LengthMismatch)?;
    Ok([s[0], s[1], s[2], s[3]])
}

/// Convert centimetres squared to m^2. Only for display and for the physics
/// layer -- never for comparisons against the wire, which stay in integers.
#[inline]
pub fn cm2_to_m2(cm2: u16) -> f32 {
    cm2 as f32 / 10_000.0
}

/// Convert m^2 to centimetres squared, saturating at the `u16` ceiling.
///
/// Saturating rather than wrapping: an area that overflows should clamp to
/// the largest representable value, where the vehicle's own bounds check will
/// then refuse it, not wrap around to a small one that looks legal.
#[inline]
pub fn m2_to_cm2(m2: f32) -> u16 {
    let scaled = m2 * 10_000.0;
    if scaled.is_nan() || scaled <= 0.0 {
        // NaN maps to zero rather than propagating: an area is a physical
        // quantity and the vehicle's bounds check will refuse zero anyway,
        // whereas a NaN on the wire would be undetectable downstream.
        0
    } else if scaled >= u16::MAX as f32 {
        // Also catches positive infinity.
        u16::MAX
    } else {
        // `+ 0.5` then truncate: round-half-up, matching Python's round() on
        // the values this contract carries (all non-negative).
        (scaled + 0.5) as u16
    }
}
