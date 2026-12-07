//! `DRGC` -- the drag-area schedule uplink.
//!
//! Wire layout, v1. 48-byte header, 12 bytes per segment, 4-byte trailing CRC:
//!
//! ```text
//!   off  sz  field            notes
//!     0   4  magic            b"DRGC"
//!     4   2  format_version   u16, = 1
//!     6   2  header_bytes     u16, = 48
//!     8   4  satellite_id     u32, NORAD catalogue number
//!    12   4  plan_id          u32, strictly increasing per satellite
//!    16   4  supersedes       u32, plan_id replaced (0 = none)
//!    20   8  epoch_ms         u64, plan t0, ms since Unix epoch (UTC)
//!    28   4  valid_from_s     u32, offset from epoch: command takes effect
//!    32   4  valid_until_s    u32, offset from epoch: deadman expiry
//!    36   2  area_min_cm2     u16, vehicle commandable lower bound
//!    38   2  area_max_cm2     u16, vehicle commandable upper bound
//!    40   2  safe_area_cm2    u16, revert target on expiry or fault
//!    42   1  segment_count    u8,  <= MAX_SEGMENTS
//!    43   1  flags            u8,  bit0 CANCEL
//!    44   4  reserved         u32, zero
//!   -- segment_count x 12 bytes --
//!     0   4  start_s          u32, offset from epoch
//!     4   4  duration_s       u32
//!     8   2  area_cm2         u16
//!    10   1  mode             u8,  0 HOLD_AREA, 1 SAFE
//!    11   1  reserved         u8
//!   -- trailer --
//!     0   4  crc32            u32, over every preceding byte
//! ```

use crate::*;

/// One held attitude: a constant commanded frontal area over a window.
///
/// Areas stay in centimetres squared, exactly as they arrived. Converting to
/// `f32` at decode time would make the golden-vector comparison approximate
/// for no benefit -- the physics layer converts when it needs metres.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct UplinkSegment {
    pub start_s: u32,
    pub duration_s: u32,
    pub area_cm2: u16,
    pub mode: u8,
}

impl UplinkSegment {
    /// End of the segment, checked. `start + duration` can overflow `u32`;
    /// Python's unbounded integers cannot express that failure, so this is a
    /// case the golden vectors will never exercise and the flight decoder has
    /// to get right on its own.
    #[inline]
    pub fn end_s(&self) -> Result<u32> {
        self.start_s
            .checked_add(self.duration_s)
            .ok_or(ContractError::TimeOverflow)
    }

    #[inline]
    pub fn area_m2(&self) -> f32 {
        cm2_to_m2(self.area_cm2)
    }

    /// This segment's contribution to the planned area-time integral, in
    /// `cm^2 * s`. Displacement depends on this integral and nothing else.
    #[inline]
    pub fn area_time_cm2_s(&self) -> u64 {
        self.area_cm2 as u64 * self.duration_s as u64
    }
}

/// A decoded drag-area schedule addressed to one satellite.
///
/// `segments` is a fixed array with `segment_count` live entries, so decoding
/// allocates nothing. 16 x 12 bytes is 192 bytes of the RAM budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UplinkPlan {
    pub satellite_id: u32,
    pub plan_id: u32,
    pub supersedes: u32,
    pub epoch_ms: u64,
    pub valid_from_s: u32,
    pub valid_until_s: u32,
    pub area_min_cm2: u16,
    pub area_max_cm2: u16,
    pub safe_area_cm2: u16,
    pub flags: u8,
    segment_count: u8,
    segments: [UplinkSegment; MAX_SEGMENTS],
}

impl Default for UplinkPlan {
    fn default() -> Self {
        Self {
            satellite_id: 0,
            plan_id: 0,
            supersedes: 0,
            epoch_ms: 0,
            valid_from_s: 0,
            valid_until_s: 0,
            area_min_cm2: 0,
            area_max_cm2: 0,
            safe_area_cm2: 0,
            flags: 0,
            segment_count: 0,
            segments: [UplinkSegment {
                start_s: 0,
                duration_s: 0,
                area_cm2: 0,
                mode: MODE_HOLD_AREA,
            }; MAX_SEGMENTS],
        }
    }
}

impl UplinkPlan {
    #[inline]
    pub fn segments(&self) -> &[UplinkSegment] {
        &self.segments[..self.segment_count as usize]
    }

    #[inline]
    pub fn segment_count(&self) -> usize {
        self.segment_count as usize
    }

    #[inline]
    pub fn is_cancel(&self) -> bool {
        self.flags & FLAG_CANCEL != 0
    }

    /// Integral of commanded area over the campaign, `cm^2 * s`.
    ///
    /// This, and only this, determines the achieved along-track displacement,
    /// which is why telemetry reports the same integral rather than the
    /// instantaneous area.
    pub fn planned_area_time_cm2_s(&self) -> u64 {
        let mut total = 0u64;
        for seg in self.segments() {
            total = total.saturating_add(seg.area_time_cm2_s());
        }
        total
    }

    /// The segment live at `t_s` (offset from epoch), if any.
    pub fn segment_at(&self, t_s: u32) -> Option<(usize, &UplinkSegment)> {
        for (i, seg) in self.segments().iter().enumerate() {
            let end = seg.start_s.saturating_add(seg.duration_s);
            if t_s >= seg.start_s && t_s < end {
                return Some((i, seg));
            }
        }
        None
    }

    /// Has the deadman expired?
    ///
    /// Past `valid_until_s` the vehicle reverts to its safe area without
    /// being told, so a campaign that is never cancelled expires safely on
    /// its own.
    #[inline]
    pub fn is_expired(&self, t_s: u32) -> bool {
        t_s >= self.valid_until_s
    }

    /// Every rule the ground-side encoder also enforces, in the same order.
    pub fn validate(&self) -> Result<()> {
        if self.satellite_id == 0 {
            return Err(ContractError::SatelliteIdOutOfRange);
        }
        if self.plan_id == 0 {
            return Err(ContractError::PlanIdOutOfRange);
        }
        if self.segment_count as usize > MAX_SEGMENTS {
            return Err(ContractError::SegmentCountExceedsMax);
        }
        if !(self.area_min_cm2 <= self.safe_area_cm2 && self.safe_area_cm2 <= self.area_max_cm2) {
            return Err(ContractError::SafeAreaOutsideBounds);
        }
        if self.area_min_cm2 > self.area_max_cm2 {
            return Err(ContractError::AreaMinAboveMax);
        }
        if self.valid_until_s <= self.valid_from_s {
            return Err(ContractError::ValidityWindowEmpty);
        }
        if self.valid_until_s - self.valid_from_s > MAX_CAMPAIGN_S {
            return Err(ContractError::ValidityWindowTooLong);
        }
        if self.is_cancel() && self.segment_count > 0 {
            return Err(ContractError::CancelCarriesSegments);
        }

        let mut cursor = self.valid_from_s;
        for seg in self.segments() {
            if seg.duration_s < MIN_SEGMENT_S {
                return Err(ContractError::SegmentShorterThanMinimum);
            }
            if seg.start_s < cursor {
                return Err(ContractError::SegmentsOverlap);
            }
            let end = seg.end_s()?;
            if end > self.valid_until_s {
                return Err(ContractError::SegmentPastValidity);
            }
            // The bound that matters: a corrupted or hostile area value can
            // never command an attitude the vehicle cannot physically hold.
            if seg.area_cm2 < self.area_min_cm2 || seg.area_cm2 > self.area_max_cm2 {
                return Err(ContractError::AreaOutsideVehicleBounds);
            }
            if seg.mode != MODE_HOLD_AREA && seg.mode != MODE_SAFE {
                return Err(ContractError::UnknownMode);
            }
            cursor = end;
        }
        Ok(())
    }

    /// Decode and fully validate an uplink message.
    ///
    /// The check order mirrors `contract.py::decode_uplink` exactly, and the
    /// order is load-bearing: `header_bytes` is verified *before* any field
    /// past the header is read, so a longer future header is refused rather
    /// than read at v1 offsets.
    pub fn decode(data: &[u8]) -> Result<Self> {
        if data.len() < UPLINK_HEADER_BYTES + CRC_BYTES {
            return Err(ContractError::LengthMismatch);
        }
        if read_magic(data)? != UPLINK_MAGIC {
            return Err(ContractError::BadMagic);
        }
        if read_u16(data, 4)? != FORMAT_VERSION {
            return Err(ContractError::UnsupportedVersion);
        }
        if read_u16(data, 6)? as usize != UPLINK_HEADER_BYTES {
            return Err(ContractError::HeaderBytesMismatch);
        }

        let segment_count = read_u8(data, 42)?;
        if segment_count as usize > MAX_SEGMENTS {
            return Err(ContractError::SegmentCountExceedsMax);
        }

        let expected =
            UPLINK_HEADER_BYTES + segment_count as usize * UPLINK_SEGMENT_BYTES + CRC_BYTES;
        if data.len() != expected {
            return Err(ContractError::LengthMismatch);
        }

        let body = &data[..expected - CRC_BYTES];
        let got_crc = read_u32(data, expected - CRC_BYTES)?;
        if got_crc != crc32(body) {
            return Err(ContractError::CrcMismatch);
        }

        let mut plan = Self {
            satellite_id: read_u32(data, 8)?,
            plan_id: read_u32(data, 12)?,
            supersedes: read_u32(data, 16)?,
            epoch_ms: read_u64(data, 20)?,
            valid_from_s: read_u32(data, 28)?,
            valid_until_s: read_u32(data, 32)?,
            area_min_cm2: read_u16(data, 36)?,
            area_max_cm2: read_u16(data, 38)?,
            safe_area_cm2: read_u16(data, 40)?,
            flags: read_u8(data, 43)?,
            segment_count,
            ..Default::default()
        };

        // segment_count <= MAX_SEGMENTS was checked above, so take() visits
        // exactly the decoded segments.
        for (i, seg) in plan
            .segments
            .iter_mut()
            .take(segment_count as usize)
            .enumerate()
        {
            let off = UPLINK_HEADER_BYTES + i * UPLINK_SEGMENT_BYTES;
            *seg = UplinkSegment {
                start_s: read_u32(data, off)?,
                duration_s: read_u32(data, off + 4)?,
                area_cm2: read_u16(data, off + 8)?,
                mode: read_u8(data, off + 10)?,
            };
        }

        plan.validate()?;
        Ok(plan)
    }

    /// Encode into `out`, returning the number of bytes written.
    ///
    /// Flight software does not normally send uplinks; this exists so tests
    /// can round-trip against the golden vectors, which is a sharper check
    /// than decoding alone.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize> {
        self.validate()?;
        let total =
            UPLINK_HEADER_BYTES + self.segment_count as usize * UPLINK_SEGMENT_BYTES + CRC_BYTES;
        if out.len() < total {
            return Err(ContractError::BufferTooSmall);
        }
        let buf = &mut out[..total];
        buf.fill(0);

        buf[0..4].copy_from_slice(&UPLINK_MAGIC);
        buf[4..6].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
        buf[6..8].copy_from_slice(&(UPLINK_HEADER_BYTES as u16).to_le_bytes());
        buf[8..12].copy_from_slice(&self.satellite_id.to_le_bytes());
        buf[12..16].copy_from_slice(&self.plan_id.to_le_bytes());
        buf[16..20].copy_from_slice(&self.supersedes.to_le_bytes());
        buf[20..28].copy_from_slice(&self.epoch_ms.to_le_bytes());
        buf[28..32].copy_from_slice(&self.valid_from_s.to_le_bytes());
        buf[32..36].copy_from_slice(&self.valid_until_s.to_le_bytes());
        buf[36..38].copy_from_slice(&self.area_min_cm2.to_le_bytes());
        buf[38..40].copy_from_slice(&self.area_max_cm2.to_le_bytes());
        buf[40..42].copy_from_slice(&self.safe_area_cm2.to_le_bytes());
        buf[42] = self.segment_count;
        buf[43] = self.flags;
        // buf[44..48] reserved, already zero.

        for (i, seg) in self.segments().iter().enumerate() {
            let off = UPLINK_HEADER_BYTES + i * UPLINK_SEGMENT_BYTES;
            buf[off..off + 4].copy_from_slice(&seg.start_s.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&seg.duration_s.to_le_bytes());
            buf[off + 8..off + 10].copy_from_slice(&seg.area_cm2.to_le_bytes());
            buf[off + 10] = seg.mode;
            // buf[off + 11] reserved, already zero.
        }

        let crc = crc32(&buf[..total - CRC_BYTES]);
        buf[total - CRC_BYTES..total].copy_from_slice(&crc.to_le_bytes());
        Ok(total)
    }

    /// Build a plan from parts. Used by tests and by the phase 4 onboard
    /// planner, which produces its own reduced-fidelity schedule.
    ///
    /// The argument list mirrors the wire header field for field, which is
    /// the point: a builder or a partially-filled struct would let a caller
    /// forget one, and every field here is load-bearing for validation.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        satellite_id: u32,
        plan_id: u32,
        epoch_ms: u64,
        valid_from_s: u32,
        valid_until_s: u32,
        area_min_cm2: u16,
        area_max_cm2: u16,
        safe_area_cm2: u16,
        flags: u8,
        supersedes: u32,
        segments: &[UplinkSegment],
    ) -> Result<Self> {
        if segments.len() > MAX_SEGMENTS {
            return Err(ContractError::SegmentCountExceedsMax);
        }
        let mut plan = Self {
            satellite_id,
            plan_id,
            supersedes,
            epoch_ms,
            valid_from_s,
            valid_until_s,
            area_min_cm2,
            area_max_cm2,
            safe_area_cm2,
            flags,
            segment_count: segments.len() as u8,
            ..Default::default()
        };
        plan.segments[..segments.len()].copy_from_slice(segments);
        plan.validate()?;
        Ok(plan)
    }
}

/// The supersede rule.
///
/// Plan ids are strictly increasing per satellite, so a replayed or
/// out-of-order uplink is refused without needing any other state.
#[inline]
pub fn accepts_plan(current_plan_id: Option<u32>, incoming: &UplinkPlan) -> bool {
    match current_plan_id {
        None => true,
        Some(current) => incoming.plan_id > current,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_plan() -> UplinkPlan {
        UplinkPlan::from_parts(
            62678,
            7,
            1_772_323_200_000,
            0,
            7200,
            200,
            1000,
            380,
            0,
            0,
            &[
                UplinkSegment {
                    start_s: 0,
                    duration_s: 3600,
                    area_cm2: 1000,
                    mode: MODE_HOLD_AREA,
                },
                UplinkSegment {
                    start_s: 3600,
                    duration_s: 3600,
                    area_cm2: 200,
                    mode: MODE_HOLD_AREA,
                },
            ],
        )
        .expect("valid")
    }

    #[test]
    fn round_trip_is_exact() {
        let plan = a_plan();
        let mut buf = [0u8; MAX_UPLINK_BYTES];
        let n = plan.encode(&mut buf).expect("encodes");
        assert_eq!(
            n,
            UPLINK_HEADER_BYTES + 2 * UPLINK_SEGMENT_BYTES + CRC_BYTES
        );
        assert_eq!(UplinkPlan::decode(&buf[..n]).expect("decodes"), plan);
    }

    #[test]
    fn area_time_integral_is_exact_in_integers() {
        let plan = a_plan();
        assert_eq!(plan.planned_area_time_cm2_s(), 1000 * 3600 + 200 * 3600);
    }

    #[test]
    fn every_corrupted_bit_is_caught_by_the_crc() {
        let plan = a_plan();
        let mut buf = [0u8; MAX_UPLINK_BYTES];
        let n = plan.encode(&mut buf).expect("encodes");
        for byte in 0..n {
            for bit in 0..8 {
                let mut corrupt = buf;
                corrupt[byte] ^= 1 << bit;
                if corrupt[..n] == buf[..n] {
                    continue;
                }
                assert!(
                    UplinkPlan::decode(&corrupt[..n]).is_err(),
                    "single-bit flip at byte {byte} bit {bit} decoded cleanly"
                );
            }
        }
    }

    #[test]
    fn segment_lookup_finds_the_live_segment() {
        let plan = a_plan();
        assert_eq!(plan.segment_at(0).map(|(i, _)| i), Some(0));
        assert_eq!(plan.segment_at(3599).map(|(i, _)| i), Some(0));
        assert_eq!(plan.segment_at(3600).map(|(i, _)| i), Some(1));
        assert_eq!(plan.segment_at(7199).map(|(i, _)| i), Some(1));
        assert_eq!(plan.segment_at(7200), None);
    }

    #[test]
    fn deadman_expires_on_its_own() {
        let plan = a_plan();
        assert!(!plan.is_expired(7199));
        assert!(plan.is_expired(7200));
        assert!(plan.is_expired(u32::MAX));
    }

    #[test]
    fn replayed_plan_ids_are_refused() {
        let plan = a_plan();
        assert!(accepts_plan(None, &plan));
        assert!(accepts_plan(Some(6), &plan));
        assert!(!accepts_plan(Some(7), &plan), "same id must be refused");
        assert!(!accepts_plan(Some(8), &plan), "older id must be refused");
    }

    #[test]
    fn segment_end_overflow_is_refused_rather_than_wrapping() {
        // Not reachable through the golden vectors: Python's integers do not
        // overflow, so only the flight decoder can express this failure.
        let seg = UplinkSegment {
            start_s: u32::MAX - 10,
            duration_s: 100,
            area_cm2: 500,
            mode: MODE_HOLD_AREA,
        };
        assert_eq!(seg.end_s(), Err(ContractError::TimeOverflow));
    }

    #[test]
    fn area_conversion_saturates_instead_of_wrapping() {
        assert_eq!(m2_to_cm2(0.1), 1000);
        assert_eq!(m2_to_cm2(0.038), 380);
        assert_eq!(m2_to_cm2(-1.0), 0);
        assert_eq!(m2_to_cm2(f32::NAN), 0);
        assert_eq!(m2_to_cm2(1000.0), u16::MAX);
    }
}
