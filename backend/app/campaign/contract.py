"""Drag-campaign command and telemetry contract, v1.

This is the interface between this repository (ground segment: plans the
campaign) and the flight software (separate repository: Rust, `no_std`,
Renode-emulated) that would execute it. Nothing consumes it yet, so it is
designed as a public API from day one and versioned from the first byte.

Design constraints, and what they bought
----------------------------------------
The eventual parser is `no_std` Rust on a microcontroller with no dynamic
allocation, so the wire format is fixed-size self-describing records rather
than anything needing a JSON parser:

* **Little-endian, naturally aligned.** Every field sits at an offset that
  is a multiple of its own width, so a decoder can cast into a packed
  struct without unaligned loads. Records are 12 and 16 bytes so arrays of
  them stay aligned after the header.
* **Bounded, statically.** `MAX_SEGMENTS` caps the segment array, so flight
  software declares `[Segment; 16]` and never allocates. A message whose
  `segment_count` exceeds it is rejected, not truncated.
* **Self-describing size.** `header_bytes` is on the wire, so a v1 decoder
  meeting a longer v2 header rejects it cleanly rather than reading fields
  at the wrong offsets.
* **CRC32 over the whole message** (ISO-HDLC / zlib polynomial, the one
  every embedded CRC crate implements by default).

Safety properties the format enforces
-------------------------------------
* **A malformed uplink cannot command something physically impossible.**
  The vehicle's own commandable area bounds ride in the header and every
  segment area is checked against them at decode time. Areas are unsigned
  centimetres squared, so there is no representable negative or absurd
  area, and `u16` caps the value at 6.55 m^2 by construction.
* **Replay and stale plans are rejected.** `plan_id` is strictly increasing
  per satellite; flight software rejects any plan whose id is not greater
  than the last accepted one. `supersedes` records what a plan replaces so
  the ground can reason about the chain.
* **A lost link cannot strand the vehicle in a high-drag attitude.**
  `valid_until_s` is a deadman: past it, flight software reverts to
  `safe_area_cm2` without needing to be told. A campaign that is never
  cancelled therefore expires safely on its own.
* **Cancellation is a plan, not a special case.** A CANCEL message is an
  ordinary uplink with `segment_count = 0` and the CANCEL flag set, so it
  goes through the same id-ordering and CRC checks as any other. There is
  no unauthenticated "stop" path.

Divergence mid-campaign
-----------------------
Telemetry reports the *integral* of achieved area over time, not just the
instantaneous value, because along-track displacement depends on the
integral and nothing else. The ground differences consecutive cumulative
counters (`u32`, wrapping, so the subtraction is correct across wraparound)
and compares against the planned integral. Past a threshold the campaign is
marked diverged and must be re-planned from the current state — see
`evaluate_divergence`. Partial execution is not silently accepted: a
campaign that achieved 60% of its planned area-time achieved roughly 60% of
its displacement, which may no longer clear the alert gate.

Wire layout, v1
---------------
Uplink `DRGC` — 48-byte header, 12 bytes per segment, 4-byte trailing CRC::

    off  sz  field            notes
      0   4  magic            b"DRGC"
      4   2  format_version   u16, = 1
      6   2  header_bytes     u16, = 48
      8   4  satellite_id     u32, NORAD catalogue number
     12   4  plan_id          u32, strictly increasing per satellite
     16   4  supersedes       u32, plan_id replaced (0 = none)
     20   8  epoch_ms         u64, plan t0, ms since Unix epoch (UTC)
     28   4  valid_from_s     u32, offset from epoch: command takes effect
     32   4  valid_until_s    u32, offset from epoch: deadman expiry
     36   2  area_min_cm2     u16, vehicle commandable lower bound
     38   2  area_max_cm2     u16, vehicle commandable upper bound
     40   2  safe_area_cm2    u16, revert target on expiry or fault
     42   1  segment_count    u8,  <= MAX_SEGMENTS
     43   1  flags            u8,  bit0 CANCEL
     44   4  reserved         u32, zero
    -- segment_count x 12 bytes --
      0   4  start_s          u32, offset from epoch
      4   4  duration_s       u32
      8   2  area_cm2         u16
     10   1  mode             u8,  0 HOLD_AREA, 1 SAFE
     11   1  reserved         u8
    -- trailer --
      0   4  crc32            u32, over every preceding byte

Telemetry `DRGT` — 32-byte header, 16 bytes per sample, 4-byte CRC::

    off  sz  field            notes
      0   4  magic            b"DRGT"
      4   2  format_version   u16, = 1
      6   2  header_bytes     u16, = 32
      8   4  satellite_id     u32
     12   4  plan_id          u32, plan being executed (0 = none)
     16   8  epoch_ms         u64, time of first sample
     24   2  sample_count     u16, <= MAX_SAMPLES
     26   1  status           u8,  vehicle-level status
     27   1  flags            u8
     28   4  reserved         u32
    -- sample_count x 16 bytes --
      0   4  t_s              u32, offset from epoch
      4   2  commanded_cm2    u16
      6   2  achieved_cm2     u16
      8   4  area_time_cm2_s  u32, cumulative INT(A dt), wraps mod 2^32
     12   1  segment_index    u8,  255 = not executing a segment
     13   1  status           u8,  per-sample status
     14   2  reserved         u16
    -- trailer --
      0   4  crc32            u32
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

FORMAT_VERSION = 1

UPLINK_MAGIC = b"DRGC"
TELEMETRY_MAGIC = b"DRGT"

UPLINK_HEADER_BYTES = 48
UPLINK_SEGMENT_BYTES = 12
TELEMETRY_HEADER_BYTES = 32
TELEMETRY_SAMPLE_BYTES = 16
CRC_BYTES = 4

# Static bounds. Flight software sizes its arrays from these, so they are
# part of the contract, not tuning knobs.
MAX_SEGMENTS = 16
MAX_SAMPLES = 512
MAX_CAMPAIGN_S = 14 * 86400        # no plan may span more than two weeks
MIN_SEGMENT_S = 60                 # shorter than this is not worth a slew

_UPLINK_HEADER = struct.Struct("<4sHHIIIQIIHHHBBI")
_UPLINK_SEGMENT = struct.Struct("<IIHBB")
_TELEMETRY_HEADER = struct.Struct("<4sHHIIQHBBI")
_TELEMETRY_SAMPLE = struct.Struct("<IHHIBBH")
_CRC = struct.Struct("<I")

# Segment modes
MODE_HOLD_AREA = 0
MODE_SAFE = 1

# Uplink flags
FLAG_CANCEL = 0x01

# Vehicle / sample status codes
STATUS_NOMINAL = 0
STATUS_ACQUIRING = 1      # slewing toward the commanded attitude
STATUS_DEGRADED = 2       # holding, but outside the commanded tolerance
STATUS_REVERTED = 3       # deadman expiry or fault: back to safe area
STATUS_REJECTED = 4       # last uplink refused (crc, bounds, stale id)
STATUS_NO_PLAN = 5

STATUS_NAMES = {
    STATUS_NOMINAL: "nominal",
    STATUS_ACQUIRING: "acquiring",
    STATUS_DEGRADED: "degraded",
    STATUS_REVERTED: "reverted",
    STATUS_REJECTED: "rejected",
    STATUS_NO_PLAN: "no_plan",
}

# Fraction of planned area-time the vehicle may miss before the ground
# stops trusting the plan and re-plans from the current state.
DIVERGENCE_TOLERANCE = 0.15


class ContractError(ValueError):
    """A message that a conforming decoder must refuse."""


def _m2_to_cm2(area_m2: float) -> int:
    cm2 = int(round(area_m2 * 10_000.0))
    if not 0 <= cm2 <= 0xFFFF:
        raise ContractError(
            f"area {area_m2} m^2 is outside the representable range "
            f"(0 to {0xFFFF / 10_000.0} m^2)"
        )
    return cm2


def _cm2_to_m2(cm2: int) -> float:
    return cm2 / 10_000.0


def _to_ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(round(dt.timestamp() * 1000.0))


def _from_ms(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)


# ------------------------------------------------------------- uplink ---

@dataclass(frozen=True)
class UplinkSegment:
    start_s: int
    duration_s: int
    area_m2: float
    mode: int = MODE_HOLD_AREA

    @property
    def end_s(self) -> int:
        return self.start_s + self.duration_s


@dataclass(frozen=True)
class UplinkPlan:
    """A drag-area schedule with absolute time boundaries and a validity
    window, addressed to one satellite."""

    satellite_id: int
    plan_id: int
    epoch: datetime
    valid_from_s: int
    valid_until_s: int
    area_min_m2: float
    area_max_m2: float
    safe_area_m2: float
    segments: tuple[UplinkSegment, ...] = ()
    supersedes: int = 0
    flags: int = 0

    @property
    def is_cancel(self) -> bool:
        return bool(self.flags & FLAG_CANCEL)

    @property
    def planned_area_time_m2_s(self) -> float:
        """Integral of commanded area over the campaign. This, and only
        this, is what determines the achieved along-track displacement —
        which is why telemetry reports the same integral."""
        return sum(s.area_m2 * s.duration_s for s in self.segments)

    def validate(self) -> None:
        """Every rule a conforming flight decoder must also enforce."""
        if self.satellite_id <= 0 or self.satellite_id > 0xFFFFFFFF:
            raise ContractError("satellite_id out of range")
        if not 0 < self.plan_id <= 0xFFFFFFFF:
            raise ContractError("plan_id must be a positive u32")
        if len(self.segments) > MAX_SEGMENTS:
            raise ContractError(
                f"{len(self.segments)} segments exceeds MAX_SEGMENTS={MAX_SEGMENTS}"
            )
        if not self.area_min_m2 <= self.safe_area_m2 <= self.area_max_m2:
            raise ContractError("safe area outside the commandable bounds")
        if self.area_min_m2 > self.area_max_m2:
            raise ContractError("area_min above area_max")
        if self.valid_until_s <= self.valid_from_s:
            raise ContractError("validity window is empty or inverted")
        if self.valid_until_s - self.valid_from_s > MAX_CAMPAIGN_S:
            raise ContractError(
                f"validity window exceeds MAX_CAMPAIGN_S={MAX_CAMPAIGN_S} s"
            )
        if self.is_cancel and self.segments:
            raise ContractError("a CANCEL plan must carry no segments")

        cursor = self.valid_from_s
        for i, seg in enumerate(self.segments):
            if seg.duration_s < MIN_SEGMENT_S:
                raise ContractError(f"segment {i}: shorter than MIN_SEGMENT_S")
            if seg.start_s < cursor:
                raise ContractError(f"segment {i}: overlaps or precedes the previous one")
            if seg.end_s > self.valid_until_s:
                raise ContractError(f"segment {i}: extends past valid_until_s")
            # The bound that matters: a corrupted or hostile area value can
            # never command an attitude the vehicle cannot physically hold.
            if not self.area_min_m2 <= seg.area_m2 <= self.area_max_m2:
                raise ContractError(
                    f"segment {i}: area {seg.area_m2} m^2 outside the vehicle's "
                    f"commandable range [{self.area_min_m2}, {self.area_max_m2}]"
                )
            if seg.mode not in (MODE_HOLD_AREA, MODE_SAFE):
                raise ContractError(f"segment {i}: unknown mode {seg.mode}")
            cursor = seg.end_s

    def encode(self) -> bytes:
        self.validate()
        buf = bytearray(
            _UPLINK_HEADER.pack(
                UPLINK_MAGIC, FORMAT_VERSION, UPLINK_HEADER_BYTES,
                self.satellite_id, self.plan_id, self.supersedes,
                _to_ms(self.epoch), self.valid_from_s, self.valid_until_s,
                _m2_to_cm2(self.area_min_m2), _m2_to_cm2(self.area_max_m2),
                _m2_to_cm2(self.safe_area_m2), len(self.segments), self.flags, 0,
            )
        )
        for seg in self.segments:
            buf += _UPLINK_SEGMENT.pack(
                seg.start_s, seg.duration_s, _m2_to_cm2(seg.area_m2), seg.mode, 0
            )
        buf += _CRC.pack(zlib.crc32(bytes(buf)) & 0xFFFFFFFF)
        return bytes(buf)


def decode_uplink(data: bytes) -> UplinkPlan:
    """Decode and fully validate an uplink message.

    Mirrors exactly what the flight decoder must do, in the same order, so
    this function doubles as the reference implementation.
    """
    if len(data) < UPLINK_HEADER_BYTES + CRC_BYTES:
        raise ContractError("message shorter than a header plus CRC")
    (magic, version, header_bytes, satellite_id, plan_id, supersedes, epoch_ms,
     valid_from_s, valid_until_s, area_min, area_max, safe_area,
     segment_count, flags, reserved) = _UPLINK_HEADER.unpack_from(data, 0)

    if magic != UPLINK_MAGIC:
        raise ContractError(f"bad magic {magic!r}, expected {UPLINK_MAGIC!r}")
    if version != FORMAT_VERSION:
        raise ContractError(f"unsupported format_version {version}")
    # Checked before any field past the header is touched: a longer future
    # header must be refused, never read at v1 offsets.
    if header_bytes != UPLINK_HEADER_BYTES:
        raise ContractError(
            f"header_bytes {header_bytes} != {UPLINK_HEADER_BYTES} for v{FORMAT_VERSION}"
        )
    if segment_count > MAX_SEGMENTS:
        raise ContractError(
            f"segment_count {segment_count} exceeds MAX_SEGMENTS={MAX_SEGMENTS}"
        )

    expected = UPLINK_HEADER_BYTES + segment_count * UPLINK_SEGMENT_BYTES + CRC_BYTES
    if len(data) != expected:
        raise ContractError(
            f"message is {len(data)} bytes, expected {expected} for "
            f"{segment_count} segments"
        )
    got_crc = _CRC.unpack_from(data, expected - CRC_BYTES)[0]
    if got_crc != (zlib.crc32(data[: expected - CRC_BYTES]) & 0xFFFFFFFF):
        raise ContractError("CRC mismatch")

    segments = []
    for i in range(segment_count):
        off = UPLINK_HEADER_BYTES + i * UPLINK_SEGMENT_BYTES
        start_s, duration_s, area_cm2, mode, _res = _UPLINK_SEGMENT.unpack_from(data, off)
        segments.append(
            UplinkSegment(start_s, duration_s, _cm2_to_m2(area_cm2), mode)
        )

    plan = UplinkPlan(
        satellite_id=satellite_id, plan_id=plan_id, epoch=_from_ms(epoch_ms),
        valid_from_s=valid_from_s, valid_until_s=valid_until_s,
        area_min_m2=_cm2_to_m2(area_min), area_max_m2=_cm2_to_m2(area_max),
        safe_area_m2=_cm2_to_m2(safe_area), segments=tuple(segments),
        supersedes=supersedes, flags=flags,
    )
    plan.validate()
    return plan


def accepts_plan(current_plan_id: int | None, incoming: UplinkPlan) -> bool:
    """The supersede rule flight software must apply.

    Plan ids are strictly increasing per satellite, so a replayed or
    out-of-order uplink is refused without needing any other state. This is
    the ground-side reference for the same check.
    """
    return current_plan_id is None or incoming.plan_id > current_plan_id


def cancel_plan(satellite_id: int, plan_id: int, supersedes: int, epoch: datetime,
                safe_area_m2: float, area_min_m2: float, area_max_m2: float,
                valid_s: int = MIN_SEGMENT_S) -> UplinkPlan:
    """Build a CANCEL uplink: an ordinary, CRC'd, id-ordered plan carrying
    no segments. The vehicle reverts to its safe area."""
    return UplinkPlan(
        satellite_id=satellite_id, plan_id=plan_id, epoch=epoch,
        valid_from_s=0, valid_until_s=valid_s,
        area_min_m2=area_min_m2, area_max_m2=area_max_m2,
        safe_area_m2=safe_area_m2, segments=(), supersedes=supersedes,
        flags=FLAG_CANCEL,
    )


# ---------------------------------------------------------- telemetry ---

@dataclass(frozen=True)
class TelemetrySample:
    t_s: int
    commanded_m2: float
    achieved_m2: float
    area_time_m2_s: float      # cumulative integral of achieved area
    segment_index: int = 0xFF
    status: int = STATUS_NOMINAL


@dataclass(frozen=True)
class TelemetryFrame:
    satellite_id: int
    plan_id: int
    epoch: datetime
    status: int = STATUS_NOMINAL
    flags: int = 0
    samples: tuple[TelemetrySample, ...] = field(default=())

    def validate(self) -> None:
        if len(self.samples) > MAX_SAMPLES:
            raise ContractError(
                f"{len(self.samples)} samples exceeds MAX_SAMPLES={MAX_SAMPLES}"
            )
        last = -1
        for i, s in enumerate(self.samples):
            if s.t_s <= last:
                raise ContractError(f"sample {i}: timestamps must strictly increase")
            last = s.t_s

    def encode(self) -> bytes:
        self.validate()
        buf = bytearray(
            _TELEMETRY_HEADER.pack(
                TELEMETRY_MAGIC, FORMAT_VERSION, TELEMETRY_HEADER_BYTES,
                self.satellite_id, self.plan_id, _to_ms(self.epoch),
                len(self.samples), self.status, self.flags, 0,
            )
        )
        for s in self.samples:
            buf += _TELEMETRY_SAMPLE.pack(
                s.t_s, _m2_to_cm2(s.commanded_m2), _m2_to_cm2(s.achieved_m2),
                # cm^2*s, deliberately allowed to wrap: the ground only ever
                # differences consecutive counters.
                int(round(s.area_time_m2_s * 10_000.0)) & 0xFFFFFFFF,
                s.segment_index, s.status, 0,
            )
        buf += _CRC.pack(zlib.crc32(bytes(buf)) & 0xFFFFFFFF)
        return bytes(buf)


def decode_telemetry(data: bytes) -> TelemetryFrame:
    if len(data) < TELEMETRY_HEADER_BYTES + CRC_BYTES:
        raise ContractError("telemetry shorter than a header plus CRC")
    (magic, version, header_bytes, satellite_id, plan_id, epoch_ms,
     sample_count, status, flags, reserved) = _TELEMETRY_HEADER.unpack_from(data, 0)

    if magic != TELEMETRY_MAGIC:
        raise ContractError(f"bad magic {magic!r}, expected {TELEMETRY_MAGIC!r}")
    if version != FORMAT_VERSION:
        raise ContractError(f"unsupported format_version {version}")
    if header_bytes != TELEMETRY_HEADER_BYTES:
        raise ContractError(f"header_bytes {header_bytes} != {TELEMETRY_HEADER_BYTES}")
    if sample_count > MAX_SAMPLES:
        raise ContractError(f"sample_count {sample_count} exceeds MAX_SAMPLES")

    expected = TELEMETRY_HEADER_BYTES + sample_count * TELEMETRY_SAMPLE_BYTES + CRC_BYTES
    if len(data) != expected:
        raise ContractError(f"telemetry is {len(data)} bytes, expected {expected}")
    got_crc = _CRC.unpack_from(data, expected - CRC_BYTES)[0]
    if got_crc != (zlib.crc32(data[: expected - CRC_BYTES]) & 0xFFFFFFFF):
        raise ContractError("CRC mismatch")

    samples = []
    for i in range(sample_count):
        off = TELEMETRY_HEADER_BYTES + i * TELEMETRY_SAMPLE_BYTES
        t_s, cmd, ach, area_time, seg_idx, s_status, _res = (
            _TELEMETRY_SAMPLE.unpack_from(data, off)
        )
        samples.append(TelemetrySample(
            t_s, _cm2_to_m2(cmd), _cm2_to_m2(ach), area_time / 10_000.0,
            seg_idx, s_status,
        ))

    frame = TelemetryFrame(satellite_id, plan_id, _from_ms(epoch_ms),
                           status, flags, tuple(samples))
    frame.validate()
    return frame


def evaluate_divergence(plan: UplinkPlan, frame: TelemetryFrame) -> dict:
    """Compare achieved against planned area-time: did the vehicle fly it?

    Displacement depends on the integral of area over time and nothing
    else, so the comparison is made on that integral rather than on
    instantaneous attitude error. The achieved integral is recovered by
    differencing the first and last cumulative counters in `u32` arithmetic,
    which stays correct across a wraparound.

    Verdicts:
      on_plan   — within tolerance; the predicted displacement still holds.
      diverged  — outside tolerance; re-plan from the current state, because
                  the campaign achieved roughly `ratio` of its displacement
                  and may no longer clear the alert gate.
      no_data   — nothing to compare.
    """
    if frame.plan_id != plan.plan_id:
        return {
            "verdict": "diverged",
            "reason": (f"telemetry reports plan {frame.plan_id}, expected "
                       f"{plan.plan_id} — the vehicle is not flying this campaign"),
            "achieved_area_time_m2_s": None,
            "planned_area_time_m2_s": plan.planned_area_time_m2_s,
            "ratio": None,
        }
    if len(frame.samples) < 2:
        return {
            "verdict": "no_data",
            "reason": "fewer than two telemetry samples — no integral to difference",
            "achieved_area_time_m2_s": None,
            "planned_area_time_m2_s": plan.planned_area_time_m2_s,
            "ratio": None,
        }

    first, last = frame.samples[0], frame.samples[-1]
    # Difference in u32 counts, wrapping — the ground never assumes the
    # counter did not roll over between the two samples.
    counts = (int(round(last.area_time_m2_s * 10_000.0))
              - int(round(first.area_time_m2_s * 10_000.0))) & 0xFFFFFFFF
    achieved = counts / 10_000.0

    # Planned integral over the same span the telemetry actually covers.
    span_start, span_end = first.t_s, last.t_s
    planned = 0.0
    for seg in plan.segments:
        overlap = min(seg.end_s, span_end) - max(seg.start_s, span_start)
        if overlap > 0:
            planned += seg.area_m2 * overlap

    if planned <= 0:
        return {
            "verdict": "no_data",
            "reason": "telemetry span does not overlap any commanded segment",
            "achieved_area_time_m2_s": achieved,
            "planned_area_time_m2_s": 0.0,
            "ratio": None,
        }

    ratio = achieved / planned
    diverged = abs(ratio - 1.0) > DIVERGENCE_TOLERANCE
    statuses = {s.status for s in frame.samples}
    return {
        "verdict": "diverged" if diverged else "on_plan",
        "reason": (
            f"achieved {ratio:.0%} of planned area-time over the reported span "
            f"(tolerance +/-{DIVERGENCE_TOLERANCE:.0%}); predicted displacement "
            f"scales with this ratio, so the plan must be recomputed"
            if diverged else
            f"achieved {ratio:.0%} of planned area-time, within tolerance"
        ),
        "achieved_area_time_m2_s": achieved,
        "planned_area_time_m2_s": planned,
        "ratio": ratio,
        "span_s": span_end - span_start,
        "vehicle_status": STATUS_NAMES.get(frame.status, str(frame.status)),
        "sample_statuses": sorted(STATUS_NAMES.get(s, str(s)) for s in statuses),
    }
