"""Emit golden wire vectors for the drag-campaign contract.

Why these exist
---------------
The flight software (`fsw/`, Rust, `no_std`) has to decode exactly what this
repository encodes. Both decoders are hand-written -- deliberately, because
generating one from the other would make them agree by construction and prove
nothing about parity. What makes hand-writing safe is that both sides decode
the *same bytes* and are checked against the same expectations.

So this script writes a directory of `.bin` files plus a `manifest.json` giving,
for each one, the values a conforming decoder must recover. The Rust side reads
the identical files through `include_bytes!`.

Two groups, and the second is the valuable one:

* **accept** -- well-formed messages, with every field the decoder must
  recover. Catches field-order, endianness and scaling mistakes.
* **reject** -- messages a conforming decoder MUST refuse, each with the reason.
  Agreeing about what is *valid* is easy; agreeing about what is *invalid* is
  where two independent implementations actually drift. A flight decoder that
  accepts a plan commanding an area the vehicle cannot hold is the failure this
  group exists to prevent.

Determinism
-----------
Every value here is fixed. Nothing reads the clock, so re-running must produce
byte-identical output -- which is what lets `test_vectors.py` assert the
committed bytes never drift.

Usage
-----
    cd backend && python scripts/export_vectors.py
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import zlib
from datetime import datetime, timezone

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from app.campaign import contract as C  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parents[1] / "tests" / "vectors"

# Fixed epoch. 2026-03-01T00:00:00Z, chosen only for being round and in the
# future relative to the repository's history.
EPOCH = datetime(2026, 3, 1, 0, 0, 0, tzinfo=timezone.utc)

# The FLOCK 4G-15 vehicle envelope from vehicles.json. Using the real numbers
# means the vectors also document what the flight software will actually be
# commanded, not an abstract example.
SAT_ID = 62678
AREA_MIN = 0.020
AREA_MAX = 0.100
SAFE_AREA = 0.038


def _accept_uplink(name: str, plan: C.UplinkPlan, note: str) -> dict:
    raw = plan.encode()
    decoded = C.decode_uplink(raw)
    return {
        "file": name,
        "kind": "uplink",
        "note": note,
        "bytes": len(raw),
        "expect": {
            "satellite_id": decoded.satellite_id,
            "plan_id": decoded.plan_id,
            "supersedes": decoded.supersedes,
            "epoch_ms": C._to_ms(decoded.epoch),
            "valid_from_s": decoded.valid_from_s,
            "valid_until_s": decoded.valid_until_s,
            "area_min_cm2": C._m2_to_cm2(decoded.area_min_m2),
            "area_max_cm2": C._m2_to_cm2(decoded.area_max_m2),
            "safe_area_cm2": C._m2_to_cm2(decoded.safe_area_m2),
            "flags": decoded.flags,
            "is_cancel": decoded.is_cancel,
            "segment_count": len(decoded.segments),
            "segments": [
                {
                    "start_s": s.start_s,
                    "duration_s": s.duration_s,
                    "area_cm2": C._m2_to_cm2(s.area_m2),
                    "mode": s.mode,
                }
                for s in decoded.segments
            ],
            # The quantity the whole campaign is judged on. If the two sides
            # disagree here they disagree about displacement.
            "planned_area_time_cm2_s": int(
                round(decoded.planned_area_time_m2_s * 10_000.0)
            ),
        },
        "raw": raw,
    }


def _accept_telemetry(name: str, frame: C.TelemetryFrame, note: str) -> dict:
    raw = frame.encode()
    decoded = C.decode_telemetry(raw)
    return {
        "file": name,
        "kind": "telemetry",
        "note": note,
        "bytes": len(raw),
        "expect": {
            "satellite_id": decoded.satellite_id,
            "plan_id": decoded.plan_id,
            "epoch_ms": C._to_ms(decoded.epoch),
            "status": decoded.status,
            "flags": decoded.flags,
            "sample_count": len(decoded.samples),
            "samples": [
                {
                    "t_s": s.t_s,
                    "commanded_cm2": C._m2_to_cm2(s.commanded_m2),
                    "achieved_cm2": C._m2_to_cm2(s.achieved_m2),
                    "area_time_cm2_s": int(round(s.area_time_m2_s * 10_000.0)),
                    "segment_index": s.segment_index,
                    "status": s.status,
                }
                for s in decoded.samples
            ],
        },
        "raw": raw,
    }


def _reject(name: str, kind: str, raw: bytes, reason: str, note: str) -> dict:
    return {
        "file": name,
        "kind": kind,
        "reason": reason,
        "note": note,
        "bytes": len(raw),
        "raw": raw,
    }


def _recrc(buf: bytearray) -> bytes:
    """Re-stamp the trailing CRC so a mutation is tested for the reason it was
    made, not for the CRC failure it would otherwise cause first."""
    body = bytes(buf[:-4])
    return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)


def build() -> tuple[list[dict], list[dict]]:
    accept: list[dict] = []
    reject: list[dict] = []

    # ------------------------------------------------------------- accept ---

    # A realistic campaign: alternating high and low drag over three days,
    # which is the shape the planner actually emits.
    nominal = C.UplinkPlan(
        satellite_id=SAT_ID,
        plan_id=1,
        epoch=EPOCH,
        valid_from_s=0,
        valid_until_s=3 * 86400 + 3600,
        area_min_m2=AREA_MIN,
        area_max_m2=AREA_MAX,
        safe_area_m2=SAFE_AREA,
        segments=(
            C.UplinkSegment(0, 43200, 0.100),
            C.UplinkSegment(43200, 43200, 0.020),
            C.UplinkSegment(86400, 86400, 0.100),
            C.UplinkSegment(172800, 86400, 0.075),
        ),
    )
    accept.append(
        _accept_uplink(
            "uplink_nominal.bin",
            nominal,
            "four-segment three-day campaign at the vehicle's real area bounds",
        )
    )

    accept.append(
        _accept_uplink(
            "uplink_single_segment.bin",
            C.UplinkPlan(
                satellite_id=SAT_ID,
                plan_id=2,
                epoch=EPOCH,
                valid_from_s=0,
                valid_until_s=7200,
                area_min_m2=AREA_MIN,
                area_max_m2=AREA_MAX,
                safe_area_m2=SAFE_AREA,
                segments=(C.UplinkSegment(600, 3600, 0.0625),),
                supersedes=1,
            ),
            "one segment, non-zero start offset, supersedes a previous plan",
        )
    )

    # CANCEL: an ordinary id-ordered CRC'd plan with no segments. There is no
    # unauthenticated stop path, and the flight decoder must treat this like
    # any other uplink.
    accept.append(
        _accept_uplink(
            "uplink_cancel.bin",
            C.cancel_plan(
                satellite_id=SAT_ID,
                plan_id=3,
                supersedes=1,
                epoch=EPOCH,
                safe_area_m2=SAFE_AREA,
                area_min_m2=AREA_MIN,
                area_max_m2=AREA_MAX,
            ),
            "CANCEL: zero segments, CANCEL flag set, reverts to safe area",
        )
    )

    # MAX_SEGMENTS exactly. Flight software sizes its array from this constant,
    # so the boundary is the interesting case.
    accept.append(
        _accept_uplink(
            "uplink_max_segments.bin",
            C.UplinkPlan(
                satellite_id=SAT_ID,
                plan_id=4,
                epoch=EPOCH,
                valid_from_s=0,
                valid_until_s=C.MAX_SEGMENTS * 3600 + 60,
                area_min_m2=AREA_MIN,
                area_max_m2=AREA_MAX,
                safe_area_m2=SAFE_AREA,
                segments=tuple(
                    C.UplinkSegment(i * 3600, 3600, AREA_MIN if i % 2 else AREA_MAX)
                    for i in range(C.MAX_SEGMENTS)
                ),
            ),
            f"exactly MAX_SEGMENTS={C.MAX_SEGMENTS} segments: the static array bound",
        )
    )

    # Areas exactly on the commandable bounds, and the shortest legal segment.
    accept.append(
        _accept_uplink(
            "uplink_boundary_values.bin",
            C.UplinkPlan(
                satellite_id=SAT_ID,
                plan_id=5,
                epoch=EPOCH,
                valid_from_s=0,
                valid_until_s=C.MIN_SEGMENT_S * 3,
                area_min_m2=AREA_MIN,
                area_max_m2=AREA_MAX,
                safe_area_m2=SAFE_AREA,
                segments=(
                    C.UplinkSegment(0, C.MIN_SEGMENT_S, AREA_MIN),
                    C.UplinkSegment(C.MIN_SEGMENT_S, C.MIN_SEGMENT_S, AREA_MAX),
                ),
                # A SAFE-mode segment exercises the other mode code.
            ),
            "areas exactly at both bounds, segments exactly MIN_SEGMENT_S long",
        )
    )

    accept.append(
        _accept_uplink(
            "uplink_mode_safe.bin",
            C.UplinkPlan(
                satellite_id=SAT_ID,
                plan_id=6,
                epoch=EPOCH,
                valid_from_s=0,
                valid_until_s=7200,
                area_min_m2=AREA_MIN,
                area_max_m2=AREA_MAX,
                safe_area_m2=SAFE_AREA,
                segments=(
                    C.UplinkSegment(0, 3600, AREA_MAX, C.MODE_HOLD_AREA),
                    C.UplinkSegment(3600, 3600, SAFE_AREA, C.MODE_SAFE),
                ),
            ),
            "both segment modes: HOLD_AREA then SAFE",
        )
    )

    # Telemetry, including a cumulative counter deliberately placed just below
    # the u32 wrap. The ground differences consecutive counters, so a decoder
    # that widens or saturates instead of wrapping gets the displacement wrong.
    near_wrap = 0xFFFFFF00
    accept.append(
        _accept_telemetry(
            "telemetry_nominal.bin",
            C.TelemetryFrame(
                satellite_id=SAT_ID,
                plan_id=1,
                epoch=EPOCH,
                status=C.STATUS_NOMINAL,
                samples=(
                    C.TelemetrySample(0, 0.100, 0.098, 0.0, 0, C.STATUS_ACQUIRING),
                    C.TelemetrySample(600, 0.100, 0.100, 59.4, 0, C.STATUS_NOMINAL),
                    C.TelemetrySample(1200, 0.100, 0.099, 119.1, 0, C.STATUS_NOMINAL),
                    C.TelemetrySample(1800, 0.020, 0.031, 134.7, 1, C.STATUS_DEGRADED),
                ),
            ),
            "four samples spanning two segments, including ACQUIRING and DEGRADED",
        )
    )

    accept.append(
        _accept_telemetry(
            "telemetry_counter_wrap.bin",
            C.TelemetryFrame(
                satellite_id=SAT_ID,
                plan_id=1,
                epoch=EPOCH,
                status=C.STATUS_NOMINAL,
                samples=(
                    C.TelemetrySample(0, 0.100, 0.100, near_wrap / 10_000.0, 0),
                    # Wraps past 2^32: the decoder must not saturate.
                    C.TelemetrySample(600, 0.100, 0.100, (near_wrap + 600_000) / 10_000.0, 0),
                ),
            ),
            "cumulative area-time counter wrapping through 2^32",
        )
    )

    accept.append(
        _accept_telemetry(
            "telemetry_no_plan.bin",
            C.TelemetryFrame(
                satellite_id=SAT_ID,
                plan_id=0,
                epoch=EPOCH,
                status=C.STATUS_NO_PLAN,
                samples=(
                    C.TelemetrySample(0, SAFE_AREA, SAFE_AREA, 0.0, 0xFF, C.STATUS_NO_PLAN),
                ),
            ),
            "idle vehicle: plan_id 0, segment_index 255 (not executing a segment)",
        )
    )

    # ------------------------------------------------------------- reject ---
    # Everything a conforming decoder must refuse. These are the ones worth
    # having: two implementations agreeing on valid input is cheap, agreeing on
    # invalid input is not.

    good = bytearray(nominal.encode())

    bad_crc = bytearray(good)
    bad_crc[60] ^= 0x01  # flip a bit inside the first segment
    reject.append(
        _reject(
            "reject_bad_crc.bin",
            "uplink",
            bytes(bad_crc),
            "crc_mismatch",
            "one flipped bit in a segment, CRC left stale",
        )
    )

    bad_magic = bytearray(good)
    bad_magic[0:4] = b"XXXX"
    reject.append(
        _reject(
            "reject_bad_magic.bin",
            "uplink",
            _recrc(bad_magic),
            "bad_magic",
            "wrong magic, CRC recomputed so magic is what fails",
        )
    )

    bad_version = bytearray(good)
    bad_version[4:6] = struct.pack("<H", 2)
    reject.append(
        _reject(
            "reject_bad_version.bin",
            "uplink",
            _recrc(bad_version),
            "unsupported_version",
            "format_version 2: a v1 decoder must refuse, not guess",
        )
    )

    bad_header = bytearray(good)
    bad_header[6:8] = struct.pack("<H", 64)
    reject.append(
        _reject(
            "reject_header_bytes_mismatch.bin",
            "uplink",
            _recrc(bad_header),
            "header_bytes_mismatch",
            "longer header claimed: must be refused before any field is read "
            "at v1 offsets",
        )
    )

    too_many = bytearray(good)
    too_many[42] = C.MAX_SEGMENTS + 1
    reject.append(
        _reject(
            "reject_too_many_segments.bin",
            "uplink",
            _recrc(too_many),
            "segment_count_exceeds_max",
            "segment_count above MAX_SEGMENTS: reject, never truncate",
        )
    )

    # THE safety property: a corrupted area must never command an attitude the
    # vehicle cannot physically hold.
    over_area = bytearray(good)
    seg0 = C.UPLINK_HEADER_BYTES
    over_area[seg0 + 8 : seg0 + 10] = struct.pack("<H", 2000)  # 0.2 m^2
    reject.append(
        _reject(
            "reject_area_above_max.bin",
            "uplink",
            _recrc(over_area),
            "area_outside_vehicle_bounds",
            "segment area 0.2 m^2 against an area_max of 0.1: the bound that "
            "stops a malformed uplink commanding the impossible",
        )
    )

    under_area = bytearray(good)
    under_area[seg0 + 8 : seg0 + 10] = struct.pack("<H", 10)  # 0.001 m^2
    reject.append(
        _reject(
            "reject_area_below_min.bin",
            "uplink",
            _recrc(under_area),
            "area_outside_vehicle_bounds",
            "segment area below the vehicle's commandable minimum",
        )
    )

    overlap = bytearray(good)
    # Pull segment 1 back so it overlaps segment 0.
    overlap[seg0 + C.UPLINK_SEGMENT_BYTES : seg0 + C.UPLINK_SEGMENT_BYTES + 4] = (
        struct.pack("<I", 1000)
    )
    reject.append(
        _reject(
            "reject_overlapping_segments.bin",
            "uplink",
            _recrc(overlap),
            "segments_overlap",
            "segment 1 starts before segment 0 ends",
        )
    )

    short_seg = bytearray(good)
    short_seg[seg0 + 4 : seg0 + 8] = struct.pack("<I", C.MIN_SEGMENT_S - 1)
    reject.append(
        _reject(
            "reject_segment_too_short.bin",
            "uplink",
            _recrc(short_seg),
            "segment_shorter_than_minimum",
            f"duration below MIN_SEGMENT_S={C.MIN_SEGMENT_S}",
        )
    )

    truncated = bytes(good[:-3])
    reject.append(
        _reject(
            "reject_truncated.bin",
            "uplink",
            truncated,
            "length_mismatch",
            "three bytes short: length must be checked against segment_count",
        )
    )

    runt = bytes(good[:20])
    reject.append(
        _reject(
            "reject_shorter_than_header.bin",
            "uplink",
            runt,
            "length_mismatch",
            "shorter than a header plus CRC: must not read past the end",
        )
    )

    bad_mode = bytearray(good)
    bad_mode[seg0 + 10] = 7
    reject.append(
        _reject(
            "reject_unknown_mode.bin",
            "uplink",
            _recrc(bad_mode),
            "unknown_mode",
            "mode 7 is not HOLD_AREA or SAFE",
        )
    )

    # A CANCEL that carries segments is contradictory and must be refused,
    # otherwise a corrupted flag byte turns a campaign into a stop command that
    # still commands areas.
    cancel_with_segments = bytearray(good)
    cancel_with_segments[43] = C.FLAG_CANCEL
    reject.append(
        _reject(
            "reject_cancel_with_segments.bin",
            "uplink",
            _recrc(cancel_with_segments),
            "cancel_carries_segments",
            "CANCEL flag set on a plan that still has segments",
        )
    )

    tele_good = bytearray(
        C.TelemetryFrame(
            satellite_id=SAT_ID,
            plan_id=1,
            epoch=EPOCH,
            samples=(
                C.TelemetrySample(0, 0.1, 0.1, 0.0),
                C.TelemetrySample(600, 0.1, 0.1, 60.0),
            ),
        ).encode()
    )
    tele_bad_crc = bytearray(tele_good)
    tele_bad_crc[36] ^= 0x02
    reject.append(
        _reject(
            "reject_telemetry_bad_crc.bin",
            "telemetry",
            bytes(tele_bad_crc),
            "crc_mismatch",
            "flipped bit in the first telemetry sample",
        )
    )

    tele_unordered = bytearray(tele_good)
    off = C.TELEMETRY_HEADER_BYTES + C.TELEMETRY_SAMPLE_BYTES
    tele_unordered[off : off + 4] = struct.pack("<I", 0)
    reject.append(
        _reject(
            "reject_telemetry_unordered.bin",
            "telemetry",
            _recrc(tele_unordered),
            "timestamps_not_increasing",
            "two samples with the same timestamp: the counter difference "
            "would be meaningless",
        )
    )

    return accept, reject


def main() -> int:
    accept, reject = build()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Remove stale vectors so a renamed case cannot linger and quietly keep
    # passing on one side only.
    for old in OUT_DIR.glob("*.bin"):
        old.unlink()

    for case in accept + reject:
        (OUT_DIR / case["file"]).write_bytes(case["raw"])

    manifest = {
        "note": [
            "Golden wire vectors for the drag-campaign contract, generated by",
            "backend/scripts/export_vectors.py. Both the Python ground segment",
            "and the Rust flight software decode these same files, so the two",
            "hand-written implementations are checked against a shared truth",
            "rather than against each other.",
            "Regenerate with: cd backend && python scripts/export_vectors.py",
        ],
        "format_version": C.FORMAT_VERSION,
        "constants": {
            "UPLINK_MAGIC": C.UPLINK_MAGIC.decode(),
            "TELEMETRY_MAGIC": C.TELEMETRY_MAGIC.decode(),
            "UPLINK_HEADER_BYTES": C.UPLINK_HEADER_BYTES,
            "UPLINK_SEGMENT_BYTES": C.UPLINK_SEGMENT_BYTES,
            "TELEMETRY_HEADER_BYTES": C.TELEMETRY_HEADER_BYTES,
            "TELEMETRY_SAMPLE_BYTES": C.TELEMETRY_SAMPLE_BYTES,
            "CRC_BYTES": C.CRC_BYTES,
            "MAX_SEGMENTS": C.MAX_SEGMENTS,
            "MAX_SAMPLES": C.MAX_SAMPLES,
            "MAX_CAMPAIGN_S": C.MAX_CAMPAIGN_S,
            "MIN_SEGMENT_S": C.MIN_SEGMENT_S,
            "MODE_HOLD_AREA": C.MODE_HOLD_AREA,
            "MODE_SAFE": C.MODE_SAFE,
            "FLAG_CANCEL": C.FLAG_CANCEL,
        },
        "accept": [{k: v for k, v in c.items() if k != "raw"} for c in accept],
        "reject": [{k: v for k, v in c.items() if k != "raw"} for c in reject],
    }
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    print(f"wrote {len(accept)} accept + {len(reject)} reject vectors to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
