"""Golden wire vectors: the shared truth between this repo and the flight software.

The drag-campaign contract has two hand-written implementations -- the Python
one in `app/campaign/contract.py` and a Rust `no_std` one in `fsw/fsw-proto`.
Neither is generated from the other, deliberately: a generator would make them
agree by construction and prove nothing. What keeps them honest is that both
decode the *same committed bytes* in `tests/vectors/` and are held to the same
expectations, recorded in `manifest.json`.

Three things are checked here:

1. **The bytes have not drifted.** Regenerating must reproduce the committed
   files exactly. If a change to `contract.py` alters the wire format, this
   fails loudly on the ground side rather than silently on the flight side
   months later.
2. **Accept vectors decode to the manifest's values.** Catches field order,
   endianness and unit-scaling mistakes.
3. **Reject vectors are refused.** The valuable half. Two implementations
   agreeing on valid input is easy; agreeing on what is *invalid* is where
   they drift, and a flight decoder that accepts a plan commanding an
   unreachable area is the failure this prevents.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest

from app.campaign import contract as C

VECTORS = pathlib.Path(__file__).resolve().parent / "vectors"
MANIFEST = VECTORS / "manifest.json"


def _load_exporter():
    """Import `scripts/export_vectors.py` without making `scripts` a package."""
    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "export_vectors.py"
    spec = importlib.util.spec_from_file_location("export_vectors", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest() -> dict:
    assert MANIFEST.exists(), (
        "golden vectors are missing -- run: python scripts/export_vectors.py"
    )
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _accept_cases(manifest: dict) -> list[dict]:
    return manifest["accept"]


def _reject_cases(manifest: dict) -> list[dict]:
    return manifest["reject"]


# ----------------------------------------------------------------- drift ---

def test_committed_vectors_are_reproducible():
    """Regenerating must produce byte-identical files.

    This is the drift alarm. The vectors are only a shared truth for as long
    as both sides believe the same bytes, so an unintended encoder change has
    to be caught here, at the point it happens.
    """
    exporter = _load_exporter()
    accept, reject = exporter.build()

    for case in accept + reject:
        committed = (VECTORS / case["file"]).read_bytes()
        assert committed == case["raw"], (
            f"{case['file']} differs from what the exporter now produces. "
            f"If the contract changed on purpose, bump FORMAT_VERSION and "
            f"re-run scripts/export_vectors.py; the flight software's copies "
            f"must be regenerated in the same commit."
        )


def test_manifest_lists_every_committed_file(manifest):
    """No orphans in either direction."""
    listed = {c["file"] for c in _accept_cases(manifest) + _reject_cases(manifest)}
    on_disk = {p.name for p in VECTORS.glob("*.bin")}
    assert listed == on_disk, (
        f"manifest and directory disagree: "
        f"only in manifest {listed - on_disk}, only on disk {on_disk - listed}"
    )


def test_manifest_constants_match_the_contract(manifest):
    """The constants the flight software sizes its static arrays from.

    `MAX_SEGMENTS` in particular is not a tuning knob: it is the length of a
    `[Segment; N]` on a device with no allocator.
    """
    k = manifest["constants"]
    assert manifest["format_version"] == C.FORMAT_VERSION
    assert k["UPLINK_MAGIC"] == C.UPLINK_MAGIC.decode()
    assert k["TELEMETRY_MAGIC"] == C.TELEMETRY_MAGIC.decode()
    assert k["UPLINK_HEADER_BYTES"] == C.UPLINK_HEADER_BYTES
    assert k["UPLINK_SEGMENT_BYTES"] == C.UPLINK_SEGMENT_BYTES
    assert k["TELEMETRY_HEADER_BYTES"] == C.TELEMETRY_HEADER_BYTES
    assert k["TELEMETRY_SAMPLE_BYTES"] == C.TELEMETRY_SAMPLE_BYTES
    assert k["MAX_SEGMENTS"] == C.MAX_SEGMENTS
    assert k["MAX_SAMPLES"] == C.MAX_SAMPLES
    assert k["MIN_SEGMENT_S"] == C.MIN_SEGMENT_S
    assert k["MAX_CAMPAIGN_S"] == C.MAX_CAMPAIGN_S


# ---------------------------------------------------------------- accept ---

def test_every_accept_vector_decodes(manifest):
    for case in _accept_cases(manifest):
        raw = (VECTORS / case["file"]).read_bytes()
        assert len(raw) == case["bytes"], case["file"]
        if case["kind"] == "uplink":
            C.decode_uplink(raw)
        else:
            C.decode_telemetry(raw)


def test_accept_uplinks_match_expected_fields(manifest):
    for case in _accept_cases(manifest):
        if case["kind"] != "uplink":
            continue
        raw = (VECTORS / case["file"]).read_bytes()
        got = C.decode_uplink(raw)
        want = case["expect"]
        where = case["file"]

        assert got.satellite_id == want["satellite_id"], where
        assert got.plan_id == want["plan_id"], where
        assert got.supersedes == want["supersedes"], where
        assert C._to_ms(got.epoch) == want["epoch_ms"], where
        assert got.valid_from_s == want["valid_from_s"], where
        assert got.valid_until_s == want["valid_until_s"], where
        assert C._m2_to_cm2(got.area_min_m2) == want["area_min_cm2"], where
        assert C._m2_to_cm2(got.area_max_m2) == want["area_max_cm2"], where
        assert C._m2_to_cm2(got.safe_area_m2) == want["safe_area_cm2"], where
        assert got.flags == want["flags"], where
        assert got.is_cancel == want["is_cancel"], where
        assert len(got.segments) == want["segment_count"], where

        for i, (seg, exp) in enumerate(zip(got.segments, want["segments"])):
            assert seg.start_s == exp["start_s"], f"{where} seg {i}"
            assert seg.duration_s == exp["duration_s"], f"{where} seg {i}"
            assert C._m2_to_cm2(seg.area_m2) == exp["area_cm2"], f"{where} seg {i}"
            assert seg.mode == exp["mode"], f"{where} seg {i}"

        # The integral is what determines displacement, so it is checked
        # explicitly rather than left implied by the segment fields.
        assert (
            int(round(got.planned_area_time_m2_s * 10_000.0))
            == want["planned_area_time_cm2_s"]
        ), where


def test_accept_telemetry_matches_expected_fields(manifest):
    for case in _accept_cases(manifest):
        if case["kind"] != "telemetry":
            continue
        raw = (VECTORS / case["file"]).read_bytes()
        got = C.decode_telemetry(raw)
        want = case["expect"]
        where = case["file"]

        assert got.satellite_id == want["satellite_id"], where
        assert got.plan_id == want["plan_id"], where
        assert C._to_ms(got.epoch) == want["epoch_ms"], where
        assert got.status == want["status"], where
        assert len(got.samples) == want["sample_count"], where

        for i, (s, exp) in enumerate(zip(got.samples, want["samples"])):
            assert s.t_s == exp["t_s"], f"{where} sample {i}"
            assert C._m2_to_cm2(s.commanded_m2) == exp["commanded_cm2"], f"{where} {i}"
            assert C._m2_to_cm2(s.achieved_m2) == exp["achieved_cm2"], f"{where} {i}"
            assert (
                int(round(s.area_time_m2_s * 10_000.0)) == exp["area_time_cm2_s"]
            ), f"{where} sample {i}"
            assert s.segment_index == exp["segment_index"], f"{where} sample {i}"
            assert s.status == exp["status"], f"{where} sample {i}"


def test_max_segments_vector_sits_exactly_on_the_static_bound(manifest):
    """The vector that pins the flight software's array size."""
    raw = (VECTORS / "uplink_max_segments.bin").read_bytes()
    plan = C.decode_uplink(raw)
    assert len(plan.segments) == C.MAX_SEGMENTS
    expected = (
        C.UPLINK_HEADER_BYTES
        + C.MAX_SEGMENTS * C.UPLINK_SEGMENT_BYTES
        + C.CRC_BYTES
    )
    assert len(raw) == expected, "largest legal uplink is not the expected size"


def test_counter_wrap_vector_actually_wraps(manifest):
    """A decoder that saturates instead of wrapping gets displacement wrong."""
    raw = (VECTORS / "telemetry_counter_wrap.bin").read_bytes()
    frame = C.decode_telemetry(raw)
    first, last = frame.samples[0], frame.samples[-1]
    first_counts = int(round(first.area_time_m2_s * 10_000.0))
    last_counts = int(round(last.area_time_m2_s * 10_000.0))
    assert last_counts < first_counts, "the vector is supposed to have wrapped"
    delta = (last_counts - first_counts) & 0xFFFFFFFF
    assert delta == 600_000, f"wrapped difference should be 600000, got {delta}"


# ---------------------------------------------------------------- reject ---

def test_every_reject_vector_is_refused(manifest):
    """The half that actually catches divergence between implementations."""
    for case in _reject_cases(manifest):
        raw = (VECTORS / case["file"]).read_bytes()
        decode = C.decode_uplink if case["kind"] == "uplink" else C.decode_telemetry
        with pytest.raises(C.ContractError):
            decode(raw)


def test_out_of_bounds_area_is_refused_for_the_right_reason():
    """The safety property spelled out: a malformed uplink must not be able to
    command an area the vehicle cannot physically hold."""
    raw = (VECTORS / "reject_area_above_max.bin").read_bytes()
    with pytest.raises(C.ContractError, match="outside the vehicle's commandable"):
        C.decode_uplink(raw)


def test_future_version_is_refused_before_fields_are_read():
    """A v1 decoder meeting a v2 header must refuse it, not read v2 fields at
    v1 offsets."""
    for name, pattern in (
        ("reject_bad_version.bin", "format_version"),
        ("reject_header_bytes_mismatch.bin", "header_bytes"),
    ):
        raw = (VECTORS / name).read_bytes()
        with pytest.raises(C.ContractError, match=pattern):
            C.decode_uplink(raw)


def test_reject_vectors_fail_for_their_stated_reason_not_incidentally(manifest):
    """Every reject case except the CRC ones carries a valid CRC.

    Otherwise a vector meant to test bounds checking would be caught by the
    CRC first, and a flight decoder that skipped the bounds check entirely
    would still pass.
    """
    import zlib

    for case in _reject_cases(manifest):
        if case["reason"] == "crc_mismatch" or case["reason"] == "length_mismatch":
            continue
        raw = (VECTORS / case["file"]).read_bytes()
        body, crc = raw[:-4], int.from_bytes(raw[-4:], "little")
        assert crc == zlib.crc32(body) & 0xFFFFFFFF, (
            f"{case['file']} has a stale CRC, so it would be rejected for the "
            f"wrong reason and would not test {case['reason']}"
        )
