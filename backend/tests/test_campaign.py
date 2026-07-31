"""Differential-drag avoidance campaigns.

Three groups, matching the three things that could be wrong:

1. **The propagation approach** (the contestable design decision). The
   campaign trajectory is an along-track phase shift of the unmodified SGP4
   ephemeris. These tests hold it to the claims made for it: exact at zero
   modulation, t^2 growth, an analytic piecewise integral that matches a
   brute-force numerical one, and agreement with a B*-scaled SGP4
   propagation — the alternative that was evaluated and rejected.

2. **The planner's feasibility logic**, including that its refusals are
   correct and specific.

3. **The command/telemetry contract's serialisation**, including that every
   message a conforming flight decoder must refuse is in fact refused.
"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from app.astro import atmosphere
from app.astro.drag import (
    DragAuthority, DragSchedule, DragSegment, _along_track, _scaled_bstar_satrec,
    apply_schedule, mean_altitude_km, measure_sgp4_drag_accel, orbital_speed_m_s,
)
from app.astro.propagate import propagate_one, time_grid
from app.astro.tle import parse_tle
from app.campaign import contract as C
from app.campaign import planner, vehicles
from app.core.config import settings
from app.core.db import get_conn, tx

from conftest import ISS_TLE

# Real catalogue objects and a real screened close approach between them,
# captured so these tests are deterministic and need no network. FLOCK 4G-15
# is the steerable asset (vehicle properties in vehicles.json); the secondary
# is a Starlink crossing it at ~11 km/s.
ASSET_NORAD = 62678
SECONDARY_NORAD = 57077
ASSET_TLE = (
    "1 62678U 25009BX  26207.48166227  .00011780  00000+0  40613-3 0  9991",
    "2 62678  97.4010 289.1928 0005630 160.4847 199.6610 15.30140473142552",
)
SECONDARY_TLE = (
    "1 57077U 23088AF  26207.55410424 -.00000852  00000+0 -21433-4 0  9992",
    "2 57077  43.0044  32.2569 0001172 256.8794 103.1927 15.27577643171898",
)
EVENT_TCA = datetime(2026, 7, 29, 16, 16, 39, tzinfo=timezone.utc)
# Pinned "now" so the test is independent of the wall clock forever.
PLAN_NOW = datetime(2026, 7, 27, 12, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def iss():
    return parse_tle(*ISS_TLE, "ISS")


@pytest.fixture
def authority(iss):
    accel, residual = measure_sgp4_drag_accel(iss)
    return DragAuthority(accel, "sgp4_bstar", accel, None, residual)


# =====================================================================
# 1. The propagation approach
# =====================================================================

def test_drag_authority_is_measurable_and_fits_t_squared(iss):
    """B* finite differencing recovers a nominal drag acceleration, and the
    along-track divergence really is a t^2 law."""
    result = measure_sgp4_drag_accel(iss)
    assert result is not None
    accel, residual = result
    assert 1e-9 < accel < 1e-5          # plausible LEO drag deceleration
    assert residual < 0.01              # t^2 fits to better than 1%


def test_drag_authority_is_linear_in_area_ratio(iss):
    """Piecewise superposition is only valid because the perturbation is
    linear in the area ratio. Verify that directly."""
    base, _ = measure_sgp4_drag_accel(iss, ratio=2.0)
    for ratio in (1.5, 3.0, 5.0):
        accel, _ = measure_sgp4_drag_accel(iss, ratio=ratio)
        # accel is already normalised by (ratio - 1), so it must be constant
        assert accel == pytest.approx(base, rel=0.01)


def test_negative_or_zero_bstar_has_no_drag_signal(iss):
    """Objects whose fitted B* is non-positive carry no usable drag signal;
    the planner must fall back rather than invent one."""
    import dataclasses
    zero = dataclasses.replace(iss, bstar=0.0)
    assert measure_sgp4_drag_accel(zero) is None


def test_zero_modulation_reproduces_the_nominal_trajectory_exactly(iss, authority):
    """The headline property of the phase-shift representation: commanding
    no modulation returns the original object, so the nominal trajectory is
    reproduced identically rather than to some tolerance."""
    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 3 * 86400, 1.0),))
    assert schedule.is_null()
    assert apply_schedule(iss, schedule, authority) is iss
    assert schedule.displacement_m(3 * 86400.0, authority.accel_nominal_m_s2) == 0.0


def test_displacement_grows_as_time_squared(iss, authority):
    """s = 1.5 * da * t^2, so doubling the time quadruples the shift."""
    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 6 * 86400, 2.0),))
    a = authority.accel_nominal_m_s2
    s1 = schedule.displacement_m(86400.0, a)
    s2 = schedule.displacement_m(2 * 86400.0, a)
    s4 = schedule.displacement_m(4 * 86400.0, a)
    assert s2 / s1 == pytest.approx(4.0, rel=1e-6)
    assert s4 / s1 == pytest.approx(16.0, rel=1e-6)
    # and the sign convention: extra area -> extra drag -> lower orbit ->
    # faster -> the vehicle ends up AHEAD of nominal.
    assert s1 > 0


def test_reducing_area_pushes_the_vehicle_behind(iss, authority):
    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 2 * 86400, 0.5),))
    assert schedule.displacement_m(2 * 86400.0, authority.accel_nominal_m_s2) < 0


def test_piecewise_integral_matches_brute_force(iss, authority):
    """The analytic piecewise double integral against a dumb numerical one.
    This is the part most likely to be silently wrong."""
    segs = (DragSegment(0, 18 * 3600, 3.0),
            DragSegment(18 * 3600, 30 * 3600, 1.0),      # coast at nominal
            DragSegment(30 * 3600, 48 * 3600, 0.4))
    schedule = DragSchedule(iss.epoch, 1.0, segs)
    a = authority.accel_nominal_m_s2

    t = np.linspace(0.0, 96 * 3600.0, 200_001)
    da = np.zeros_like(t)
    for seg in segs:
        mask = (t >= seg.start_s) & (t < seg.end_s)
        da[mask] = a * (seg.area_m2 - 1.0)
    dt = t[1] - t[0]
    rate = 3.0 * np.cumsum(da) * dt
    disp = np.cumsum(rate) * dt

    for hours in (12, 24, 36, 48, 72, 96):
        i = int(np.searchsorted(t, hours * 3600.0))
        assert schedule.displacement_m(hours * 3600.0, a) == pytest.approx(
            disp[i], rel=2e-3
        )


def test_drift_persists_after_the_schedule_ends(iss, authority):
    """Once accumulated, the along-track rate does not go away — which is
    why acting early is worth so much more than acting late."""
    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 24 * 3600, 2.0),))
    a = authority.accel_nominal_m_s2
    end = schedule.displacement_m(24 * 3600.0, a)
    later = schedule.displacement_m(48 * 3600.0, a)
    much_later = schedule.displacement_m(72 * 3600.0, a)
    assert later > end
    # after the schedule stops, growth is linear: equal increments per day
    assert (much_later - later) == pytest.approx(later - end, rel=1e-6)


def test_phase_shift_matches_a_bstar_scaled_sgp4_propagation(iss, authority):
    """The decisive comparison against the alternative that was rejected.

    A constant 2x-area campaign is exactly what scaling B* by 2 represents,
    and for a *constant* schedule the B* route needs no element inversion,
    so it is a legitimate independent reference. The phase-shift trajectory
    must reproduce it to well inside the surrounding uncertainty; the
    residual is the deliberately unmodelled radial decay term.
    """
    horizon_s = 3 * 86400.0
    jd, fr, dts = time_grid(iss.epoch, horizon_s, 900.0)
    _, r_nom, v_nom = propagate_one(iss.satrec, jd, fr)

    reference = _scaled_bstar_satrec(iss.satrec, 2.0)
    _, r_ref, _ = propagate_one(reference, jd, fr)
    s_ref_km = _along_track(r_nom, v_nom, r_ref)

    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, horizon_s, 2.0),))
    planned = apply_schedule(iss, schedule, authority)
    _, r_plan, _ = propagate_one(planned.satrec, jd, fr)

    total_shift_km = abs(s_ref_km[-1])
    assert total_shift_km > 5.0                     # a real, useful displacement

    # the analytic displacement law agrees with what SGP4's own drag does
    modelled = schedule.displacement_m(horizon_s, authority.accel_nominal_m_s2) / 1000.0
    assert modelled == pytest.approx(s_ref_km[-1], rel=0.01)

    # and the resulting trajectory agrees in three dimensions
    error_km = np.linalg.norm(r_plan - r_ref, axis=1)
    assert error_km.max() / total_shift_km < 0.01   # under 1% of the displacement


def test_bstar_perturbation_is_almost_purely_along_track(iss):
    """The premise of representing a campaign as a phase shift at all."""
    jd, fr, _ = time_grid(iss.epoch, 3 * 86400.0, 900.0)
    _, r_nom, v_nom = propagate_one(iss.satrec, jd, fr)
    _, r_ref, _ = propagate_one(_scaled_bstar_satrec(iss.satrec, 2.0), jd, fr)

    delta = r_ref - r_nom
    along = _along_track(r_nom, v_nom, r_ref)
    off_track = np.linalg.norm(delta, axis=1) ** 2 - along**2
    off_track = np.sqrt(np.clip(off_track, 0.0, None))
    assert off_track[-1] / abs(along[-1]) < 0.02


def test_shim_only_changes_sampling_time_not_the_underlying_orbit(iss, authority):
    """The shim must leave every element the uncertainty model reads alone —
    a plan changes where the vehicle will be, not what is known about it."""
    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 86400, 2.0),))
    planned = apply_schedule(iss, schedule, authority)
    for field in ("norad_id", "epoch", "perigee_alt_km", "apogee_alt_km",
                  "ecc", "bstar", "sma_km", "incl_deg"):
        assert getattr(planned, field) == getattr(iss, field)


def test_screening_chain_is_imported_not_reimplemented():
    """The seam this whole feature rests on: the planner must score plans
    with the same functions live screening uses."""
    from app.services import screening

    assert planner._refine_window is screening._refine_window
    assert planner._build_event is screening._build_event


# =====================================================================
# 2. Atmosphere and vehicle properties
# =====================================================================

def test_density_decreases_monotonically_with_altitude():
    prev = float("inf")
    for alt in range(150, 1000, 25):
        rho = atmosphere.density_kg_m3(alt)
        assert rho < prev
        prev = rho


def test_solar_activity_response_is_large_and_asymmetric():
    """Density at 400 km spans an order of magnitude over a solar cycle, and
    the response is lopsided — a symmetric multiplier cannot reproduce it."""
    quiet = atmosphere.density_kg_m3(400, 70, 71, 5)
    mid = atmosphere.density_kg_m3(400, 140, 140, 9)
    active = atmosphere.density_kg_m3(400, 220, 215, 9)
    assert quiet < mid < active
    assert 4.0 < active / quiet < 40.0
    assert (active / mid) < (mid / quiet)          # the asymmetry itself


def test_geomagnetic_storm_roughly_doubles_density_at_400km():
    quiet = atmosphere.density_kg_m3(400, 140, 140, 4)
    storm = atmosphere.density_kg_m3(400, 140, 140, 100)
    assert 1.5 < storm / quiet < 3.0


def test_density_matches_the_tracking_derived_anchor(iss):
    """Cross-check against something that is not another model: SGP4's B*
    for a real ISS TLE is fitted to observed decay, so the drag acceleration
    it produces back-solves to a density at that altitude and epoch."""
    accel, _ = measure_sgp4_drag_accel(iss)
    speed = orbital_speed_m_s(iss)
    cd_area_over_mass = 0.0079                     # ISS, ~1500 m^2 / 420 t
    implied = 2.0 * accel / (cd_area_over_mass * speed**2)
    # December 2019 was deep solar minimum
    modelled = atmosphere.density_kg_m3(mean_altitude_km(iss), 70, 71, 5)
    assert modelled == pytest.approx(implied, rel=0.35)


def test_scale_height_is_sane():
    for alt in (300, 400, 500, 600):
        assert 20.0 < atmosphere.scale_height_km(alt) < 120.0


def test_vehicle_properties_load_and_validate():
    loaded = vehicles.load_vehicles()
    assert ASSET_NORAD in loaded
    v = loaded[ASSET_NORAD]
    assert v.area_min_m2 < v.area_nominal_m2 < v.area_max_m2
    assert v.area_for_level(0.0) == v.area_min_m2
    assert v.area_for_level(1.0) == v.area_max_m2
    assert v.clamp_area(99.0) == v.area_max_m2
    # the declared nominal area must stay consistent with the object's own
    # fitted B*, or the two drag estimates are describing different vehicles
    assert 0.010 < v.cd_area_over_mass_nominal < 0.030


def test_assets_without_vehicle_properties_are_explicitly_not_steerable():
    assert vehicles.for_asset(25544) is None            # ISS
    reason = vehicles.reason_not_steerable(25544)
    assert "vehicle properties" in reason
    assert "25544" in reason


# =====================================================================
# 3. The planner's feasibility logic
# =====================================================================

def _seed_event(tca=EVENT_TCA, asset_norad=ASSET_NORAD):
    """Insert the captured real encounter into the throwaway test DB."""
    with tx() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO watchlist (norad_id, label, added_at)"
            " VALUES (?,?,?)", (asset_norad, "TEST ASSET", PLAN_NOW.isoformat()))
        for norad, (l1, l2) in ((ASSET_NORAD, ASSET_TLE), (SECONDARY_NORAD, SECONDARY_TLE)):
            tle = parse_tle(l1, l2)
            conn.execute(
                "INSERT OR REPLACE INTO tle_current (norad_id, name, epoch, line1, line2)"
                " VALUES (?,?,?,?,?)",
                (norad, f"OBJ {norad}", tle.epoch.isoformat(), l1, l2))
            # Both are payloads in SATCAT, and hard-body radius is derived
            # from object type — without this the secondary would be sized as
            # debris and every Pc here would be a different number from the
            # one live screening produced.
            conn.execute(
                "INSERT OR REPLACE INTO objects (norad_id, name, object_type)"
                " VALUES (?,?,?)", (norad, f"OBJ {norad}", "PAYLOAD"))
        cur = conn.execute(
            """INSERT INTO conjunctions (asset_norad, object_norad, tca, miss_km,
                   rel_speed_kms, pc, sigma_asset, sigma_object, geometry, hbr_m,
                   created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (asset_norad, SECONDARY_NORAD, tca.isoformat(), 1.4187, 10.78,
             4.0615e-06, "[0.4,16.5,0.3]", "[0.4,14.8,0.3]", "{}", 10.0,
             PLAN_NOW.isoformat()))
        return cur.lastrowid


def test_refuses_assets_without_vehicle_properties():
    conj_id = _seed_event(asset_norad=25544)        # ISS: massive, has thrusters
    plan = planner.plan_campaign(conj_id, now=PLAN_NOW)
    assert plan["status"] == "not_steerable"
    assert "vehicle properties" in plan["reason"]
    assert plan["schedule"] is None
    assert plan["data_source"] == "campaign_plan"


def test_refuses_when_the_encounter_is_already_past():
    conj_id = _seed_event()
    plan = planner.plan_campaign(conj_id, now=EVENT_TCA + timedelta(hours=1))
    assert plan["status"] == "infeasible"
    assert "past" in plan["reason"]


def test_refuses_when_lead_time_is_too_short():
    """Displacement grows as t^2, so a few hours of warning buys nothing."""
    conj_id = _seed_event()
    plan = planner.plan_campaign(conj_id, now=EVENT_TCA - timedelta(hours=2))
    assert plan["status"] == "infeasible"
    assert "lead time" in plan["reason"]
    assert plan["lead_hours"] == pytest.approx(2.0, abs=0.01)


def test_certification_requires_beating_the_position_uncertainty():
    """The test that stops a plan from 'succeeding' while real risk is
    unchanged. A displacement smaller than the pair's combined along-track
    uncertainty only slides the asset around inside its own error ellipse."""
    def evaluation(displacement, sigma, sigma_along, pc_worst, miss_worst):
        ev = planner._Evaluation(
            schedule=None, displacement_km=displacement, sigma_km=sigma,
            pc=pc_worst, miss_km=miss_worst, tca=EVENT_TCA, pc_worst=pc_worst,
            miss_worst=miss_worst, budget=None,
            event={"sigma_asset": json.dumps([0.4, sigma_along, 0.3]),
                   "sigma_object": json.dumps([0.0, 0.0, 0.0])})
        return ev

    baseline = evaluation(0.0, 0.0, 20.0, 1e-5, 1.0)

    # displacement inside its own error bars
    bad = evaluation(10.0, 6.0, 5.0, 1e-9, 50.0)
    assert planner._certification_failure(baseline, bad, 2.0) == "inside_own_error_bars"

    # displacement smaller than what is already unknown
    bad = evaluation(10.0, 2.0, 30.0, 1e-9, 50.0)
    assert planner._certification_failure(baseline, bad, 2.0) == \
        "smaller_than_position_uncertainty"

    # alert gate not cleared in the worst case
    bad = evaluation(50.0, 5.0, 10.0, 1e-3, 50.0)
    assert planner._certification_failure(baseline, bad, 2.0) == "gate_not_cleared"

    # worse than doing nothing: the campaign's own uncertainty widens the
    # covariance and, in the near-deterministic tail, raises Pc
    bad = evaluation(50.0, 5.0, 10.0, 5e-5, 50.0)
    assert planner._certification_failure(baseline, bad, 2.0) == "pc_increased"

    good = evaluation(50.0, 5.0, 10.0, 1e-9, 50.0)
    assert planner._certification_failure(baseline, good, 2.0) is None


def test_end_to_end_plan_against_a_real_screened_event():
    """The worked example: a real close approach between two real catalogue
    objects, planned through the unmodified screening chain."""
    conj_id = _seed_event()
    plan = planner.plan_campaign(conj_id, now=PLAN_NOW)

    assert plan["status"] in ("certified", "infeasible")
    assert plan["data_source"] == "campaign_plan"

    # the baseline must be recomputed from current TLEs, not taken from the
    # stored screening row, or before/after is not a like-for-like comparison
    assert plan["baseline"]["source"] == "recomputed_from_current_tles"

    if plan["status"] != "certified":
        pytest.skip(f"no certified plan for this event: {plan['reason']}")

    # displacement clears both error bars it has to clear
    assert abs(plan["displacement_km"]) >= (
        settings.campaign_margin_sigma * plan["displacement_sigma_km"])
    assert abs(plan["displacement_km"]) >= plan["sigma_alongtrack_combined_km"]

    # risk actually went down, worst case included
    assert plan["pc_after"] < plan["pc_before"]
    assert plan["pc_after_pessimistic"] <= plan["pc_before"]
    assert plan["miss_after_km"] > plan["miss_before_km"]
    assert plan["miss_after_pessimistic_km"] > settings.miss_alert_km

    # a decision deadline exists and lies between now and TCA
    deadline = datetime.fromisoformat(plan["decision_by"])
    assert PLAN_NOW <= deadline < EVENT_TCA

    # acting later is never better than acting now, and once the window
    # closes it stays closed — displacement grows as t^2, so feasibility is
    # monotone in lead time rather than patchy
    curve = plan["decision_curve"]
    assert curve[0]["certified"] is True
    assert curve[-1]["certified"] is False
    certified_flags = [row["certified"] for row in curve]
    assert certified_flags == sorted(certified_flags, reverse=True)

    # the worked example in the README quotes these; keep the two in step
    assert plan["displacement_km"] == pytest.approx(39.4, abs=1.5)
    assert plan["pc_before"] == pytest.approx(4.06e-06, rel=0.05)
    assert plan["pc_after"] < plan["pc_before"] / 3
    assert plan["lead_hours"] == pytest.approx(52.3, abs=0.2)
    assert (EVENT_TCA - deadline).total_seconds() / 3600 == pytest.approx(43.6, abs=2.0)

    # displacement accumulates monotonically through the campaign
    disp = [row["displacement_km"] for row in plan["timeline"]]
    assert disp == sorted(disp)
    assert disp[0] == 0.0

    # the schedule is commandable
    uplink = planner.build_uplink(plan, 1)
    assert C.decode_uplink(uplink.encode()) == uplink


def test_plan_is_persisted_with_its_provenance():
    conj_id = _seed_event()
    plan = planner.plan_and_save(conj_id, progress=lambda m: None)
    row = get_conn().execute(
        "SELECT * FROM campaigns WHERE id=?", (plan["id"],)).fetchone()
    assert row["data_source"] == "campaign_plan"
    assert row["status"] == plan["status"]
    assert row["plan_id"] == 1
    # plan ids increase per asset, which is what the uplink replay check uses
    second = planner.plan_and_save(conj_id, progress=lambda m: None)
    assert get_conn().execute(
        "SELECT plan_id FROM campaigns WHERE id=?", (second["id"],)
    ).fetchone()["plan_id"] == 2


def test_model_validity_bound_rejects_campaigns_that_move_the_orbit_too_far(iss):
    """The linearised model assumes constant drag acceleration. A campaign
    that lowers the orbit by more than a scale height invalidates that."""
    accel = 3e-5                                    # deliberately extreme
    authority = DragAuthority(accel, "sgp4_bstar", accel, None, 0.0)
    schedule = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 7 * 86400, 4.0),))
    conditions = {"f107": 140.0, "f107_81": 140.0, "ap": 9.0}
    error = planner._validity_error(iss, authority, schedule, 7 * 86400.0, conditions)
    assert error is not None
    assert "scale height" in error

    gentle = DragSchedule(iss.epoch, 1.0, (DragSegment(0, 6 * 3600, 1.05),))
    assert planner._validity_error(
        iss, authority, gentle, 6 * 3600.0, conditions) is None


# =====================================================================
# 4. The command and telemetry contract
# =====================================================================

def _plan(**overrides) -> C.UplinkPlan:
    base = dict(
        satellite_id=ASSET_NORAD, plan_id=7,
        epoch=datetime(2026, 7, 28, tzinfo=timezone.utc),
        valid_from_s=0, valid_until_s=3 * 86400,
        area_min_m2=0.020, area_max_m2=0.100, safe_area_m2=0.038,
        segments=(C.UplinkSegment(0, 18 * 3600, 0.100),
                  C.UplinkSegment(18 * 3600, 12 * 3600, 0.020)),
        supersedes=6,
    )
    base.update(overrides)
    return C.UplinkPlan(**base)


def test_uplink_round_trip_is_exact_and_compact():
    plan = _plan()
    raw = plan.encode()
    assert raw[:4] == b"DRGC"
    assert len(raw) == (C.UPLINK_HEADER_BYTES + 2 * C.UPLINK_SEGMENT_BYTES
                        + C.CRC_BYTES)
    assert C.decode_uplink(raw) == plan
    # a full 16-segment plan still fits in a small uplink
    full = _plan(segments=tuple(
        C.UplinkSegment(i * 3600, 3600, 0.05) for i in range(C.MAX_SEGMENTS)))
    assert len(full.encode()) < 256


def test_uplink_records_stay_naturally_aligned():
    """Flight software casts into a packed struct; sizes must stay multiples
    of four so segment fields never land on an unaligned offset."""
    assert C.UPLINK_HEADER_BYTES % 4 == 0
    assert C.UPLINK_SEGMENT_BYTES % 4 == 0
    assert C.TELEMETRY_HEADER_BYTES % 4 == 0
    assert C.TELEMETRY_SAMPLE_BYTES % 4 == 0


def test_corrupted_uplink_is_rejected_by_crc():
    raw = bytearray(_plan().encode())
    raw[50] ^= 0x01
    with pytest.raises(C.ContractError, match="CRC"):
        C.decode_uplink(bytes(raw))


def test_uplink_cannot_command_a_physically_impossible_area():
    """The safety property: a corrupted or hostile area value can never ask
    for an attitude the vehicle cannot hold."""
    with pytest.raises(C.ContractError, match="commandable range"):
        _plan(segments=(C.UplinkSegment(0, 3600, 5.0),)).encode()
    with pytest.raises(C.ContractError, match="commandable range"):
        _plan(segments=(C.UplinkSegment(0, 3600, 0.001),)).encode()
    # and the wire type itself bounds it: u16 centimetres squared
    with pytest.raises(C.ContractError, match="representable"):
        C._m2_to_cm2(100.0)


def test_uplink_rejects_malformed_schedules():
    with pytest.raises(C.ContractError, match="overlaps"):
        _plan(segments=(C.UplinkSegment(0, 7200, 0.05),
                        C.UplinkSegment(3600, 7200, 0.05))).encode()
    with pytest.raises(C.ContractError, match="past valid_until_s"):
        _plan(valid_until_s=3600,
              segments=(C.UplinkSegment(0, 7200, 0.05),)).encode()
    with pytest.raises(C.ContractError, match="MIN_SEGMENT_S"):
        _plan(segments=(C.UplinkSegment(0, 5, 0.05),)).encode()
    with pytest.raises(C.ContractError, match="MAX_SEGMENTS"):
        _plan(segments=tuple(C.UplinkSegment(i * 3600, 1800, 0.05)
                             for i in range(C.MAX_SEGMENTS + 1))).encode()
    with pytest.raises(C.ContractError, match="validity window"):
        _plan(valid_from_s=100, valid_until_s=50, segments=()).encode()
    with pytest.raises(C.ContractError, match="MAX_CAMPAIGN_S"):
        _plan(valid_until_s=40 * 86400, segments=()).encode()
    with pytest.raises(C.ContractError, match="safe area"):
        _plan(safe_area_m2=0.5, segments=()).encode()


def test_uplink_rejects_wrong_magic_and_unknown_versions():
    raw = bytearray(_plan().encode())
    bad_magic = bytearray(raw)
    bad_magic[0:4] = b"XXXX"
    with pytest.raises(C.ContractError, match="magic"):
        C.decode_uplink(bytes(bad_magic))

    # A future, longer header must be refused outright rather than read at
    # v1 offsets — this is what header_bytes is on the wire for.
    bad_header = bytearray(raw)
    bad_header[6:8] = (64).to_bytes(2, "little")
    with pytest.raises(C.ContractError, match="header_bytes"):
        C.decode_uplink(bytes(bad_header))

    bad_version = bytearray(raw)
    bad_version[4:6] = (99).to_bytes(2, "little")
    with pytest.raises(C.ContractError, match="format_version"):
        C.decode_uplink(bytes(bad_version))


def test_truncated_uplink_is_rejected():
    raw = _plan().encode()
    with pytest.raises(C.ContractError):
        C.decode_uplink(raw[:-4])
    with pytest.raises(C.ContractError):
        C.decode_uplink(raw[:10])


def test_plan_ids_must_increase_so_a_replayed_uplink_is_refused():
    plan = _plan(plan_id=7)
    assert C.accepts_plan(None, plan) is True
    assert C.accepts_plan(6, plan) is True
    assert C.accepts_plan(7, plan) is False          # replay
    assert C.accepts_plan(9, plan) is False          # stale


def test_cancel_is_an_ordinary_plan_with_no_segments():
    cancel = C.cancel_plan(ASSET_NORAD, 8, supersedes=7,
                           epoch=datetime(2026, 7, 28, tzinfo=timezone.utc),
                           safe_area_m2=0.038, area_min_m2=0.020, area_max_m2=0.100)
    decoded = C.decode_uplink(cancel.encode())
    assert decoded.is_cancel
    assert decoded.segments == ()
    assert decoded.supersedes == 7
    assert C.accepts_plan(7, decoded) is True
    with pytest.raises(C.ContractError, match="CANCEL"):
        _plan(flags=C.FLAG_CANCEL).encode()


def test_deadman_expiry_outlives_the_last_segment():
    """A lost link must not strand the vehicle in a high-drag attitude."""
    plan = _plan()
    assert plan.valid_until_s > max(s.end_s for s in plan.segments)
    assert plan.safe_area_m2 <= plan.area_max_m2


def test_telemetry_round_trip():
    frame = C.TelemetryFrame(
        ASSET_NORAD, 7, datetime(2026, 7, 28, tzinfo=timezone.utc),
        C.STATUS_NOMINAL, 0,
        (C.TelemetrySample(0, 0.1, 0.098, 0.0, 0, C.STATUS_ACQUIRING),
         C.TelemetrySample(3600, 0.1, 0.1, 360.0, 0, C.STATUS_NOMINAL),
         C.TelemetrySample(7200, 0.1, 0.05, 540.0, 1, C.STATUS_DEGRADED)))
    raw = frame.encode()
    assert raw[:4] == b"DRGT"
    assert C.decode_telemetry(raw) == frame

    corrupt = bytearray(raw)
    corrupt[40] ^= 0xFF
    with pytest.raises(C.ContractError, match="CRC"):
        C.decode_telemetry(bytes(corrupt))

    with pytest.raises(C.ContractError, match="increase"):
        C.TelemetryFrame(1, 1, datetime(2026, 7, 28, tzinfo=timezone.utc),
                         samples=(C.TelemetrySample(10, 0.05, 0.05, 0.0),
                                  C.TelemetrySample(10, 0.05, 0.05, 1.0))).encode()


def _telemetry_for(plan: C.UplinkPlan, fraction: float) -> C.TelemetryFrame:
    """Vehicle flies `fraction` of the commanded area at every sample."""
    samples, cumulative = [], 0.0
    step = 3600
    for k in range(0, 30):
        t = k * step
        commanded = next((s.area_m2 for s in plan.segments
                          if s.start_s <= t < s.end_s), plan.safe_area_m2)
        achieved = round(commanded * fraction, 4)
        # The counter reports area-time accumulated *before* this sample, so
        # differencing two samples covers exactly the span between them.
        # Segment boundaries fall on sample boundaries here, so this left sum
        # is exact rather than approximate.
        samples.append(C.TelemetrySample(t, commanded, achieved, cumulative, 0))
        cumulative += achieved * step
    return C.TelemetryFrame(plan.satellite_id, plan.plan_id, plan.epoch,
                            C.STATUS_NOMINAL, 0, tuple(samples))


def test_divergence_is_measured_on_the_area_time_integral():
    """Displacement depends on the integral of area over time and nothing
    else, so that is what the ground compares."""
    plan = _plan()
    on_plan = C.evaluate_divergence(plan, _telemetry_for(plan, 1.0))
    assert on_plan["verdict"] == "on_plan"
    assert on_plan["ratio"] == pytest.approx(1.0, abs=0.02)

    short = C.evaluate_divergence(plan, _telemetry_for(plan, 0.6))
    assert short["verdict"] == "diverged"
    assert short["ratio"] == pytest.approx(0.6, abs=0.02)
    assert "re-plan" in short["reason"] or "recomputed" in short["reason"]

    # telemetry for a different plan is a divergence, not a comparison
    other = _telemetry_for(plan, 1.0)
    wrong = C.TelemetryFrame(other.satellite_id, 999, other.epoch,
                             other.status, other.flags, other.samples)
    assert C.evaluate_divergence(plan, wrong)["verdict"] == "diverged"

    empty = C.TelemetryFrame(plan.satellite_id, plan.plan_id, plan.epoch)
    assert C.evaluate_divergence(plan, empty)["verdict"] == "no_data"


def test_cumulative_counter_difference_survives_u32_wraparound():
    """The counter is allowed to wrap; differencing in u32 keeps it correct."""
    plan = _plan()
    span = 3600
    # start just below the wrap point
    start = (2**32 - 1000) / 10_000.0
    commanded = plan.segments[0].area_m2
    end = start + commanded * span
    frame = C.TelemetryFrame(
        plan.satellite_id, plan.plan_id, plan.epoch, C.STATUS_NOMINAL, 0,
        (C.TelemetrySample(0, commanded, commanded, start, 0),
         C.TelemetrySample(span, commanded, commanded, end, 0)))
    decoded = C.decode_telemetry(frame.encode())
    result = C.evaluate_divergence(plan, decoded)
    assert result["achieved_area_time_m2_s"] == pytest.approx(commanded * span, rel=1e-6)
    assert result["verdict"] == "on_plan"
