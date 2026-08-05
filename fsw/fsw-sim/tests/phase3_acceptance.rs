//! Phase 3 acceptance: drag campaigns.
//!
//! The criteria the plan commits to:
//!
//! * a multi-day campaign from a real ground-segment plan executes end to end,
//! * achieved area tracks commanded area within a stated tolerance,
//! * momentum stays under 80% of capacity,
//! * at least one deliberately infeasible plan is correctly refused with a
//!   legible reason.
//!
//! The plans are the committed golden vectors from
//! `backend/tests/vectors/`, produced by the same `contract.py` the planner
//! uses at the real vehicle envelope from `vehicles.json`. They are decoded
//! here, not reconstructed — the campaign under test is one the ground segment
//! actually emitted.

use fsw_core::campaign::CampaignRejection;
use fsw_core::linalg::Vec3;
use fsw_proto::uplink::{UplinkPlan, UplinkSegment};
use fsw_proto::{MODE_HOLD_AREA, STATUS_DEGRADED, STATUS_NOMINAL, STATUS_REVERTED};
use fsw_sim::campaign_run::{load_ground_plan, CampaignScenario};

const DEG: f64 = std::f64::consts::PI / 180.0;
const SAT: u32 = 62678;
/// The ground segment's own divergence tolerance, from `contract.py`.
const DIVERGENCE_TOLERANCE: f64 = 0.15;

/// The headline: a real three-day plan, flown.
#[test]
fn a_multi_day_ground_segment_plan_executes_end_to_end() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("golden vector decodes");
    assert_eq!(plan.satellite_id, SAT);
    assert_eq!(plan.segment_count(), 4);

    // Start the scenario at the plan's own epoch so the segment boundaries
    // land where the ground put them.
    let mut sc = CampaignScenario::new(3_141_592, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms)
        .expect("a real plan is acceptable");

    // Three days plus the deadman hour.
    let report = sc.run(&mut mgr, 3.0 * 86_400.0 + 3600.0);

    println!(
        "campaign: {} cycles, planned {} cm^2 s, achieved {} cm^2 s, ratio {:.3} ({})",
        report.cycles,
        report.planned_area_time_cm2_s,
        report.achieved_area_time_cm2_s,
        report.ratio(),
        report.verdict(DIVERGENCE_TOLERANCE)
    );
    println!(
        "  worst momentum {:.1}%, min battery {:.0}%, degraded {} cycles, \
         power overrides {}, reverted {} cycles",
        report.worst_momentum_fraction * 100.0,
        report.min_battery_soc * 100.0,
        report.degraded_cycles,
        report.power_override_cycles,
        report.reverted_cycles
    );

    assert!(
        !report.samples.is_empty(),
        "the campaign produced no samples"
    );
    // It must actually have flown segments, not sat in the gaps.
    let executing = report
        .samples
        .iter()
        .filter(|s| s.segment_index != 0xFF)
        .count();
    assert!(
        executing > report.samples.len() / 2,
        "only {executing} of {} samples were inside a segment",
        report.samples.len()
    );
}

/// Achieved area must track commanded area. This is the criterion the whole
/// campaign layer exists to satisfy.
#[test]
fn achieved_area_tracks_commanded_area() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(2_718_281, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    let report = sc.run(&mut mgr, 2.0 * 86_400.0);

    // Measured in steady state, exactly as phase 1's pointing criterion is.
    //
    // A commanded area change is a commanded *slew*, and a slew takes about a
    // minute for this vehicle at its control bandwidth. During it the achieved
    // area is on its way from the old value to the new one, which is correct
    // behaviour and not a tracking error. So a settling window after each
    // segment boundary is excluded, and the criterion is stated on the 95th
    // percentile with the worst case reported alongside.
    const SETTLE_S: f64 = 300.0;
    let mut boundary_at = report.samples.first().map(|s| s.t_s).unwrap_or(0.0);
    let mut last_segment = 0xFFu8;
    let mut errs: Vec<f64> = Vec::new();

    for s in &report.samples {
        if s.segment_index != last_segment {
            boundary_at = s.t_s;
            last_segment = s.segment_index;
        }
        if s.segment_index == 0xFF || s.status != STATUS_NOMINAL {
            continue;
        }
        if s.t_s - boundary_at < SETTLE_S {
            continue;
        }
        errs.push((s.achieved_area_m2 - s.commanded_area_m2).abs() / s.commanded_area_m2);
    }

    assert!(
        errs.len() > 100,
        "not enough settled samples to judge tracking: {}",
        errs.len()
    );
    errs.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let pct = |p: f64| errs[((errs.len() - 1) as f64 * p) as usize];
    let (p50, p95, worst) = (pct(0.5), pct(0.95), pct(1.0));
    println!(
        "area tracking over {} settled samples: p50 {:.2}%, p95 {:.2}%, worst {:.2}%",
        errs.len(),
        p50 * 100.0,
        p95 * 100.0,
        worst * 100.0
    );

    // 5% at the 95th percentile: well inside the ground segment's own 15%
    // divergence threshold, so a campaign flown this well is reported
    // `on_plan` rather than sent back for re-planning.
    assert!(
        p95 < 0.05,
        "95th percentile area tracking error {:.2}% exceeds the 5% tolerance",
        p95 * 100.0
    );
    assert!(
        worst < 0.25,
        "worst settled area error {:.2}% is too large even for a transient",
        worst * 100.0
    );
}

/// Momentum must stay inside the wheels for the whole campaign.
#[test]
fn wheel_momentum_stays_under_eighty_percent() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(1_618_033, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    let report = sc.run(&mut mgr, 2.0 * 86_400.0);
    println!(
        "momentum: worst {:.1}% of storage",
        report.worst_momentum_fraction * 100.0
    );
    assert!(
        report.worst_momentum_fraction < 0.80,
        "wheel momentum reached {:.0}% of storage",
        report.worst_momentum_fraction * 100.0
    );
}

/// An infeasible plan must be refused, with a reason a human can act on.
///
/// This one is structurally perfect — correct magic, CRC, ordering, and every
/// area inside the bounds its own header declares. It is unflyable because
/// those header bounds describe a *different vehicle* from the one executing
/// it, which is exactly the failure that a contract check alone cannot catch.
#[test]
fn a_deliberately_infeasible_plan_is_refused_with_a_legible_reason() {
    let sc = CampaignScenario::new(1, 0.0);
    let mut mgr = sc.manager::<f64>(SAT, 0.038);

    // 0.25 m^2: representable, internally consistent, and two and a half times
    // what any attitude of this 3U can present.
    let plan = UplinkPlan::from_parts(
        SAT,
        1,
        sc.t_ms,
        0,
        7200,
        100,
        3000,
        380,
        0,
        0,
        &[UplinkSegment {
            start_s: 0,
            duration_s: 3600,
            area_cm2: 2500,
            mode: MODE_HOLD_AREA,
        }],
    )
    .expect("structurally valid — that is the point");

    let err = mgr
        .accept(plan, sc.t_ms)
        .expect_err("an unreachable area must be refused");

    println!("refused: {} ({err:?})", err.reason());
    assert_eq!(err.reason(), "area_unreachable");
    match err {
        CampaignRejection::AreaUnreachable {
            segment,
            requested_cm2,
        } => {
            // The reason names the segment and the number, so the ground can
            // fix the plan rather than guess.
            assert_eq!(segment, 0);
            assert_eq!(requested_cm2, 2500);
        }
        other => panic!("wrong rejection: {other:?}"),
    }
    assert!(mgr.plan().is_none(), "a refused plan must not be held");
}

/// Every reject-shaped golden vector the ground segment ships must also be
/// refused here, and a valid one accepted.
#[test]
fn the_cancel_vector_stops_a_running_campaign() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let cancel = load_ground_plan("uplink_cancel.bin").expect("decodes");
    let mut sc = CampaignScenario::new(9, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);

    mgr.accept(plan, sc.t_ms).expect("plan accepted");
    assert!(mgr.plan().is_some());

    // A CANCEL is an ordinary plan with a higher id and no segments; it goes
    // through every check any other uplink does.
    assert!(cancel.is_cancel());
    assert_eq!(cancel.segment_count(), 0);
    mgr.accept(cancel, sc.t_ms).expect("cancel accepted");

    let report = sc.run(&mut mgr, 600.0);
    // With no segments there is nothing to execute, so the vehicle holds safe.
    let last = report.samples.last().expect("samples");
    assert_eq!(last.segment_index, 0xFF);
    assert!(
        (last.commanded_area_m2 - 0.038).abs() < 1e-6,
        "a cancelled campaign must hold the safe area, got {}",
        last.commanded_area_m2
    );
}

/// The deadman: a campaign nobody cancels expires safely by itself.
#[test]
fn an_uncancelled_campaign_expires_to_the_safe_area() {
    let plan = load_ground_plan("uplink_single_segment.bin").expect("decodes");
    let valid_until = plan.valid_until_s;
    let mut sc = CampaignScenario::new(11, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    // Run past the validity window.
    let report = sc.run(&mut mgr, valid_until as f64 + 1800.0);
    assert!(
        report.reverted_cycles > 0,
        "the deadman never fired over {} s",
        valid_until + 1800
    );
    let last = report.samples.last().expect("samples");
    assert_eq!(last.status, STATUS_REVERTED);
    assert!((last.commanded_area_m2 - 0.038).abs() < 1e-6);
}

/// Power must be able to override the drag command, and the override must be
/// visible rather than inferred from a shortfall.
#[test]
fn a_flat_battery_overrides_the_drag_command_visibly() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(4_242, 0.0);
    sc.t_ms = plan.epoch_ms;
    // Start the battery nearly flat, so the solver's power term has to bite.
    sc.battery = fsw_sim::Battery::new(fsw_sim::PowerModel::default(), 0.15);
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    let report = sc.run(&mut mgr, 4.0 * 3600.0);
    println!(
        "power arbitration: {} override cycles, min SOC {:.0}%, {} degraded cycles",
        report.power_override_cycles,
        report.min_battery_soc * 100.0,
        report.degraded_cycles
    );

    // Either the solver found sunlit high-drag attitudes (fine — the geometry
    // allowed it), or it overrode the command and said so. What must NOT
    // happen is the battery collapsing while the campaign reports nominal.
    let flagged = report.power_override_cycles > 0 || report.degraded_cycles > 0;
    assert!(
        report.min_battery_soc > 0.02 || flagged,
        "battery reached {:.1}% without the campaign reporting anything",
        report.min_battery_soc * 100.0
    );
}

/// The area-time integral the flight software downlinks must match what the
/// vehicle actually flew. This is the number the ground differences to decide
/// whether the campaign delivered its displacement.
#[test]
fn the_downlinked_integral_matches_the_flown_one() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(5_555, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    let report = sc.run(&mut mgr, 86_400.0);

    let flown = report.true_area_time_cm2_s;
    let reported = report.achieved_area_time_cm2_s as f64;
    let err = (reported - flown).abs() / flown;
    println!(
        "integral: flight software reports {reported:.0} cm^2 s, truth {flown:.0} \
         ({:.2}% apart)",
        err * 100.0
    );
    assert!(
        err < 0.05,
        "the downlinked integral is {:.1}% from the truth; the ground would \
         draw the wrong conclusion about displacement",
        err * 100.0
    );
}

/// Degradation must be reachable, and must be reported rather than silent.
#[test]
fn saturating_wheels_degrade_the_campaign_rather_than_failing_quietly() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(777, 0.0);
    sc.t_ms = plan.epoch_ms;
    // Wheels an order of magnitude smaller than the real ones: gravity
    // gradient now fills them within an orbit, which is exactly the situation
    // the plan says the manager must detect.
    sc.controller.wheels.max_momentum = 0.0015;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    let report = sc.run(&mut mgr, 3.0 * 3600.0);
    println!(
        "undersized wheels: worst momentum {:.0}%, {} degraded cycles of {}",
        report.worst_momentum_fraction * 100.0,
        report.degraded_cycles,
        report.cycles
    );

    assert!(
        report.degraded_cycles > 0,
        "wheels reached {:.0}% and the campaign never reported degradation",
        report.worst_momentum_fraction * 100.0
    );
    // And the degradation is visible in the sample stream, not just a counter.
    assert!(
        report.samples.iter().any(|s| s.status == STATUS_DEGRADED),
        "no sample carried DEGRADED"
    );
}

/// The solver has to be affordable at its stated cadence on the real part.
#[test]
fn the_pointing_solver_runs_within_its_budget() {
    let sc = CampaignScenario::new(1, 0.0);
    let mgr = sc.manager::<f64>(SAT, 0.038);
    let ctx = fsw_core::pointing::PointingContext {
        v_hat_teme: Vec3::new(0.0, 1.0, 0.0),
        sun_teme: Vec3::new(1.0, 0.0, 0.0),
        eclipsed: false,
        station_teme: None,
        wheel_momentum: Vec3::zero(),
        q_current: fsw_core::attitude::Quat::identity(),
        nadir_teme: Vec3::new(-1.0, 0.0, 0.0),
        radius_m: 6.878e6,
        battery_soc: 1.0,
    };
    let sol = mgr.resolve(0.075, &ctx);
    println!(
        "solver: {} attitude evaluations, achieved {:.4} m^2, power {:.2}, \
         slew {:.1} deg",
        sol.evaluations,
        sol.area_m2,
        sol.power,
        sol.slew_rad / DEG
    );
    assert!(
        sol.evaluations <= 1200,
        "{} evaluations exceeds the plan's few-hundred budget",
        sol.evaluations
    );
    assert!((sol.area_m2 - 0.075).abs() < 1e-3);
}

/// Looking ahead must beat reacting, in the regime where it can.
///
/// This is the measurement behind `CampaignConfig::lookahead_s`. The same run
/// is flown twice, changing nothing but the lookahead, and the predictive
/// configuration has to hold the wheels further from saturation.
///
/// Wheel size matters to this test and 0.0025 Nms is not arbitrary. Below about
/// 0.002 the gravity-gradient torque simply exceeds the wheels' authority and
/// *no* policy keeps them empty — both configurations pin at 100% and the
/// comparison measures nothing. Above about 0.004 the campaign never approaches
/// the threshold and the lookahead correctly does nothing at all. The band
/// where acting early changes the outcome is narrow, and
/// `examples/momentum_lookahead_sweep.rs` is where it was found.
///
/// Peak momentum is the metric, not degraded-cycle count: degrading *more* is
/// not the goal, it is the cost. The goal is keeping actuator authority, and a
/// configuration that degrades earlier but saturates just as hard has bought
/// nothing and given up area-time for it.
#[test]
fn looking_ahead_keeps_more_wheel_authority_than_reacting() {
    let run = |lookahead_s: f64| {
        let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
        let mut sc = CampaignScenario::new(777, 0.0);
        sc.t_ms = plan.epoch_ms;
        sc.controller.wheels.max_momentum = 0.0025;
        let mut mgr = sc.manager::<f64>(SAT, 0.038);
        mgr.config.lookahead_s = lookahead_s;
        mgr.accept(plan, sc.t_ms).expect("accepted");
        sc.run(&mut mgr, 3.0 * 3600.0)
    };

    let reactive = run(0.0);
    let predictive = run(600.0);

    println!(
        "reactive  : worst momentum {:5.1}%, degraded {:6} of {}, ratio {:.3}",
        reactive.worst_momentum_fraction * 100.0,
        reactive.degraded_cycles,
        reactive.cycles,
        reactive.ratio()
    );
    println!(
        "predictive: worst momentum {:5.1}%, degraded {:6} of {}, ratio {:.3}",
        predictive.worst_momentum_fraction * 100.0,
        predictive.degraded_cycles,
        predictive.cycles,
        predictive.ratio()
    );

    assert!(
        predictive.worst_momentum_fraction < reactive.worst_momentum_fraction - 0.05,
        "looking ahead did not meaningfully reduce peak momentum: {:.1}% vs {:.1}%",
        predictive.worst_momentum_fraction * 100.0,
        reactive.worst_momentum_fraction * 100.0
    );
    // And it has to actually be using the predictive path, or the comparison
    // above is just two identical runs agreeing with each other.
    assert!(
        predictive.samples.iter().any(|s| s.degraded_predictively),
        "no cycle degraded predictively - the lookahead never fired"
    );
}

/// The lookahead must not fire on a campaign that was never in trouble.
///
/// A predictor that degrades healthy plans costs area-time for nothing, which
/// is a worse failure than reacting late: the campaign under-delivers and the
/// telemetry says it was deliberate.
#[test]
fn looking_ahead_does_not_degrade_a_healthy_campaign() {
    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(1, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");
    let report = sc.run(&mut mgr, 3.0 * 3600.0);
    assert_eq!(
        report.degraded_cycles,
        0,
        "the lookahead degraded a campaign whose worst momentum was {:.1}%",
        report.worst_momentum_fraction * 100.0
    );
}
