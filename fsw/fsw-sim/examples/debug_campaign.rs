//! Trace a campaign minute by minute.
//! `cargo run -p fsw-sim --release --example debug_campaign -- [hours]`

use fsw_sim::campaign_run::{load_ground_plan, CampaignScenario};

const DEG: f64 = std::f64::consts::PI / 180.0;

fn main() {
    let hours: f64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(6.0);

    let plan = load_ground_plan("uplink_nominal.bin").expect("decodes");
    let mut sc = CampaignScenario::new(3_141_592, 0.0);
    sc.t_ms = plan.epoch_ms;
    let mut mgr = sc.manager::<f64>(62678, 0.038);
    mgr.accept(plan, sc.t_ms).expect("accepted");

    let report = sc.run(&mut mgr, hours * 3600.0);

    println!(
        "{:>9} {:>4} {:>10} {:>10} {:>10} {:>9} {:>8} {:>7} {:>6}",
        "t_min", "seg", "planned", "cmd", "achieved", "err_%", "point_deg", "mom_%", "soc"
    );
    for s in &report.samples {
        let err = if s.commanded_area_m2.is_finite() && s.commanded_area_m2 > 0.0 {
            (s.achieved_area_m2 - s.commanded_area_m2).abs() / s.commanded_area_m2 * 100.0
        } else {
            f64::NAN
        };
        println!(
            "{:>9.1} {:>4} {:>10.4} {:>10.4} {:>10.4} {:>9.1} {:>9.2} {:>7.1} {:>6.2}",
            s.t_s / 60.0,
            s.segment_index,
            s.planned_area_m2,
            s.commanded_area_m2,
            s.achieved_area_m2,
            err,
            s.pointing_error_rad / DEG,
            s.momentum_fraction * 100.0,
            s.battery_soc
        );
    }

    // Distribution of the tracking error, so transients can be told apart
    // from a systematic offset.
    let mut errs: Vec<f64> = report
        .samples
        .iter()
        .filter(|s| s.segment_index != 0xFF && s.commanded_area_m2 > 0.0)
        .map(|s| (s.achieved_area_m2 - s.commanded_area_m2).abs() / s.commanded_area_m2)
        .collect();
    errs.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    if !errs.is_empty() {
        let pct = |p: f64| errs[((errs.len() - 1) as f64 * p) as usize] * 100.0;
        println!(
            "\ntracking error over {} in-segment samples: p50 {:.1}%  p90 {:.1}%  \
             p95 {:.1}%  worst {:.1}%",
            errs.len(),
            pct(0.50),
            pct(0.90),
            pct(0.95),
            pct(1.0)
        );
    }
    println!(
        "integral: reported {} cm^2 s, truth {:.0}, planned {}",
        report.achieved_area_time_cm2_s,
        report.true_area_time_cm2_s,
        report.planned_area_time_cm2_s
    );
}
