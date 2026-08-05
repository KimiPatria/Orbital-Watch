//! Where does looking ahead at momentum actually help?
//!
//! A predictive degrade can only matter in a band. With wheels big enough, the
//! campaign never approaches saturation and the lookahead correctly does
//! nothing. With wheels small enough, the disturbance exceeds the actuator's
//! authority outright and no policy — early, late or otherwise — keeps them
//! empty. Between those is the regime where acting early changes the outcome.
//!
//! This sweeps wheel size across that range and reports both configurations, so
//! the band is measured rather than asserted. Run with:
//!
//! ```text
//! cargo run -p fsw-sim --release --example momentum_lookahead_sweep
//! ```

use fsw_sim::campaign_run::{load_ground_plan, CampaignScenario};

const SAT: u32 = 62678;

struct Row {
    worst: f64,
    saturated_cycles: usize,
    degraded: u64,
    ratio: f64,
}

fn run(max_momentum: f64, lookahead_s: f64) -> Row {
    let plan = load_ground_plan("uplink_nominal.bin").expect("golden vector decodes");
    let mut sc = CampaignScenario::new(777, 0.0);
    sc.t_ms = plan.epoch_ms;
    sc.controller.wheels.max_momentum = max_momentum;
    let mut mgr = sc.manager::<f64>(SAT, 0.038);
    mgr.config.lookahead_s = lookahead_s;
    mgr.accept(plan, sc.t_ms).expect("accepted");
    let r = sc.run(&mut mgr, 3.0 * 3600.0);
    Row {
        worst: r.worst_momentum_fraction,
        saturated_cycles: r
            .samples
            .iter()
            .filter(|s| s.momentum_fraction >= 0.95)
            .count(),
        degraded: r.degraded_cycles,
        ratio: r.ratio(),
    }
}

fn main() {
    println!("Wheel-size sweep: reactive (lookahead 0 s) vs predictive (600 s)");
    println!("3 h of the golden-vector plan, seed 777.\n");
    println!("{:>10} | {:>28} | {:>28}", "", "reactive", "predictive");
    println!(
        "{:>10} | {:>7} {:>9} {:>9} | {:>7} {:>9} {:>9}",
        "Nms", "worst%", "degraded", "ratio", "worst%", "degraded", "ratio"
    );
    println!("{}", "-".repeat(76));

    for max_momentum in [0.0015, 0.0025, 0.004, 0.006, 0.008, 0.012, 0.015] {
        let a = run(max_momentum, 0.0);
        let b = run(max_momentum, 600.0);
        // Peak momentum is the metric: degrading more is the cost, not the
        // goal. A configuration that degrades earlier and saturates just as
        // hard has given up area-time for nothing.
        let mark = if b.worst < a.worst - 0.01 {
            "  <- lookahead helps"
        } else if b.worst > a.worst + 0.01 {
            "  <- lookahead hurts"
        } else {
            ""
        };
        println!(
            "{:>10.4} | {:>6.1}% {:>9} {:>9.3} | {:>6.1}% {:>9} {:>9.3}{}",
            max_momentum,
            a.worst * 100.0,
            a.degraded,
            a.ratio,
            b.worst * 100.0,
            b.degraded,
            b.ratio,
            mark
        );
        let _ = (a.saturated_cycles, b.saturated_cycles);
    }
}
