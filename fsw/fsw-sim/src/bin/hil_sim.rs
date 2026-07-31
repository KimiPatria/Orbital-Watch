//! Simulator half of the HIL loop: connect to Renode's socket terminal and
//! drive the emulated flight software.
//!
//! ```text
//! cargo run -p fsw-sim --release --bin hil-sim -- \
//!     --addr 127.0.0.1:3333 --offset 1000 --duration 300 --rate 0.002,-0.001,0.0015
//! ```
//!
//! Writes a one-line JSON summary to stdout so `xtask` can assert on it
//! without parsing prose.

use fsw_core::linalg::Vec3;
use fsw_sim::hil::{serve_over_tcp, HilSimulator};
use std::time::Duration;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn parse_vec3(s: &str) -> Option<Vec3<f64>> {
    let parts: Vec<f64> = s.split(',').filter_map(|p| p.trim().parse().ok()).collect();
    (parts.len() == 3).then(|| Vec3::new(parts[0], parts[1], parts[2]))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    let addr = arg(&args, "--addr").unwrap_or_else(|| "127.0.0.1:3333".into());
    let offset: f64 = arg(&args, "--offset")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1000.0);
    let duration: f64 = arg(&args, "--duration")
        .and_then(|s| s.parse().ok())
        .unwrap_or(60.0);
    let seed: u64 = arg(&args, "--seed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(7_770_001);
    let rate = arg(&args, "--rate")
        .and_then(|s| parse_vec3(&s))
        .unwrap_or_else(|| Vec3::new(0.002, -0.001, 0.0015));

    let mut sim = HilSimulator::new(rate, seed, offset, duration);
    sim.sample_every = 10;

    let started = std::time::Instant::now();
    let outcome = serve_over_tcp(&mut sim, &addr, Duration::from_secs(30))?;
    let wall = started.elapsed().as_secs_f64();

    // Summary statistics, computed the same way the native runner's
    // `ScenarioReport` computes them.
    let deg = std::f64::consts::PI / 180.0;
    let finite = |f: fn(&fsw_sim::Sample) -> f64| {
        sim.samples
            .iter()
            .map(f)
            .filter(|x| x.is_finite())
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let worst_est = finite(|s| s.estimator_error_rad);
    let worst_point = finite(|s| s.pointing_error_rad);
    let final_rate = sim.samples.last().map(|s| s.rate_true).unwrap_or(f64::NAN);
    let final_est = sim
        .samples
        .iter()
        .rev()
        .map(|s| s.estimator_error_rad)
        .find(|x| x.is_finite())
        .unwrap_or(f64::NAN);

    // First time the estimator drops below one degree and stays there. The
    // same definition `ScenarioReport::time_to_estimator_below` uses, so the
    // emulated and native numbers are directly comparable.
    let mut converged_at = f64::NAN;
    for s in &sim.samples {
        if s.estimator_error_rad.is_finite() && s.estimator_error_rad < deg {
            if converged_at.is_nan() {
                converged_at = s.t_s;
            }
        } else if s.estimator_error_rad.is_finite() {
            converged_at = f64::NAN;
        }
    }

    println!(
        "{{\"exchanges\":{},\"ended_cleanly\":{},\"note\":\"{}\",\
         \"wall_s\":{:.3},\"emulated_s\":{:.1},\"emulated_per_wall\":{:.2},\
         \"samples\":{},\"worst_estimator_deg\":{:.4},\
         \"final_estimator_deg\":{:.4},\"converged_at_s\":{:.1},\
         \"worst_pointing_deg\":{:.4},\"final_rate_deg_s\":{:.5},\
         \"worst_cycle_cycles\":{},\"worst_cycle_us\":{:.1},\
         \"deadline_misses\":{},\"stack_high_water\":{}}}",
        outcome.exchanges,
        outcome.ended_cleanly,
        outcome.note,
        wall,
        duration,
        duration / wall,
        sim.samples.len(),
        if worst_est.is_finite() {
            worst_est / deg
        } else {
            f64::NAN
        },
        final_est / deg,
        converged_at,
        if worst_point.is_finite() {
            worst_point / deg
        } else {
            f64::NAN
        },
        final_rate / deg,
        sim.worst_cycle_cycles,
        sim.worst_cycle_cycles as f64 / 168.0,
        sim.deadline_misses,
        sim.stack_high_water,
    );

    if !outcome.ended_cleanly {
        return Err(format!("run did not complete: {}", outcome.note));
    }
    Ok(())
}
