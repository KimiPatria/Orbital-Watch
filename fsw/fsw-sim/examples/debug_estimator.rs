//! Trace the estimator cycle by cycle.
//!
//! `cargo run -p fsw-sim --release --example debug_estimator -- [offset_s] [duration_s]`

use fsw_core::linalg::Vec3;
use fsw_core::modes::FlightComputer;
use fsw_sim::Scenario;

const DEG: f64 = std::f64::consts::PI / 180.0;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let offset: f64 = args.first().and_then(|s| s.parse().ok()).unwrap_or(1000.0);
    let duration: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(300.0);

    let mut sc = Scenario::starting_at(Vec3::new(0.002, -0.001, 0.0015), 5_150_505, offset);
    sc.sample_every = (duration / 60.0).max(5.0) as u32;

    let mut fc = FlightComputer::<f64>::new();
    let report = sc.run(&mut fc, duration);

    println!("start offset {offset} s, duration {duration} s");
    println!(
        "{:>8} {:>9} {:>10} {:>10} {:>10} {:>9} {:>6} {:>6}",
        "t_s", "mode", "est_err", "sigma", "bias_err", "rate", "ecl", "magok"
    );
    for s in &report.samples {
        println!(
            "{:>8.1} {:>9?} {:>9.3}d {:>9.3}d {:>10.2e} {:>8.4}d {:>6} {:>6}",
            s.t_s,
            s.mode,
            s.estimator_error_rad / DEG,
            s.attitude_sigma_rad / DEG,
            s.bias_error_rad_s,
            s.rate_true / DEG,
            s.eclipsed,
            s.magnetometer_valid
        );
    }
}
