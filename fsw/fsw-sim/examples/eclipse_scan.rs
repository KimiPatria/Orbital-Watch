//! Where in the orbit is the vehicle lit?
//! `cargo run -p fsw-sim --release --example eclipse_scan`

use fsw_core::environment::{in_eclipse, sun_unit_teme};
use fsw_sim::Orbit;

fn main() {
    let orbit = Orbit::flock_4g15();
    let t0 = orbit.epoch_ms();
    let period_s = orbit.period_s();
    println!("period {:.1} s", period_s);

    let mut runs: Vec<(f64, f64, bool)> = Vec::new();
    let mut current: Option<(f64, bool)> = None;
    let step_s = 10.0;
    let n = (period_s * 2.0 / step_s) as u64;

    for i in 0..n {
        let dt = i as f64 * step_s;
        let t = t0 + (dt * 1000.0) as u64;
        let s = orbit.state_at(t).expect("propagates");
        let sun = sun_unit_teme::<f64>(t);
        let ecl = in_eclipse(s.position_m, sun);
        match current {
            Some((start, was)) if was != ecl => {
                runs.push((start, dt, was));
                current = Some((dt, ecl));
            }
            None => current = Some((dt, ecl)),
            _ => {}
        }
    }
    if let Some((start, was)) = current {
        runs.push((start, n as f64 * step_s, was));
    }

    for (a, b, ecl) in &runs {
        println!(
            "{:>8.0} .. {:>8.0} s  {}",
            a,
            b,
            if *ecl { "ECLIPSE" } else { "sunlit" }
        );
    }

    // The longest sunlit stretch, which is where an acquisition test belongs.
    let best = runs
        .iter()
        .filter(|(_, _, e)| !*e)
        .max_by(|x, y| (x.1 - x.0).partial_cmp(&(y.1 - y.0)).expect("finite"));
    if let Some((a, b, _)) = best {
        println!(
            "\nlongest sunlit stretch: {a:.0}..{b:.0} s ({:.0} s)",
            b - a
        );
    }
}
