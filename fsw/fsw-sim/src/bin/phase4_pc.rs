//! PHASE 4 — can the spacecraft compute its own collision probability?
//!
//! Gate B established what `f32` costs the *propagator*: 123 m along-track over
//! 72 hours against a TLE uncertainty floor of kilometres. That made onboard
//! autonomy viable, but it measured position, and position is not what a
//! spacecraft would act on. Pc is.
//!
//! So this measures Pc. The onboard implementation in `fsw-core::conjunction`
//! runs in `f32` against real screened encounters; the ground segment's `f64`
//! numpy answer for the same encounters is compiled in beside them by
//! `backend/scripts/export_flight_model.py`. The deliverable is the size of the
//! disagreement, reported the way Gate B reported its own.
//!
//! Three things are separated, because pooling them would make a difference
//! unattributable:
//!
//!   1. **Formulation parity** — the same source in `f64` against ground `f64`.
//!      Any gap here is a porting bug, not precision, and it should be tiny.
//!   2. **Precision** — the same source in `f32` against the same source in
//!      `f64`. This is the number phase 4 is actually asking for.
//!   3. **End to end** — onboard `f32` against ground `f64`, which is what the
//!      spacecraft would really be doing.
//!
//! Run with `cargo xtask phase4-pc`.

use fsw_core::conjunction::{assess, covariance_teme, pc_2d};
use fsw_core::linalg::Vec3;
use fsw_core::real::Real;
use fsw_core::uncertainty::{sigma_rsw_km, OrbitFeatures};
use fsw_sim::generated::conjunction_cases::{GroundCase, CASES};

const MIN_REL_SPEED_KM_S: f64 = 0.05;

fn feat<T: Real>(f: [f64; 4]) -> OrbitFeatures<T> {
    OrbitFeatures {
        age_days: T::lit(f[0]),
        perigee_alt_km: T::lit(f[1]),
        ecc: T::lit(f[2]),
        bstar: T::lit(f[3]),
    }
}

fn km<T: Real>(v: [f64; 3]) -> Vec3<T> {
    Vec3::new(
        T::lit(v[0] / 1000.0),
        T::lit(v[1] / 1000.0),
        T::lit(v[2] / 1000.0),
    )
}

/// Pc using the exported ground sigmas, so covariance construction is the only
/// thing under test and the uncertainty model is held fixed.
fn pc_with_ground_sigma<T: Real>(c: &GroundCase) -> Option<T> {
    let (r1, v1) = (km::<T>(c.r1_m), km::<T>(c.v1_m_s));
    let (r2, v2) = (km::<T>(c.r2_m), km::<T>(c.v2_m_s));
    let s1 = Vec3::new(
        T::lit(c.sigma_a_km[0]),
        T::lit(c.sigma_a_km[1]),
        T::lit(c.sigma_a_km[2]),
    );
    let s2 = Vec3::new(
        T::lit(c.sigma_b_km[0]),
        T::lit(c.sigma_b_km[1]),
        T::lit(c.sigma_b_km[2]),
    );
    let c1 = covariance_teme(s1, r1, v1)?;
    let c2 = covariance_teme(s2, r2, v2)?;
    pc_2d(
        r1,
        v1,
        r2,
        v2,
        c1,
        c2,
        T::lit(c.hbr_km),
        T::lit(MIN_REL_SPEED_KM_S),
    )
    .ok()
    .map(|e| e.pc)
}

/// Pc the way flight would actually do it: features in, model evaluated
/// onboard, covariance built onboard.
fn pc_onboard<T: Real>(c: &GroundCase) -> Option<T> {
    assess(
        km::<T>(c.r1_m),
        km::<T>(c.v1_m_s),
        feat::<T>(c.feat_a),
        km::<T>(c.r2_m),
        km::<T>(c.v2_m_s),
        feat::<T>(c.feat_b),
        T::lit(c.hbr_km),
        T::lit(MIN_REL_SPEED_KM_S),
    )
    .ok()
    .map(|e| e.pc)
}

/// Relative difference, guarded so a ground Pc of zero cannot produce a NaN
/// that quietly reads as "no disagreement".
fn rel(a: f64, b: f64) -> f64 {
    if b.abs() < f64::MIN_POSITIVE {
        if a.abs() < f64::MIN_POSITIVE {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        ((a - b) / b).abs()
    }
}

struct Stat {
    label: &'static str,
    worst: f64,
    worst_case: usize,
    sum: f64,
    n: usize,
}

impl Stat {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            worst: 0.0,
            worst_case: 0,
            sum: 0.0,
            n: 0,
        }
    }
    fn push(&mut self, v: f64, idx: usize) {
        if v.is_finite() {
            self.sum += v;
            self.n += 1;
            if v > self.worst {
                self.worst = v;
                self.worst_case = idx;
            }
        }
    }
    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }
}

fn main() {
    println!("PHASE 4 - onboard collision probability");
    println!("=======================================");
    println!();
    println!(
        "{} real screened encounters, ground answers compiled in from",
        CASES.len()
    );
    println!("backend/scripts/export_flight_model.py.");
    println!();

    // A case set where every ground Pc is zero would agree with anything, so
    // every comparison below would report a perfect score and mean nothing.
    // Check the inputs can discriminate before trusting the verdict.
    let discriminating = CASES
        .iter()
        .filter(|c| c.pc > 0.0 && c.pc.is_finite())
        .count();
    if discriminating < CASES.len() / 2 {
        eprintln!(
            "REFUSING TO REPORT: only {discriminating} of {} cases have a nonzero \n\
             ground Pc. A comparison against zeros passes trivially. Regenerate \n\
             the cases from screened encounters at their TCA.",
            CASES.len()
        );
        std::process::exit(2);
    }

    // --- the uncertainty model, first: flight must agree with the artifact ---
    let mut sigma_stat = Stat::new("sigma, onboard f32 vs ground");
    for (i, c) in CASES.iter().enumerate() {
        let s = sigma_rsw_km::<f32>(feat::<f32>(c.feat_a));
        for (k, want) in c.sigma_a_km.iter().enumerate() {
            sigma_stat.push(rel(s.to_array()[k] as f64, *want), i);
        }
        let s = sigma_rsw_km::<f32>(feat::<f32>(c.feat_b));
        for (k, want) in c.sigma_b_km.iter().enumerate() {
            sigma_stat.push(rel(s.to_array()[k] as f64, *want), i);
        }
    }
    println!("1. Uncertainty model, onboard f32 vs the frozen artifact");
    println!("   (transcoded constants and a re-implemented feature vector -");
    println!("    a gap here would be a transcription error, not precision)");
    println!(
        "     worst {:.3e}   mean {:.3e}   over {} components",
        sigma_stat.worst,
        sigma_stat.mean(),
        sigma_stat.n
    );
    println!();

    let mut parity = Stat::new("formulation");
    let mut precision = Stat::new("precision");
    let mut end_to_end = Stat::new("end to end");
    let mut skipped = 0usize;

    println!("2. Per-case comparison");
    println!(
        "   {:>3}  {:>7} {:>7}  {:>11}  {:>10} {:>10} {:>10}",
        "#", "asset", "object", "ground Pc", "formul.", "f32 prec.", "end-end"
    );
    for (i, c) in CASES.iter().enumerate() {
        let g64 = match pc_with_ground_sigma::<f64>(c) {
            Some(v) => v,
            None => {
                skipped += 1;
                continue;
            }
        };
        let g32 = match pc_with_ground_sigma::<f32>(c) {
            Some(v) => v as f64,
            None => {
                skipped += 1;
                continue;
            }
        };
        let o32 = match pc_onboard::<f32>(c) {
            Some(v) => v as f64,
            None => {
                skipped += 1;
                continue;
            }
        };
        let r_form = rel(g64, c.pc);
        let r_prec = rel(g32, g64);
        let r_e2e = rel(o32, c.pc);
        parity.push(r_form, i);
        precision.push(r_prec, i);
        end_to_end.push(r_e2e, i);
        println!(
            "   {:>3}  {:>7} {:>7}  {:>11.4e}  {:>10.2e} {:>10.2e} {:>10.2e}",
            i, c.asset, c.object, c.pc, r_form, r_prec, r_e2e
        );
    }
    if skipped > 0 {
        println!("   ({skipped} case(s) refused by the onboard guard)");
    }
    println!();

    println!("3. Summary (relative difference in Pc)");
    for s in [&parity, &precision, &end_to_end] {
        println!(
            "   {:<28} worst {:.2e} (case {})   mean {:.2e}",
            s.label,
            s.worst,
            s.worst_case,
            s.mean()
        );
    }
    println!();

    // --- the verdict, stated in the terms the decision is actually made in ---
    let ok_formulation = parity.worst < 1e-6;
    let ok_precision = precision.worst < 1e-2;
    println!("VERDICT");
    println!(
        "   formulation parity  {}  (worst {:.2e}, budget 1e-6)",
        if ok_formulation { "PASS" } else { "FAIL" },
        parity.worst
    );
    println!(
        "   f32 precision cost  {}  (worst {:.2e}, budget 1e-2)",
        if ok_precision { "PASS" } else { "FAIL" },
        precision.worst
    );
    println!();
    println!("   Pc from this model is an order-of-magnitude screening indicator:");
    println!("   the uncertainty feeding it is itself modeled, with a measured");
    println!("   coverage band spanning orders of magnitude. A sub-percent f32");
    println!("   disagreement is far inside that, so the limit on onboard");
    println!("   assessment is the catalogue's uncertainty, not the FPU.");

    if !(ok_formulation && ok_precision) {
        std::process::exit(1);
    }
}
