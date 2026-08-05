//! Write the runs out as telemetry films for the viewer.
//!
//! Each film is a scenario the acceptance suite already asserts on, run again
//! with its per-cycle record kept. That is deliberate: a viewer showing
//! something the tests do not check is a demo, and a demo drifts. These are the
//! same scenarios, the same seeds and the same vehicle, so if the flight
//! software changes the films change with it and the tests say so first.
//!
//! ```text
//!   cargo xtask telemetry                 all films
//!   cargo xtask telemetry --only detumble one film
//!   cargo xtask telemetry --out <dir>     somewhere else
//! ```

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

type Film = (&'static str, fn() -> Result<(String, String), String>);

use fsw_core::attitude::Quat;
use fsw_core::linalg::Vec3;
use fsw_core::modes::FlightComputer;
use fsw_sim::campaign_run::{load_ground_plan, CampaignScenario};
use fsw_sim::faults::{FaultInjector, FaultKind, FaultWindow};
use fsw_sim::telemetry::{campaign_film, scenario_film, FilmMeta};
use fsw_sim::{Battery, PowerModel, Scenario};

/// FLOCK 4G-15's period, near enough.
const ORBIT_S: f64 = 5_654.0;
const DEG: f64 = std::f64::consts::PI / 180.0;
const SAT: u32 = 62678;
/// The ground segment's own divergence tolerance, from `contract.py`.
const DIVERGENCE_TOLERANCE: f64 = 0.15;
/// The safe area the campaign reverts to, matching the acceptance suite.
const SAFE_AREA_M2: f64 = 0.038;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let only = flag(&args, "--only");
    let out_dir = flag(&args, "--out").map(PathBuf::from).unwrap_or_else(|| {
        // fsw/fsw-sim -> fsw -> repo root -> frontend/public/fsw
        //
        // Vite serves `public/` at the site root, so writing here means the
        // viewer fetches `/fsw/<name>.json` with no backend involvement at
        // all. Nothing about these films needs a server.
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("frontend")
            .join("public")
            .join("fsw")
    });

    if let Err(e) = fs::create_dir_all(&out_dir) {
        eprintln!("cannot create {}: {e}", out_dir.display());
        return ExitCode::FAILURE;
    }

    println!("writing films to {}", out_dir.display());
    let films: Vec<Film> = vec![
        ("detumble", detumble),
        ("acquisition", acquisition),
        ("campaign-nominal", campaign_nominal),
        ("campaign-degraded", campaign_degraded),
        ("fault-recovery", fault_recovery),
    ];

    let mut wrote = 0usize;
    let mut index = Vec::new();
    for (name, build) in &films {
        if let Some(want) = &only {
            if want != name {
                continue;
            }
        }
        let start = Instant::now();
        let (label, json) = match build() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("  [FAIL] {name}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let path = out_dir.join(format!("{name}.json"));
        if let Err(e) = fs::write(&path, &json) {
            eprintln!("cannot write {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "  [ok]   {:<18} {:>7.1} KB  {:>6.1} s   {label}",
            name,
            json.len() as f64 / 1024.0,
            start.elapsed().as_secs_f64()
        );
        index.push((name.to_string(), label));
        wrote += 1;
    }

    if wrote == 0 {
        eprintln!("no film matched --only; known films are:");
        for (name, _) in &films {
            eprintln!("  {name}");
        }
        return ExitCode::FAILURE;
    }

    // An index so the viewer discovers the films rather than hard-coding them.
    // Only rewritten on a full run; a single-film run would otherwise drop the
    // other entries.
    if only.is_none() {
        let mut manifest = String::from("{\n  \"films\": [\n");
        for (i, (name, label)) in index.iter().enumerate() {
            if i > 0 {
                manifest.push_str(",\n");
            }
            manifest.push_str(&format!(
                "    {{\"name\": \"{name}\", \"label\": \"{}\"}}",
                label.replace('"', "'")
            ));
        }
        manifest.push_str("\n  ]\n}\n");
        let path = out_dir.join("index.json");
        if let Err(e) = fs::write(&path, manifest) {
            eprintln!("cannot write {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        println!("  [ok]   index.json        {} films", index.len());
    }

    ExitCode::SUCCESS
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

// ------------------------------------------------------------- the films ---

/// Detumble from a deployer tumble, under magnetic control alone.
///
/// The seed and initial rate are the acceptance test's, so this film shows the
/// run that criterion is measured on and not a friendlier one.
fn detumble() -> Result<(String, String), String> {
    let mut sc = Scenario::new(Vec3::new(0.15, -0.18, 0.12), 20_260_728);
    let mag = sc.state.omega.norm();
    sc.state.omega = sc.state.omega * (15.0 * DEG / mag);
    sc.sample_every = 100; // every 10 s

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 3.0 * ORBIT_S);

    let label = "Detumble from 15 deg/s".to_string();
    let meta = FilmMeta {
        name: "detumble",
        label: &label,
        note: "B-dot damping only, wheels idle. The rate does not fall smoothly \
               because a magnetorquer can only damp the component of the rate \
               perpendicular to the field, so progress on each axis waits for \
               the field direction to sweep. Flight computer in f32.",
        cadence_s: 10.0,
    };
    let json = scenario_film(&meta, &sc, &report);
    Ok((label, json))
}

/// A cold start in eclipse: the estimator converging on one reference vector,
/// then taking its deterministic fix at sunrise.
///
/// Deliberately the eclipse start rather than the sunlit one. Starting in
/// sunlight the vehicle has a two-vector fix in the first cycle and reaches
/// Nominal in about a second, which is a correct result and nothing to watch.
/// The TLE epoch falls 740 s inside an eclipse, so here the filter has to run
/// on the magnetometer alone until the sun comes up — which is the case the
/// acceptance suite states its honest bound against.
fn acquisition() -> Result<(String, String), String> {
    let mut sc = Scenario::new(Vec3::new(0.002, -0.001, 0.0015), 5_150_505);
    sc.q_cmd = Quat::from_axis_angle(Vec3::new(0.2, 0.8, 0.56), 0.6);
    sc.sample_every = 10; // every 1 s

    let mut fc = FlightComputer::<f32>::new();
    // Long enough to leave a real stretch of Nominal on the end. The mode
    // sequence completes around 1800 s and stopping there would cut the film
    // at the moment the vehicle finally starts pointing.
    let report = sc.run(&mut fc, 2_700.0);

    let label = "Cold acquisition, starting in eclipse".to_string();
    let meta = FilmMeta {
        name: "acquisition",
        label: &label,
        note: "Starts at the TLE epoch, which is 740 s inside an eclipse, so \
               there is no sun sensor and the filter has one reference vector \
               instead of two. Two things to watch. First, the filter's \
               reported sigma contracts far faster than its estimate actually \
               converges: at 100 s it claims 1 deg and is 37 deg wrong, at \
               300 s it claims 0.2 deg and is 18 deg wrong. It is confident \
               long before it is right, and only the deterministic two-vector \
               fix at sunrise closes the gap. Second, the slew to the \
               commanded attitude that follows overshoots 3 deg/s, which is \
               the rate at which the loop re-enters Detumble by design — so it \
               drops out of Nominal and back several times before settling. \
               Neither is a failure; both are invisible in the acceptance \
               tables. Flight computer in f32.",
        cadence_s: 1.0,
    };
    let json = scenario_film(&meta, &sc, &report);
    Ok((label, json))
}

/// Phase 4: a gyro that develops a hard bias, and what the filter does about it.
///
/// The same run as `phase4_faults.rs::gyro_bias_step_is_absorbed_by_the_bias_state`,
/// with its per-cycle record kept instead of discarded — so a change to the
/// recovery logic changes this film and that test objects first.
///
/// This one is worth watching rather than reading, because the interesting part
/// is a *sequence*, not a number. At 600 s the gyro picks up 0.3 deg/s on every
/// axis. The estimator propagates on it, walks away from truth, and then starts
/// rejecting the magnetometer and sun sensor as outliers — its innovation gate
/// defending a state that is itself the problem. Watch `ee` climb while `sg`
/// stays small: the filter is getting more wrong and no less confident, which is
/// this project's recurring failure mode and the reason the two-vector mode gate
/// exists. Then `rq` ticks: sustained rejection is read as evidence against the
/// propagation, the fix is dropped, the wheels idle, and the vehicle re-acquires.
fn fault_recovery() -> Result<(String, String), String> {
    let mut sc = Scenario::starting_at(Vec3::new(0.002, -0.001, 0.0015), 4004, 1000.0);
    sc.sample_every = 10; // every 1 s
    sc.faults = FaultInjector::new(vec![FaultWindow {
        kind: FaultKind::GyroBiasStep { rad_s: 0.3 * DEG },
        start_s: 600.0,
        end_s: 2400.0,
    }]);

    let mut fc = FlightComputer::<f32>::new();
    let report = sc.run(&mut fc, 2_400.0);

    let worst = report
        .samples
        .iter()
        .map(|s| s.estimator_error_rad / DEG)
        .fold(0.0_f64, f64::max);
    let settled = report
        .samples
        .iter()
        .rev()
        .take(300)
        .map(|s| s.estimator_error_rad / DEG)
        .fold(0.0_f64, f64::max);
    let reacquisitions = report.samples.last().map(|s| s.reacquisitions).unwrap_or(0);

    let label = format!(
        "Gyro bias step: {worst:.0} deg lost, {reacquisitions} re-acquisition, back to {settled:.2} deg"
    );
    let meta = FilmMeta {
        name: "fault-recovery",
        label: &label,
        note: "At 600 s the gyro gains a hard 0.3 deg/s bias on every axis - a                step, not the slow random walk the filter is tuned for. The                estimator propagates on the corrupted rate, drifts, and then                begins rejecting good magnetometer and sun measurements as                outliers: the innovation gate that protects a correct state from                a bad sensor is now protecting a bad state from correct sensors.                Watch the estimator error climb while the reported sigma stays                small - confident and wrong, the same failure the two-vector mode                gate exists to prevent at acquisition. Recovery is not automatic                in the filter: sustained rejection is treated as evidence against                the propagation, so the flight computer drops its attitude fix,                falls back to Acquire with the wheels idle, and re-acquires from                geometry. Before that logic existed this run ended 180 deg out                and stayed there. Flight computer in f32.",
        cadence_s: 1.0,
    };
    let json = scenario_film(&meta, &sc, &report);
    Ok((label, json))
}

/// The headline: a real three-day plan from the ground segment, flown.
fn campaign_nominal() -> Result<(String, String), String> {
    let plan = load_ground_plan("uplink_nominal.bin")?;
    let mut sc = CampaignScenario::new(3_141_592, 0.0);
    sc.t_ms = plan.epoch_ms;
    sc.sample_every = 600; // every 60 s
    let mut mgr = sc.manager::<f64>(SAT, SAFE_AREA_M2);
    mgr.accept(plan, sc.t_ms)
        .map_err(|e| format!("the golden vector was refused: {}", e.reason()))?;

    // Three days plus the deadman hour, exactly as the acceptance test runs it.
    let report = sc.run(&mut mgr, 3.0 * 86_400.0 + 3600.0);

    let label = format!(
        "Three-day drag campaign, ratio {:.3} ({})",
        report.ratio(),
        report.verdict(DIVERGENCE_TOLERANCE)
    );
    let meta = FilmMeta {
        name: "campaign-nominal",
        label: &label,
        note: "A plan decoded from backend/tests/vectors/uplink_nominal.bin, \
               not reconstructed. The ground commanded areas; everything about \
               the attitude was decided on board. Watch the airflow vector \
               sweep the body frame once per orbit while the commanded area is \
               held, the slew at each segment boundary, and the deadman revert \
               to the safe area after the plan expires.",
        cadence_s: 60.0,
    };
    let json = campaign_film(&meta, &sc, &report, DIVERGENCE_TOLERANCE);
    Ok((label, json))
}

/// The same plan with wheels an order of magnitude too small, so feasibility
/// becomes a live question rather than a hypothetical one.
fn campaign_degraded() -> Result<(String, String), String> {
    let plan = load_ground_plan("uplink_nominal.bin")?;
    let mut sc = CampaignScenario::new(777, 0.0);
    sc.t_ms = plan.epoch_ms;
    // Gravity gradient now fills the wheels within an orbit.
    sc.controller.wheels.max_momentum = 0.0015;
    // Start the battery low as well, so the power override is reachable in a
    // three-hour window instead of only over days.
    sc.battery = Battery::new(PowerModel::default(), 0.30);
    sc.sample_every = 60; // every 6 s: momentum moves faster than the manager
    let mut mgr = sc.manager::<f64>(SAT, SAFE_AREA_M2);
    mgr.accept(plan, sc.t_ms)
        .map_err(|e| format!("the golden vector was refused: {}", e.reason()))?;

    let report = sc.run(&mut mgr, 3.0 * 3600.0);

    let label = format!(
        "Undersized wheels: {} degraded cycles",
        report.degraded_cycles
    );
    let meta = FilmMeta {
        name: "campaign-degraded",
        label: &label,
        note: "The same plan and the same flight software, with the wheels \
               shrunk by an order of magnitude. Holding a high-drag attitude is \
               holding an extreme attitude, and gravity gradient fills the \
               wheels faster than the magnetorquers can empty them. The manager \
               degrades the commanded area toward the minimum and reports it, \
               while continuing to downlink the planned area so the gap is \
               visible from the ground. Sampled every 6 s because momentum \
               moves faster than the once-a-minute manager does.",
        cadence_s: 6.0,
    };
    let json = campaign_film(&meta, &sc, &report, DIVERGENCE_TOLERANCE);
    Ok((label, json))
}
