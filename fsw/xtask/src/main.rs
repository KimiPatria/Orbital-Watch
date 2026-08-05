//! Test-tier runner.
//!
//! The phase 1 plan asks that the tier be obvious from the command used to run
//! it, because "the tests pass" means something different at each one:
//!
//! ```text
//!   cargo xtask t0            unit and property tests, host, seconds
//!   cargo xtask t1            full campaigns natively, host, seconds to minutes
//!   cargo xtask t2            short Renode windows around transients   (phase 2)
//!   cargo xtask t3            full campaigns in Renode                 (phase 2)
//!   cargo xtask gate-a        emulation speed measurement
//!   cargo xtask dual-target   prove fsw-core still builds for both targets
//! ```
//!
//! # Why the Renode invocation stages files into a temp directory
//!
//! Renode's monitor cannot tokenize paths containing spaces -- it fails on the
//! `@path` form and on script includes alike. This repository lives under
//! "Orbital Intelligence", so every Renode run would break on a developer
//! machine while working fine in CI.
//!
//! Rather than depend on Windows 8.3 short names (which can be disabled per
//! volume), the firmware and platform description are copied into the system
//! temp directory and the generated script refers to them there. Portable, no
//! unsafe, and it fails the same way on every platform.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};

const RENODE_CANDIDATES: &[&str] = &[
    r"C:\Program Files\Renode\bin\Renode.exe",
    "/usr/bin/renode",
    "/usr/local/bin/renode",
    "renode",
];

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");

    let result = match cmd {
        "t0" => tier0(),
        "t1" => tier1(),
        "t2" => tier2(&args[1..]),
        "t3" => tier3(),
        "dual-target" => dual_target(),
        "gate-a" => gate_a(&args[1..]),
        "gate-b" => gate_b(&args[1..]),
        "phase4-pc" => phase4_pc(),
        "telemetry" => telemetry(&args[1..]),
        "help" | "--help" | "-h" => {
            print_help();
            Ok(())
        }
        other => Err(format!("unknown command `{other}`; try `cargo xtask help`")),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("\nxtask: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_help() {
    println!(
        "\
fsw test tiers

  cargo xtask t0            tier 0: unit + property tests (host, seconds)
  cargo xtask t1            tier 1: closed loop + phase 1 acceptance (host)
  cargo xtask t2            tier 2: short Renode windows around transients
  cargo xtask t3            tier 3: full campaign in Renode (long)
  cargo xtask dual-target   fsw-core builds for host AND thumbv7em-none-eabihf
  cargo xtask gate-a        measure emulated seconds per wall second
  cargo xtask gate-b        characterise f32 against the TLE uncertainty floor
  cargo xtask phase4-pc     onboard Pc vs the ground segment's own answer
  cargo xtask telemetry     export the acceptance runs as films for the viewer

telemetry options:
  --only <name>   one film: detumble, acquisition, campaign-nominal,
                  campaign-degraded
  --out <dir>     destination, default frontend/public/fsw

gate-b options:
  --hours <n>     scenario length, default 24

gate-a options:
  --quantum <s>   Renode global quantum, default 0.010
  --seconds <n>   virtual seconds to measure over, default 20
  --mips <n>      CPU speed model, default 168

t2 options:
  --duration <s>  emulated seconds per window, default 120
  --shard <i>/<n> run only the windows belonging to shard i of n
"
    );
}

fn workspace_root() -> PathBuf {
    // xtask/src/main.rs -> xtask -> fsw
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask always has a parent directory")
        .to_path_buf()
}

fn cargo() -> String {
    env::var("CARGO").unwrap_or_else(|_| "cargo".into())
}

fn run(label: &str, cmd: &mut Command) -> Result<(), String> {
    println!("\n=== {label} ===");
    let status = cmd
        .status()
        .map_err(|e| format!("cannot launch {label}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{label} failed with {status}"))
    }
}

// ------------------------------------------------------------- tier 0/1 ---

fn tier0() -> Result<(), String> {
    let root = workspace_root();
    run(
        "tier 0: fsw-core + fsw-proto unit and property tests",
        Command::new(cargo()).current_dir(&root).args([
            "test",
            "-p",
            "fsw-core",
            "-p",
            "fsw-proto",
        ]),
    )
}

/// Tier 1: the closed loop, natively.
///
/// Physics, sensors, flight software and actuators, over orbits. Release mode
/// is not optional — a three-orbit detumble is 1.7 million integration steps,
/// and in debug it takes minutes instead of seconds.
fn tier1() -> Result<(), String> {
    let root = workspace_root();
    run(
        "tier 1: closed-loop scenarios and phase 1 acceptance",
        Command::new(cargo()).current_dir(&root).args([
            "test",
            "-p",
            "fsw-sim",
            "--release",
            "--",
            "--nocapture",
        ]),
    )
}

/// The property that makes the whole native-vs-emulated comparison possible.
///
/// If a hardware type ever leaks into `fsw-core`, the ability to run a
/// 72-hour campaign natively in seconds quietly disappears, and with it the
/// ability to call a native/emulated difference a finding rather than an
/// ambiguity. Cheap to check, so it is checked every time.
fn dual_target() -> Result<(), String> {
    let root = workspace_root();
    run(
        "fsw-core + fsw-proto for the host",
        Command::new(cargo()).current_dir(&root).args([
            "build",
            "-p",
            "fsw-core",
            "-p",
            "fsw-proto",
        ]),
    )?;
    run(
        "fsw-core + fsw-proto for thumbv7em-none-eabihf",
        Command::new(cargo()).current_dir(&root).args([
            "build",
            "-p",
            "fsw-core",
            "-p",
            "fsw-proto",
            "--target",
            "thumbv7em-none-eabihf",
        ]),
    )
}

// ------------------------------------------------------------ HIL tiers ---

/// One HIL window: start Renode, drive it with the simulator, report.
///
/// Renode is spawned rather than run to completion because it has to stay
/// alive serving the socket while the simulator talks to it. The simulator is
/// the process that knows when the scenario is over, so it is the one whose
/// exit status decides the result; Renode is killed afterwards.
struct HilWindow<'a> {
    name: &'a str,
    offset_s: f64,
    duration_s: f64,
    rate: &'a str,
    seed: u64,
}

fn run_hil_window(w: &HilWindow, port: u16) -> Result<String, String> {
    let root = workspace_root();
    let renode = find_renode()?;

    // Stage the ELF and platform into a space-free directory; Renode's monitor
    // cannot tokenize paths containing spaces. See the module comment.
    let stage = env::temp_dir().join("fsw-hil");
    fs::create_dir_all(&stage).map_err(|e| format!("cannot create {}: {e}", stage.display()))?;
    let elf_src = root
        .join("target")
        .join("thumbv7em-none-eabihf")
        .join("release")
        .join("fsw");
    let elf = stage.join("fsw");
    fs::copy(&elf_src, &elf).map_err(|e| {
        format!(
            "cannot stage {} ({e}); build it with `cargo build -p fsw-app --release --target thumbv7em-none-eabihf`",
            elf_src.display()
        )
    })?;
    let repl = stage.join("fsw_stm32f407.repl");
    fs::copy(root.join("platforms").join("fsw_stm32f407.repl"), &repl)
        .map_err(|e| format!("cannot stage platform: {e}"))?;

    let script = format!(
        r#"mach create "fsw"
machine LoadPlatformDescription @{repl}
sysbus LoadELF @{elf}
cpu PerformanceInMips 168
emulation SetGlobalAdvanceImmediately true
emulation SetGlobalQuantum "0.010"
emulation CreateServerSocketTerminal {port} "hil" false
connector Connect sysbus.usart2 hil
logLevel 3
start
"#,
        repl = repl.display(),
        elf = elf.display(),
    );
    let script_path = stage.join(format!("hil_{port}.resc"));
    fs::write(&script_path, script).map_err(|e| format!("cannot write script: {e}"))?;

    // Renode's output goes to a file, not to /dev/null.
    //
    // Discarding it does not merely lose diagnostics: Renode runs with
    // `--console` and does not survive having its stdout closed, so the
    // process dies, the socket resets, and the simulator reports a connection
    // error that has nothing to do with either side of the link. Keeping the
    // log also means a failed window can say *why*.
    let log_path = stage.join(format!("renode_{port}.log"));
    let log = fs::File::create(&log_path)
        .map_err(|e| format!("cannot create {}: {e}", log_path.display()))?;
    let log_err = log
        .try_clone()
        .map_err(|e| format!("cannot clone log handle: {e}"))?;

    // stdin is piped and then deliberately never written to or closed.
    //
    // In `--console` mode Renode's monitor reads commands from stdin, and on
    // EOF it quits — taking the socket terminal with it. Launched from a
    // non-interactive parent, stdin is at EOF immediately, so Renode runs the
    // script, prints "Starting emulation...", and exits about a second later.
    // The symptom is a port that never accepts, which looks like a networking
    // problem and is not one. Holding the pipe open keeps the monitor blocked
    // and the emulator alive for as long as `emulator` is.
    let mut emulator = Command::new(&renode)
        .args(["--disable-xwt", "--hide-log", "-p", "--console"])
        .arg(&script_path)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::from(log))
        .stderr(std::process::Stdio::from(log_err))
        .spawn()
        .map_err(|e| format!("cannot start Renode: {e}"))?;

    // Wait for Renode to be ready before the simulator touches the socket.
    //
    // Renode's server terminal accepts a single client and does not cleanly
    // return to listening if that client attaches before the terminal is wired
    // to the UART and then goes away. So probing the port to discover
    // readiness actively breaks it: the probe consumes the one accept. The log
    // line is a passive signal that costs the socket nothing.
    let ready_deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if fs::read_to_string(&log_path)
            .map(|s| s.contains("Starting emulation"))
            .unwrap_or(false)
        {
            break;
        }
        if Instant::now() >= ready_deadline {
            let _ = emulator.kill();
            return Err(format!(
                "{}: Renode never reported 'Starting emulation'; see {}",
                w.name,
                log_path.display()
            ));
        }
        std::thread::sleep(Duration::from_millis(100));
    }

    let sim = Command::new(cargo())
        .current_dir(&root)
        .args([
            "run",
            "--quiet",
            "-p",
            "fsw-sim",
            "--release",
            "--bin",
            "hil-sim",
            "--",
            "--addr",
            &format!("127.0.0.1:{port}"),
            "--offset",
            &w.offset_s.to_string(),
            "--duration",
            &w.duration_s.to_string(),
            "--rate",
            w.rate,
            "--seed",
            &w.seed.to_string(),
        ])
        .output();

    // Renode has no reason to outlive the scenario.
    let _ = emulator.kill();
    let _ = emulator.wait();

    let out = sim.map_err(|e| format!("cannot run hil-sim: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !out.status.success() {
        let renode_log = fs::read_to_string(&log_path).unwrap_or_default();
        let tail: Vec<&str> = renode_log.lines().rev().take(12).collect();
        return Err(format!(
            "{}: hil-sim failed ({})\n  sim stdout: {}\n  sim stderr: {}\n  renode: {}",
            w.name,
            out.status,
            stdout,
            String::from_utf8_lossy(&out.stderr).trim(),
            tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
        ));
    }
    Ok(stdout)
}

/// Tier 2: short Renode windows around the transients worth watching.
///
/// Not a full campaign. These are the moments where emulated and native
/// behaviour would diverge first if they were going to — mode handovers,
/// eclipse boundaries, and a detumble segment where the magnetorquer duty
/// cycle is actually doing something.
fn tier2(args: &[String]) -> Result<(), String> {
    let duration: f64 = args
        .iter()
        .position(|a| a == "--duration")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(120.0);

    let root = workspace_root();
    run(
        "building the HIL firmware",
        Command::new(cargo()).current_dir(&root).args([
            "build",
            "-p",
            "fsw-app",
            "--release",
            "--target",
            "thumbv7em-none-eabihf",
        ]),
    )?;

    // Shard selection, so CI can fan these across parallel runners. Renode
    // windows are the slowest thing in the suite by an order of magnitude
    // (Gate A: 16.2 emulated seconds per wall second) and they are wholly
    // independent -- separate processes, separate ports, no shared state.
    // Splitting them is the only reason tier 2 can be on every push at all.
    let shard = match args.iter().position(|a| a == "--shard") {
        Some(i) => Some(parse_shard(
            args.get(i + 1).ok_or("--shard needs an argument, i/n")?,
        )?),
        None => None,
    };

    let windows = [
        HilWindow {
            name: "acquisition in sunlight",
            offset_s: 1000.0,
            duration_s: duration,
            rate: "0.002,-0.001,0.0015",
            seed: 7_770_001,
        },
        HilWindow {
            name: "eclipse entry",
            offset_s: 4100.0,
            duration_s: duration,
            rate: "0.001,-0.0008,0.0005",
            seed: 31_337,
        },
        HilWindow {
            name: "detumble under magnetic control",
            offset_s: 1000.0,
            duration_s: duration,
            rate: "0.08,-0.06,0.05",
            seed: 20_260_728,
        },
    ];

    // Enumerate before filtering, so a window keeps the same port whichever
    // shard runs it: two shards on one machine must not collide.
    let selected: Vec<(usize, &HilWindow)> = windows
        .iter()
        .enumerate()
        .filter(|(i, _)| match shard {
            Some((index, total)) => i % total == index,
            None => true,
        })
        .collect();

    match shard {
        Some((i, n)) => println!(
            "\n=== tier 2 shard {}/{}: {} of {} windows, {duration:.0} emulated s each ===",
            i + 1,
            n,
            selected.len(),
            windows.len()
        ),
        None => println!("\n=== tier 2: {duration:.0} emulated seconds per window ==="),
    }
    if selected.is_empty() {
        // A matrix wider than the work should go green, not red -- but it has
        // to say so, or a misconfigured matrix looks like a passing test run.
        println!("  (no windows in this shard)");
        return Ok(());
    }

    let mut failures = 0;
    for (i, w) in selected {
        let port = 3333 + i as u16;
        match run_hil_window(w, port) {
            Ok(json) => println!("  [ok]   {:<34} {json}", w.name),
            Err(e) => {
                println!("  [FAIL] {:<34} {e}", w.name);
                failures += 1;
            }
        }
    }
    if failures > 0 {
        return Err(format!("{failures} window(s) failed"));
    }
    Ok(())
}

/// Parse `--shard i/n`. One-based in the argument, zero-based internally,
/// because that is how CI matrices are written and read.
fn parse_shard(s: &str) -> Result<(usize, usize), String> {
    let (a, b) = s
        .split_once('/')
        .ok_or_else(|| format!("--shard wants i/n, got `{s}`"))?;
    let index: usize = a
        .trim()
        .parse()
        .map_err(|_| format!("--shard index `{a}` is not a number"))?;
    let total: usize = b
        .trim()
        .parse()
        .map_err(|_| format!("--shard total `{b}` is not a number"))?;
    if total == 0 || index == 0 || index > total {
        return Err(format!("--shard {s} is out of range; want 1/n .. n/n"));
    }
    Ok((index - 1, total))
}

/// Tier 3: a full campaign in Renode. Hours, not seconds — see docs/gate-a.md
/// for the arithmetic. Deliberately not wired into CI.
fn tier3() -> Result<(), String> {
    let root = workspace_root();
    run(
        "building the HIL firmware",
        Command::new(cargo()).current_dir(&root).args([
            "build",
            "-p",
            "fsw-app",
            "--release",
            "--target",
            "thumbv7em-none-eabihf",
        ]),
    )?;
    println!("\n=== tier 3: three orbits in Renode ===");
    println!("At Gate A's measured rate this is roughly 20 wall-minutes.\n");
    let w = HilWindow {
        name: "three-orbit detumble and acquisition",
        offset_s: 0.0,
        duration_s: 3.0 * 5654.0,
        rate: "0.15,-0.18,0.12",
        seed: 20_260_728,
    };
    let json = run_hil_window(&w, 3400)?;
    println!("  {json}");
    Ok(())
}

// ---------------------------------------------------------------- gate b ---

/// Gate B: what single precision costs, against the TLE uncertainty floor.
/// Phase 4: onboard collision probability against the ground segment's answer.
///
/// Release mode like gate-b, for the same reason: a debug build measures the
/// optimiser, not the arithmetic.
fn phase4_pc() -> Result<(), String> {
    let root = workspace_root();
    run(
        "phase 4 Pc",
        Command::new(cargo()).current_dir(&root).args([
            "run",
            "--quiet",
            "-p",
            "fsw-sim",
            "--release",
            "--bin",
            "phase4-pc",
        ]),
    )
}

fn gate_b(args: &[String]) -> Result<(), String> {
    let root = workspace_root();
    let hours = args
        .iter()
        .position(|a| a == "--hours")
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| "24".into());
    run(
        "gate B",
        Command::new(cargo()).current_dir(&root).args([
            "run",
            "--quiet",
            "-p",
            "fsw-sim",
            "--release",
            "--bin",
            "gate-b",
            "--",
            "--hours",
            &hours,
        ]),
    )
}

// ------------------------------------------------------------- telemetry ---

/// Export the acceptance runs as films the viewer can replay.
///
/// Release mode is not optional: the nominal film is a 73-hour campaign at
/// 10 Hz, which is 2.6 million control cycles and rather more integration
/// steps. In debug it is not worth waiting for.
fn telemetry(args: &[String]) -> Result<(), String> {
    let root = workspace_root();
    let mut cmd = Command::new(cargo());
    cmd.current_dir(&root).args([
        "run",
        "--quiet",
        "-p",
        "fsw-sim",
        "--release",
        "--bin",
        "telemetry-export",
        "--",
    ]);
    cmd.args(args);
    run("telemetry films", &mut cmd)
}

// ---------------------------------------------------------------- gate a ---

struct GateAOptions {
    quantum: String,
    seconds: u64,
    mips: u32,
}

impl Default for GateAOptions {
    fn default() -> Self {
        Self {
            // 10 ms measured as the sweet spot for a 10 Hz control loop; see
            // docs/gate-a.md. Below it, per-quantum overhead dominates; above
            // it, throughput falls off again.
            quantum: "0.010".into(),
            seconds: 20,
            mips: 168,
        }
    }
}

fn parse_gate_a_options(args: &[String]) -> Result<GateAOptions, String> {
    let mut o = GateAOptions::default();
    let mut i = 0;
    while i < args.len() {
        let need = |i: usize| -> Result<&String, String> {
            args.get(i + 1)
                .ok_or_else(|| format!("{} needs a value", args[i]))
        };
        match args[i].as_str() {
            "--quantum" => {
                o.quantum = need(i)?.clone();
                i += 2;
            }
            "--seconds" => {
                o.seconds = need(i)?.parse().map_err(|e| format!("--seconds: {e}"))?;
                i += 2;
            }
            "--mips" => {
                o.mips = need(i)?.parse().map_err(|e| format!("--mips: {e}"))?;
                i += 2;
            }
            other => return Err(format!("unknown gate-a option `{other}`")),
        }
    }
    Ok(o)
}

fn find_renode() -> Result<PathBuf, String> {
    if let Ok(p) = env::var("RENODE") {
        return Ok(PathBuf::from(p));
    }
    for c in RENODE_CANDIDATES {
        let p = Path::new(c);
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        // Bare name: let the OS resolve it via PATH.
        if !c.contains(['/', '\\']) && Command::new(c).arg("--version").output().is_ok() {
            return Ok(PathBuf::from(c));
        }
    }
    Err("cannot find Renode; set the RENODE environment variable".into())
}

fn gate_a(args: &[String]) -> Result<(), String> {
    let opts = parse_gate_a_options(args)?;
    let root = workspace_root();
    let renode = find_renode()?;

    run(
        "building Gate A firmware",
        Command::new(cargo()).current_dir(&root).args([
            "build",
            "-p",
            "fsw-app",
            "--release",
            "--target",
            "thumbv7em-none-eabihf",
        ]),
    )?;

    // Stage into a space-free directory; see the module comment.
    let stage = env::temp_dir().join("fsw-gate-a");
    fs::create_dir_all(&stage).map_err(|e| format!("cannot create {}: {e}", stage.display()))?;
    let repl_src = root.join("platforms").join("fsw_stm32f407.repl");
    let repl_dst = stage.join("fsw_stm32f407.repl");
    // The platform inherits from a Renode-relative path, so it can be copied
    // as-is; only the local file reference has to move.
    fs::copy(&repl_src, &repl_dst).map_err(|e| format!("cannot stage platform: {e}"))?;

    println!(
        "\n=== GATE A: emulated seconds per wall second ===\n\
         renode   {}\n\
         quantum  {} s\n\
         mips     {}\n\
         window   {} virtual seconds (differenced against a short run)\n",
        renode.display(),
        opts.quantum,
        opts.mips,
        opts.seconds
    );

    println!(
        "{:<14} {:>14} {:>12} {:>16}",
        "firmware", "emul-s/wall-s", "cycles", "72 h costs"
    );
    println!("{}", "-".repeat(60));

    for bin in ["gate-a-idle", "gate-a-loop", "gate-a-busy"] {
        let elf_src = root
            .join("target")
            .join("thumbv7em-none-eabihf")
            .join("release")
            .join(bin);
        let elf_dst = stage.join(bin);
        fs::copy(&elf_src, &elf_dst)
            .map_err(|e| format!("cannot stage {}: {e}", elf_src.display()))?;

        // Two durations, differenced, so Renode startup and ELF load cancel.
        let short = measure(&renode, &stage, &elf_dst, &repl_dst, 2, &opts)?;
        let long = measure(&renode, &stage, &elf_dst, &repl_dst, opts.seconds, &opts)?;

        let d_virt = (opts.seconds - 2) as f64;
        let d_wall = long.wall - short.wall;
        let ratio = if d_wall > 0.002 {
            d_virt / d_wall
        } else {
            f64::INFINITY
        };
        let cost_72h = if ratio.is_finite() {
            format!("{:.1} wall-h", 259_200.0 / ratio / 3600.0)
        } else {
            "negligible".into()
        };
        println!(
            "{:<14} {:>14.2} {:>12} {:>16}",
            bin,
            ratio,
            long.cycles - short.cycles,
            cost_72h
        );
    }

    println!(
        "\nInterpretation is in docs/gate-a.md. The number that governs \
         acceptance-test\nfeasibility is gate-a-loop; gate-a-busy bounds the \
         worst case."
    );
    Ok(())
}

struct Measurement {
    wall: f64,
    cycles: u64,
}

fn measure(
    renode: &Path,
    stage: &Path,
    elf: &Path,
    repl: &Path,
    seconds: u64,
    opts: &GateAOptions,
) -> Result<Measurement, String> {
    let hhmmss = format!(
        "{:02}:{:02}:{:02}",
        seconds / 3600,
        (seconds % 3600) / 60,
        seconds % 60
    );
    let script = format!(
        r#"mach create "fsw"
machine LoadPlatformDescription @{repl}
sysbus LoadELF @{elf}
cpu PerformanceInMips {mips}
logLevel 3
emulation SetGlobalAdvanceImmediately true
emulation SetGlobalQuantum "{quantum}"
emulation RunFor "{hhmmss}"
echo "XTASK_CYCLES="
sysbus ReadDoubleWord `sysbus GetSymbolAddress "GATE_A_CYCLES"`
quit
"#,
        repl = repl.display(),
        elf = elf.display(),
        mips = opts.mips,
        quantum = opts.quantum,
    );
    let script_path = stage.join("run.resc");
    fs::write(&script_path, script).map_err(|e| format!("cannot write script: {e}"))?;

    let start = Instant::now();
    let out = Command::new(renode)
        .args(["--disable-xwt", "--hide-log", "-p", "--console"])
        .arg(&script_path)
        .output()
        .map_err(|e| format!("cannot run Renode: {e}"))?;
    let wall = start.elapsed().as_secs_f64();

    let text = String::from_utf8_lossy(&out.stdout);
    let mut cycles = 0u64;
    let mut armed = false;
    for line in text.lines() {
        if armed {
            if let Some(hex) = line.trim().strip_prefix("0x") {
                if let Ok(v) = u64::from_str_radix(hex.trim(), 16) {
                    cycles = v;
                    armed = false;
                }
            }
        }
        if line.contains("XTASK_CYCLES=") {
            armed = true;
        }
    }
    Ok(Measurement { wall, cycles })
}
