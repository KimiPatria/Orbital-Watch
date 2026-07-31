# fsw — CubeSat flight software for differential-drag campaigns

The ground segment in this repository plans differential-drag avoidance
campaigns: given a flagged conjunction against a propulsion-less asset, it
produces a schedule of commanded frontal areas that displaces the spacecraft
along-track by kilometres and drops Pc below the alert threshold. It stops at
emitting that schedule.

**This is the flight software that would execute it** — the thing that decides
how a spacecraft physically achieves a commanded frontal area, holds it,
survives faults, and reports back.

`no_std` Rust for an STM32F4-class MCU, running in Renode against a host-side
physics simulator. There is no hardware and there never will be; that is a
permanent constraint of the project, not a stage of it.

## The seam

**Ground commands areas. Flight software owns attitude.** No quaternions cross
the uplink.

That division is the whole design. The ground segment knows about conjunctions,
uncertainty and orbital geometry; it has no business knowing which way the
spacecraft is pointing. The flight software knows about wheels, torquers, power
and slew cost; it has no business recomputing Pc. The interface between them is
a schedule of areas in square centimetres.

```
  Orbital Watch (Python)                    fsw (Rust, no_std)
  ──────────────────────                    ──────────────────
  screen conjunctions
  measure drag authority
  plan area schedule
  certify against Pc          DRGC  ──────► decode, validate, bounds-check
                                            solve area → attitude
                                            hold it, dump momentum
  compare achieved vs         ◄────── DRGT  report achieved area-time integral
    planned area-time
```

The contract lives in [`backend/app/campaign/contract.py`](../backend/app/campaign/contract.py)
on the ground side and [`fsw-proto`](fsw-proto/) here. Neither is generated from
the other — see [Contract parity](#contract-parity).

## Layout

| crate | what it is |
|---|---|
| [`fsw-core`](fsw-core/) | `no_std`, no alloc, no hardware. Attitude, environment models, MEKF, control, modes, geometry. Builds for **both** the MCU and the host. |
| [`fsw-proto`](fsw-proto/) | `no_std` wire contract. Hand-written mirror of the ground segment's format. |
| [`fsw-sim`](fsw-sim/) | Host-side physics. SGP4 orbit, rigid-body dynamics, disturbance torques, sensor models. `std`, `f64`. |
| [`fsw-app`](fsw-app/) | Firmware binaries. RTIC, peripherals, telemetry. Cortex-M4F only. |
| [`xtask`](xtask/) | Test-tier runner. |

`fsw-core` compiling for both targets is load-bearing rather than stylistic: it
is what lets a 72-hour campaign run natively in seconds during development and
run on the emulated MCU for acceptance, **with any divergence between the two
being a finding rather than an ambiguity**. If a hardware type leaks in, that
property disappears silently, so CI checks it on every push.

## Target

**STM32F407VG** — Cortex-M4F, 168 MHz, 192 KB RAM, 1 MB flash. Chosen because
both prerequisites exist: Renode ships an STM32F4 platform and `stm32f4xx-hal`
is maintained.

The single-precision-only FPU is deliberate. `f64` is software-emulated at
roughly 50–100×, so the estimator and any onboard propagation must run in
`f32`. Whether the resulting numerical error sits above or below the TLE
uncertainty floor the ground segment documents is an open empirical question
and one of this project's actual deliverables — that is Gate B, and it has not
been run yet.

Renode's stock platform declares `cortex-m4` (no FPU) and a 72 MHz SysTick.
Both are overridden in [`platforms/fsw_stm32f407.repl`](platforms/fsw_stm32f407.repl);
the reasons are in the Gate A write-up.

## Running it

```bash
cargo xtask t0            # tier 0: unit + property tests, host, seconds
cargo xtask t1            # tier 1: closed-loop scenarios + phase 1 acceptance
cargo xtask t2            # tier 2: short Renode windows, firmware on the MCU
cargo xtask t3            # tier 3: full campaign in Renode (long, manual)
cargo xtask dual-target   # fsw-core builds for host AND thumbv7em-none-eabihf
cargo xtask gate-a        # measure emulated seconds per wall second
cargo xtask gate-b        # characterise f32 against the TLE uncertainty floor
cargo xtask telemetry     # export the acceptance runs as films for the viewer
cargo xtask help
```

Requires a stable Rust toolchain with the `thumbv7em-none-eabihf` target, and
Renode for `gate-a`. Verified against **Rust 1.97.1** and **Renode 1.16.0** —
Renode's peripheral behaviour moves between releases and Gate A is only
reproducible against a pinned one.

## What has been verified

**Phase 1 is complete.** All acceptance criteria pass with the flight computer
running in `f32`:

| criterion | budget | measured |
|---|---|---|
| Detumble from 15 °/s | under 0.5 °/s within 3 orbits | **0.0014 °/s**, crossing at **1.98 orbits** |
| Pointing, steady state | under 2° (95th pct) | **0.18°** |
| Estimator convergence | under 1° within 120 s | **31 s** |
| Estimator through eclipse | — | worst **0.22°** |
| Wheel momentum, 2 orbits | — | peak **6.7%** of storage |

Details, and three findings worth reading, in [`docs/phase-1.md`](docs/phase-1.md).

Also verified:

- **Attitude conventions** are defined in one place ([`fsw-core/src/attitude.rs`](fsw-core/src/attitude.rs))
  and held there by property tests: rotation is an isometry, the DCM agrees
  with the quaternion in the same direction, `q` and `−q` are one rotation,
  composition order matches application order, exp/log round-trips, and unit
  norm survives a million integration steps. Plus hard-coded handedness checks,
  because every property above would still pass under a globally mirrored
  convention.
- **The projected-area model** spans the commandable range the ground segment
  actually uses, and no attitude can escape it.
- **The atmosphere port** reproduces the ground segment's Python model to
  better than 1e-12 relative across an 80-point grid.
- **Contract parity** — see below.
- **Gate A** — see below.

**Phase 2 is complete.** The same `fsw-core` code runs on the emulated
STM32F407 under Renode, driven by the host physics over a virtual UART in
strict lockstep. Phase 1's scenarios reproduce:

| | native | emulated |
|---|---|---|
| estimator converges to 1° | 31 s | **37 s** |
| final estimator error | 0.057° | **0.054°** |
| deadline misses over 3 000 cycles | — | **0** |
| worst control cycle | — | **538 µs of a 100 ms budget (0.54%)** |
| peak stack | — | **2 568 bytes** |

The six-second convergence difference is not precision — both are `f32`. It is
a one-cycle difference in when the magnetometer sample reaches the filter, and
[`docs/gate-b.md`](docs/gate-b.md) says so rather than rounding it away.

**Phase 3 is complete.** A real three-day plan from the ground segment —
decoded from a committed golden vector, not reconstructed — flown end to end:

| criterion | result |
|---|---|
| campaign ratio (achieved ÷ planned area-time) | **0.997**, verdict `on_plan` |
| area tracking, steady state | **p50 0.12%, p95 0.91%** |
| downlinked integral vs what was flown | **0.56%** apart |
| peak wheel momentum | **25.9%** of storage |
| infeasible plan | refused, `area_unreachable`, naming the segment |
| pointing solver | **864** attitude evaluations per solve |

The ratio is computed exactly as `contract.py::evaluate_divergence` computes
it, so `on_plan` here means the ground segment would agree. Four findings worth
reading — including an attitude that was held to 0.07° and was still 20% wrong
— in [`docs/phase-3.md`](docs/phase-3.md).

Not yet built: onboard autonomy, fault injection and sharded acceptance
(phase 4).

## Watching it

The tables above are the evidence and they are not the behaviour. `cargo xtask
telemetry` re-runs four of the acceptance scenarios with their per-cycle record
kept instead of discarded, and writes them to `frontend/public/fsw/`; the
ground segment's UI replays them under **Flight Software**.

| film | what it shows |
|---|---|
| `detumble` | 15 °/s to rest under B-dot alone, wheels idle |
| `acquisition` | a cold start in eclipse, converging on one reference vector, then the fix at sunrise |
| `campaign-nominal` | the three-day plan, airflow sweeping the body frame once per orbit |
| `campaign-degraded` | the same plan with the wheels shrunk tenfold, degrading and saying so |

They are the acceptance scenarios themselves — same seeds, same vehicle, same
plan — rather than a demo built alongside them, so a change to the flight
software changes the films and the tests object first. What the viewer draws is
`fsw-sim`'s truth, including the projected area as a ram face sized in the same
metres as the vehicle; the estimator's own belief is drawn separately from it,
because the gap between the two is most of what the attitude films are about.

## Contract parity

The wire format has two hand-written implementations. Generating one from the
other would make them agree by construction, which sounds safer and is the
opposite: it moves the risk from "the two disagree" — detectable — to "the
shared generator is wrong" — not.

What makes two hand-written decoders safe is shared evidence. `backend/scripts/export_vectors.py`
emits 24 golden vectors into `backend/tests/vectors/`; both sides decode the
same files.

The **reject** half is the valuable half. Two decoders agreeing on well-formed
input is cheap. Agreeing on what is malformed, *and why*, is where independent
implementations drift — so each of the 15 reject vectors carries a reason
identifier, and both sides must refuse it for the **same** reason. A flight
decoder that accepted a plan commanding an area the vehicle cannot hold is the
failure the whole arrangement exists to prevent.

The suite also checks that re-encoding a decoded plan reproduces the ground
segment's bytes exactly, and that regenerating the vectors is byte-identical —
so an accidental change to the encoder fails loudly on the ground side rather
than silently on the flight side months later.

## Gate A — emulation speed

**16.2 emulated seconds per wall second** for a realistic 10 Hz control loop.
A 72-hour campaign costs about 4.4 wall-hours.

Three findings changed the design downstream:

1. **Renode does not fast-forward idle time by default.** A CPU executing `WFI`
   with no wakeup source at all still advances at 1.0× real time.
   `SetGlobalAdvanceImmediately` is required, and the phase 2 plan had assumed
   the opposite.
2. **The global quantum is the dominant knob**, worth an 8× swing, with a sweet
   spot at 10 ms — and it interacts with the SysTick tick rate.
3. **`libm`'s `sinf`/`cosf` use `f64` internally** for argument reduction, so
   nominally-`f32` code pulls in software-emulated doubles. Gate B has to
   account for this before its numbers mean anything.

Full method, tables and caveats: [`docs/gate-a.md`](docs/gate-a.md).

A fourth finding arrived when the HIL transport landed: **a polling UART read
makes the emulated run unusable.** Renode faithfully emulates every iteration
of a spin loop, so a firmware waiting on the link executes millions of
instructions doing nothing — 30 emulated seconds took minutes and pegged a
core. Sleeping in `WFI` instead costs the emulator nothing and gives **12.3
emulated seconds per wall second** including the round trip.

## Gate B — what `f32` costs

**Comfortably below the TLE uncertainty floor.** Over 72 hours the `f32`
propagator differs from `f64` by **123 m along-track**, against a TLE 1-sigma
of **14.8 km** — 0.8%, with a worst case of 3.2% at any horizon. The
estimator's contribution is a 0.022% projected-area error, which on a
kilometre-scale campaign is about a metre.

**Phase 4's onboard autonomy is viable and proceeds as written.**

One honest caveat, inherited from Gate A: `libm`'s `sinf`/`cosf` use `f64`
internally for argument reduction, so this is `f32` state and arithmetic with
double-precision transcendentals — not pure `f32`. Full method, tables and what
the measurement does *not* cover: [`docs/gate-b.md`](docs/gate-b.md).

## Limitations

- **No hardware has ever run this**, and none ever will. Every result is from
  emulation against a simulator.
- **Renode's peripheral fidelity is not silicon.** The CPU model, the UART
  timing and the interrupt latencies are approximations. `PerformanceInMips` is
  an *assumption* about the part's throughput, not a measurement of it, and
  every Gate A ratio scales inversely with it.
- **The vehicle properties are assumed.** Mass, inertia, area range, drag
  coefficient and centre-of-pressure offset are order-of-magnitude estimates
  for the vehicle class, inherited from the ground segment's `vehicles.json`,
  which is itself explicit that no operator publishes these numbers.
- **The wing geometry is a modelling choice.** The task brief specified a bare
  3U box (0.010–0.044 m²), but the ground segment plans campaigns for a
  SuperDove with deployed wings (0.020–0.100 m²) — a bare box physically could
  not achieve most of the areas it would be commanded. The wings are sized so
  the achievable envelope spans the commandable range, which is a defensible
  choice and still an assumption.
- **Gate B's result is bounded by its scenario.** One object, one epoch, one
  72-hour horizon. The ratio is worst at intermediate horizons (3.2% at 6 h),
  not at the extremes, so "0.8% at 72 h" is not the number to quote alone. A
  higher-drag or more eccentric object would move it.
- **`f32` here means `f32` state with `f64` transcendentals.** `libm`'s
  `sinf`/`cosf` reduce arguments in double precision, which the propagator
  leans on heavily. A genuinely single-precision `libm` would give a worse
  number and it is not known how much worse.
- **The onboard propagator is near-Earth SGP4 only.** The deep-space branch is
  not implemented. Out-of-domain element sets are refused rather than
  propagated with the wrong model, but phase 4's candidate list must be
  screened LEO objects.
- **The campaign layer is tested against truth, not against the estimator.**
  Phase 1 established what the estimator contributes; running both at once
  would make an area shortfall unattributable. They have not been run together
  over a multi-day campaign.
- **Campaign feasibility is reactive, not predictive.** The manager degrades
  when momentum is already high. It does not look ahead at the orbit's dumping
  geometry and refuse a segment it can predict it will not be able to hold.
- **"Area tracking tolerance" is not one number.** At maximum drag the vehicle
  sits at a stationary point of the projected-area function, so attitude error
  costs almost nothing; near minimum area the same error costs tens of
  percent. The meaningful figure is the area-time *integral*, which is what
  displacement depends on.
- **The ground station and battery models are minimal** — one station, a
  spherical Earth, one bus and a constant load. They exist so the comms and
  power terms have consequences, not to be a link budget or an electrical
  simulation.
- **Sensor and actuator models are idealised** relative to real parts. The gyro
  has a drifting bias and the magnetometer is corrupted by the torquers, both
  of which matter; but there is no scale-factor error, no misalignment, no
  temperature dependence and no wheel friction or tachometer noise.
- **The estimator's reference models are the simulator's truth models.** Model
  error is therefore not represented — only sensor noise is. A real
  magnetometer update also has to contend with the 20–30% difference between a
  dipole and the actual field, which would degrade the estimator numbers above.
- **The Renode test tiers are not run in CI.** Tiers 0 and 1 only. The cost of
  the higher tiers is characterised in the Gate A write-up but the sharding is
  not built.

## What this deliberately does not do

No orbit determination — the ground segment owns that. No attitude commands
crossing the uplink, areas only. No retraining of Orbital Watch's ML artifacts;
they are consumed frozen. No hardware abstraction beyond what the emulated
target needs.
