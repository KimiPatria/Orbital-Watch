# Phase 4 — onboard autonomy

Four deliverables. Each one found something.

| | result |
|---|---|
| [Onboard Pc](#onboard-collision-probability) | `f32` costs **3.0e-4** relative; found a `1 - cdf` cancellation that was also latent in the ground segment |
| [Fault injection](#fault-injection) | found the estimator could be left **180° wrong permanently**; fixed, now recovers to **0.14°** |
| [Predictive feasibility](#predictive-campaign-feasibility) | peak wheel momentum **86.6% → 67.9%** in the band where it matters, and the band is narrow |
| [Sharded tier 2](#sharded-emulated-acceptance) | three Renode windows fan across a CI matrix; verified on real Renode |

---

## Onboard collision probability

**The spacecraft can compute its own Pc, and the `f32` cost is 3.0e-4 relative
against ground truth.** That is four orders of magnitude below the uncertainty
in the quantity being computed, so what limits onboard assessment is the
catalogue, not the FPU.

Getting there found a numerical bug that had been sitting in the *ground*
segment's double-precision code, which is the part of this write-up worth
reading.

Run it with `cargo xtask phase4-pc`. The same comparison runs as
`fsw-sim/tests/phase4_acceptance.rs` so a regression fails CI.

### What was being asked

Gate B established what single precision costs the **propagator**: 123 m
along-track over 72 hours. That made onboard autonomy viable, but it measured
*position*, and a spacecraft does not act on position. It acts on a
probability.

So phase 4 asks the same question about Pc: if the flight computer builds the
covariance and runs the short-encounter integral itself, in `f32`, how far from
the ground segment's answer does it land?

### How it is measured

`backend/scripts/export_flight_model.py` emits two generated, committed files:

| file | what it holds |
|---|---|
| `fsw-core/src/generated/uncertainty_model.rs` | the frozen uncertainty artifact's quantile coefficients and conformal offsets |
| `fsw-sim/src/generated/conjunction_cases.rs` | 24 real screened encounters with the ground segment's own `f64` answer |

The cases are taken **at their TCA**, from each event's stored geometry. An
earlier version evaluated both objects at a common epoch instead; two catalogue
objects at an arbitrary instant are thousands of km apart, every Pc came out
exactly zero, and the comparison passed perfectly while measuring nothing. The
harness now refuses to report a verdict if more than half the cases have a zero
ground Pc, because a comparison against zeros agrees with any implementation.

Three quantities are separated, since pooling them makes a difference
unattributable:

1. **Formulation parity** — the same Rust source in `f64` against ground `f64`.
   A gap here is a porting error, not precision.
2. **Precision** — the same Rust source in `f32` against itself in `f64`.
3. **End to end** — features in, model evaluated onboard, covariance built
   onboard, against ground. What the spacecraft would really do.

#### Why generated rather than hand-written twice

The wire contract has two independent hand-written decoders on purpose:
generating one from the other would make them agree by construction and prove
nothing. The opposite argument applies to the uncertainty model. It is not a
protocol both sides must independently agree on — it is a frozen artifact the
flight software *consumes*. Hand-copying 60 coefficients and 60 conformal
offsets would add transcription risk with no compensating benefit, and would
let flight drift silently from the model the ground segment screens with.

### Results

| measurement | worst | mean | budget |
|---|---|---|---|
| uncertainty model, onboard `f32` vs artifact | 9.5e-7 | 2.4e-7 | 1e-5 |
| formulation parity (`f64` vs ground `f64`) | **2.3e-13** | 4.0e-14 | 1e-9 |
| precision (`f32` vs `f64`) | **3.0e-4** | 3.7e-5 | 1e-2 |
| end to end (onboard `f32` vs ground) | **3.2e-4** | 4.1e-5 | 1e-2 |

Formulation parity at 2.3e-13 says the port is faithful to thirteen digits.
The `f32` cost of 3.0e-4 is the phase 4 number.

**Phase 4's onboard assessment is viable.** The Pc values it operates on carry a
calibrated uncertainty band spanning two to three orders of magnitude — the
ground segment reports `pc_lo`/`pc_hi` for exactly this reason — so a
disagreement in the fourth decimal place is not a meaningful contributor to
anything a spacecraft would decide.

### The finding: `1 - cdf` is a trap in `f32`

The first `f32` implementation returned **exactly zero** on 13 of 19 cases where
the ground segment computed values around 1e-8. Not an approximation of zero — a
hard zero.

Chan's series needs the Poisson tail `P[Poisson(u/2) > m]`, and the obvious way
to write it is `1 - cdf`. Consider what `u` actually is here:

```
u = R^2 / (sx sy)
```

`R` is a combined hard-body radius of about 10 m. `sx` and `sy` come from TLE
position uncertainty, which after calibration is *tens of kilometres*. So

```
u ~ (0.01 km)^2 / (20 km * 20 km) ~ 2.5e-7
```

and the first term of the tail is `1 - exp(-u/2) = 1 - 0.999999875`.

The spacing between representable `f32` values just below 1.0 is 6e-8. So
`exp(-u/2)` rounds to **exactly 1.0**, the complement is exactly 0.0, and the
series sums to nothing. Every subsequent term is smaller.

The fix is to never form the difference. `exp_m1` computes `exp(x) - 1`
accurately for small `x`, giving the `m = 0` tail — the dominant term in this
regime — to full precision, after which the recurrence
`P[X > m+1] = P[X > m] - pmf(m+1)` carries terms that are negligible against it.

Worst `f32` error, before and after:

| | worst relative error |
|---|---|
| `1 - cdf` | **1.00** (returned zero) |
| `exp_m1` + tail recurrence | **3.0e-4** |

#### It was wrong on the ground too

With the flight side fixed, formulation parity got *worse* — 2.8e-6, up from
2.1e-8 — and the largest gap was on the smallest probability in the set.

That was the right way round. The Rust version no longer cancelled; numpy still
did. The 2.8e-6 was the ground segment's own `f64` cancellation error becoming
visible, not a flight defect. `f64` has the digits to survive `1 - 0.999999875`
where `f32` does not, but it still throws away about six of them, and on Pc
values near 1e-11 that showed.

`backend/app/astro/pc.py` now uses `math.expm1` and the same tail recurrence.
Formulation parity went to **2.3e-13**.

A port to a weaker precision made a latent defect in the stronger one
observable. That is an argument for the dual-precision arrangement this project
already runs on `fsw-core`, and it is why the `f64` reference is a reference
rather than an oracle.

### Gate B, restated against the calibrated model

`gate_b.rs` used to carry a hand-copied table of along-track sigmas taken from
the *uncalibrated* artifact. Recalibration moved along-track sigma by about 3x,
which would have quietly invalidated every ratio Gate B reports, since those
ratios are all measured against that floor. It now evaluates
`fsw_core::uncertainty::sigma_rsw_km` — the same transcoded constants flight
uses — so the failure mode is gone rather than merely fixed.

The conclusion strengthens:

| | old (uncalibrated floor) | now (calibrated floor) |
|---|---|---|
| along-track divergence at 72 h | 123 m | 123 m |
| TLE 1-sigma at 72 h | 14.8 km | **47.8 km** |
| ratio at 72 h | 0.8% | **0.3%** |
| worst ratio at any horizon | 3.2% | **0.9%** |

The `f32` divergence did not change — the same code runs. The floor it is
measured against got higher because the model stopped under-stating it.

### Limitations of the Pc measurement

- **The cases are one epoch.** 24 encounters from a single screening run
  against one catalogue snapshot. The Pc values span 6e-9 to 1.5e-7 and misses
  from 4.1 to 24.2 km, which is a fair spread of the regime this system
  operates in, but it is not a survey.
- **No search, only evaluation.** These cases hand the flight software the
  encounter geometry. Finding the TCA onboard — a coarse scan and a parabola
  fit over a candidate list — is not built, and its cost is not characterised.
- **`f32` here still means `f32` state with `f64` transcendentals**, inherited
  from Gate A: `libm`'s `expf`/`lnf` reduce arguments in double precision, and
  this routine leans on `exp` heavily. A genuinely single-precision `libm`
  would give a worse number and it is not known how much worse.
- **This ran natively, not under Renode.** The arithmetic is identical, but the
  timing cost of a Pc evaluation on the emulated MCU is not measured, so
  nothing here says how many candidates fit in a control cycle.
- **The uncertainty model is transcoded, not re-derived.** If the generated file
  is stale, flight and ground disagree. `phase4_acceptance.rs` checks the
  transcoded model against the artifact's own numbers on every run, which
  catches staleness but only for the objects in the exported cases.
- **Pc is only as good as the covariance.** The ground segment is explicit that
  these are order-of-magnitude screening indicators built on modeled
  uncertainty, not operational Pc from tracked covariance. Computing the same
  quantity onboard does not improve it.

---

## Fault injection

`fsw-sim/src/faults.rs` injects scheduled hardware faults; acceptance lives in
`fsw-sim/tests/phase4_faults.rs`. Faults sit *outside* the sensor models, so a
"faulty" sensor cannot accidentally ship into a clean run, and every window is
fixed and seeded — a fault that appears at a random time produces a test that
fails once a fortnight and cannot be bisected.

| fault | behaviour |
|---|---|
| magnetometer dropout | coasts to 5.07°, back to 0.13° after |
| magnetometer **stuck** | 5.15° during, 0.23° after recovery |
| gyro dropout | body rate stays under 0.47 °/s, estimator back to 1.20° |
| gyro **bias step** (0.3 °/s) | 49.3° transient, settles at **0.14°** |
| sun sensor lost from cold | **never enters Nominal** — the two-vector gate holds |
| sun sensor lost after fix | 0.12° during, 0.13° after |

An empty injector is asserted bit-identical to no injector at all. Without that
guard, every acceptance number measured before phase 4 would silently be
measuring something else.

### The finding: an innovation gate can defend the wrong state

The gyro bias step originally left the estimator **180° out, permanently**. It
never recovered.

The mechanism is worth stating carefully, because the component that failed was
working exactly as designed. The MEKF gates measurements on their innovation, so
one wild magnetometer sample cannot drag the attitude. But the gate cannot tell
*which* side of the comparison is wrong. When the gyro develops a hard bias the
propagated attitude walks away from truth, every perfectly good vector
measurement then looks like an outlier, and the filter rejects them all —
**protecting a wrong state with the mechanism built to protect a right one**.
The more wrong it got, the more confidently it refused the evidence.

This is the same failure the two-vector mode gate exists to prevent at
acquisition, arriving by a different route: confident, and wrong.

The fix reads sustained rejection as evidence against the *propagation* rather
than against the sensors. After `reacquire_after_rejections` cycles (300, i.e.
30 s at 10 Hz) the flight computer drops its attitude fix, inflates the
covariance so the next good measurement is not rejected by the very covariance
that has gone wrong, falls back to Acquire with the wheels idle, and re-acquires
from geometry. `Mekf::inflate` exists for this and only ever widens — a filter
that is already uncertain must not be made artificially confident.

| | worst | settled |
|---|---|---|
| before | 152° | **180°**, permanent |
| after | 49.3° | **0.14°** |

Phase 1 is unchanged by it: estimator still converges in 31 s to 0.057°,
pointing p95 still 0.182°, detumble still 0.0015 °/s, campaign ratio still
0.997 `on_plan`.

---

## Predictive campaign feasibility

The manager used to degrade only once momentum was already above 75% of storage.
That is a thermostat, and it assumes the disturbance is slow relative to the
response. Holding a high-drag attitude loads the wheels through
gravity-gradient torque, and once they saturate the vehicle stops holding the
commanded area *whatever* the manager then decides — the authority is gone.

`MomentumForecast` tracks the rate momentum is actually accumulating at (EWMA,
fixed storage, `no_std`) and projects it forward `lookahead_s`. If the wheels
will not have authority in 600 s, it degrades now, while degrading still helps.

The rate is **measured, not modelled**. Predicting the torque would need the
attitude, the density, the field geometry and the dumping opportunity over the
horizon, every one of which the flight software cannot check. The observed rate
already contains all of it, including whatever momentum dumping has actually
been achieving — the term a geometric prediction would get most wrong. The cost
is that it cannot see a change that has not started yet; this turns a late
reaction into an early one, not a prediction into a certainty.

### The band where it matters is narrow, and that is the honest result

From `examples/momentum_lookahead_sweep.rs`, 3 h of the golden-vector plan:

| wheel storage | reactive peak | predictive peak | |
|---|---|---|---|
| 0.0015 Nms | 100.2% | 100.6% | disturbance exceeds authority; no policy helps |
| **0.0025 Nms** | **86.6%** | **67.9%** | acting early changes the outcome |
| 0.0040 Nms | 54.1% | 54.1% | never approaches the threshold |
| 0.0150 Nms (nominal) | 14.4% | 14.4% | correctly does nothing |

Peak momentum is the metric, not degraded-cycle count: degrading more is the
cost, not the goal. At 0.0025 Nms the area-time ratio moves 0.053 → 0.052, so
19 points of wheel authority cost about one part in fifty of delivered
area-time.

Below the band the predictive configuration is *marginally worse* — 100.6%
against 100.2%. It degrades earlier, delivers less, and saturates anyway. That
is recorded rather than tuned away: the feature has a domain, and outside it the
honest answer is that the wheels are too small for the plan.

The nominal campaign is untouched (0 degraded cycles, ratio 0.997), and a test
asserts the lookahead does not fire on a healthy campaign — a predictor that
degrades healthy plans is a worse failure than reacting late, because the
campaign under-delivers and the telemetry says it was deliberate.

---

## Sharded emulated acceptance

`cargo xtask t2 --shard i/n` runs only the windows belonging to shard *i*. Each
window is an independent Renode process on its own port with no shared state, so
they fan out with no coordination, and a window keeps its port assignment
whichever shard picks it up — two shards on one machine must not collide.
Verified against Renode 1.16.0:

| shard | window | emulated s / wall s | deadline misses |
|---|---|---|---|
| 1/3 | acquisition in sunlight | 12.80 | 0 |
| 2/3 | eclipse entry | 14.30 | 0 |
| 3/3 | detumble under magnetic control | 15.48 | 0 |

CI runs the three as a matrix with `fail-fast: false`: the windows probe
different transients, and knowing which ones survived is most of the diagnostic.
Wall time per job becomes the slowest single window rather than their sum, which
is what lets emulated acceptance run on every push rather than nightly. A matrix
wider than the work prints "no windows in this shard" and goes green, rather
than looking like a passing test run.

Tier 3 is still not in CI. Gate A puts a 72-hour campaign at several
wall-hours, which is beyond what sharding buys back on a three-window suite.

---

## Watching it

`cargo xtask telemetry` exports a fifth film, **`fault-recovery`** — the same run
as `phase4_faults.rs::gyro_bias_step_is_absorbed_by_the_bias_state` with its
per-cycle record kept instead of discarded, so a change to the recovery logic
changes the film and the test objects first. Watch the estimator error climb
while the reported sigma stays small, then the re-acquisition counter tick.

## What is still not built

- **Onboard TCA search.** The comparison hands the flight software the encounter
  geometry. Finding the TCA onboard — a coarse scan and parabola fit over a
  candidate list — is not built, and its cost per control cycle is unmeasured.
- **Fault injection under Renode.** The faults run natively. The HIL transport
  deliberately injects none: what is under test there is the real firmware over
  the real link, and a second variable would make a divergence unattributable.
- **Uplink corruption arriving mid-campaign** as a scheduled fault. The
  decoder's reject path is covered by the 15 reject vectors in the contract
  suite, but not as a fault that lands during flight.
- **Wheel storage loss** is modelled in `FaultKind` and exercised by unit tests,
  but has no campaign-level acceptance scenario of its own; the undersized-wheel
  run covers the same ground from a fixed configuration.
- **Fault recovery is one policy, tested against six faults.** It is not a
  systematic FDIR design, and there is no fault tree behind it.
