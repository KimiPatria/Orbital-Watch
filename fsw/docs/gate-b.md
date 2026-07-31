# Gate B — what does single precision cost?

**Question.** The target's FPU is single-precision only, so the estimator and
any onboard propagation run in `f32`. Does the resulting numerical error sit
above or below the TLE uncertainty floor the ground segment already documents?

**Answer.** Comfortably below, by two orders of magnitude on the measurement
that matters. Over 72 hours the `f32` propagator differs from `f64` by **123 m
along-track** against a TLE 1-sigma of **14.8 km** — **0.8%**. The worst ratio
at any horizon is **3.2%**. The estimator's contribution is smaller still.

**Phase 4's onboard autonomy is viable on this hardware and proceeds as
written.**

Reproduce with:

```
cargo xtask gate-b
```

## The bar

The ground segment's frozen model (`backend/ml_artifacts/uncertainty_model.json`,
25 020 samples over 7 769 objects) gives the along-track 1-sigma for
FLOCK 4G-15 — perigee 471.5 km, e = 0.000563, B\* = 4.06e-4:

| TLE age | σ_R | σ_S (along-track) | σ_W |
|---|---|---|---|
| 0 | 0.060 km | **0.626 km** | 0.034 km |
| 1 day | 0.186 km | **3.04 km** | 0.125 km |
| 2 days | 0.360 km | **7.67 km** | 0.269 km |
| 3 days | 0.575 km | **14.78 km** | 0.461 km |

Along-track is the right axis to test against. It is the largest by an order of
magnitude, it is the axis differential drag actually moves the vehicle along,
and it is the axis the ground segment's own README flags as the model's weakest
(2σ holdout coverage 0.772 against a 0.954 target).

## 1. Propagator divergence — the measurement that decides it

The same SGP4 source, monomorphised twice, from identical elements.

| horizon | radial | **along-track** | cross-track | TLE σ_S | ratio |
|---|---|---|---|---|---|
| 30 min | −0.1 m | −1.2 m | 0.3 m | 647 m | 0.2% |
| 1 h | −0.2 m | −5.2 m | −1.0 m | 669 m | 0.8% |
| 6 h | −0.1 m | −29.3 m | 0.9 m | 929 m | **3.2%** |
| 24 h | 1.4 m | −86.3 m | 0.8 m | 3 041 m | 2.8% |
| 48 h | 0.3 m | −74.1 m | 2.5 m | 7 670 m | 1.0% |
| 72 h | 1.6 m | **−122.8 m** | 1.1 m | 14 784 m | **0.8%** |

Radial and cross-track stay under 3 m throughout. The along-track error grows
roughly linearly rather than quadratically, which is what a phase error from
accumulated rounding in the mean-motion terms looks like — and it grows more
slowly than the TLE uncertainty it is competing with, so the ratio *improves*
with horizon.

**This number is uncontaminated.** The port is bit-exact against the
independent `sgp4` crate in `f64` — 0.000 m over 72 hours, checked every ten
minutes in `tests/propagator_parity.rs`. There is no model error hiding inside
the precision figure.

## 2. Estimator divergence, isolated

One `f64` physics run produces a sensor stream; both estimators consume that
identical stream, with no control feedback, so nothing differs but the
arithmetic.

Over 24 hours:

- worst `f32`/`f64` attitude split: **0.0054°**
- worst resulting projected-area error: **0.022%**

Attitude error only matters to this mission through area. A drag campaign's
entire output is the integral of frontal area over time, so a 0.022% area error
is a 0.022% displacement error — on a campaign designed to move the vehicle
several kilometres, that is **on the order of a metre**, against a 626 m floor.

Both filters track truth to within 0.04–0.12° throughout, and neither is
systematically better than the other; the split is noise-like rather than
divergent.

## 3. Closed-loop divergence

Each precision flying its own vehicle — the operational number, including
control as well as estimation:

| | pointing p95 | worst estimator error |
|---|---|---|
| `f32` | 0.1695° | 0.1988° |
| `f64` | 0.1697° | 0.1987° |
| difference | **0.0002°** | **0.0001°** |

## 4. Native versus emulated

Phase 2's acceptance requires phase 1's scenarios to reproduce under emulation.
The same `fsw-core`, same scenario, `f32` both times:

| | converged to 1° | final estimator error |
|---|---|---|
| native | 31 s | 0.057° |
| emulated (Renode) | 37 s | 0.054° |

The six-second difference is **not** precision — both runs are `f32`. It is a
one-cycle latency difference in when the magnetometer sample reaches the
filter: the native runner offers the sample during the sub-step loop *after*
the control cycle, while the HIL firmware receives it in the reply and uses it
in the *same* cycle. Both are defensible models of a real sensor; they are not
the same model, and the six seconds is the cost of that difference.

## The `libm` caveat from Gate A, resolved

Gate A found that `libm`'s `sinf`/`cosf` use `f64` internally for argument
reduction, so nominally-`f32` code already pays for software doubles. That
matters for Gate B in a way worth stating plainly: **part of the reason the
`f32` results are this good is that the transcendentals are not actually
computed in single precision.**

This is not a flaw in the measurement — it is what the flight code genuinely
does, and the propagator calls `sin`, `cos` and `atan2` heavily. But it means
the honest claim is "`f32` state and arithmetic with `f64` argument reduction
in the transcendentals", not "pure `f32`". A genuinely single-precision `libm`
would give a worse number, and how much worse is not known.

The cost is in cycles, and it is affordable: the emulated control cycle's worst
case is **538 µs against a 100 ms budget — 0.54% duty**, with zero deadline
misses over 3 000 cycles.

## Method, and what it is not

Each measurement isolates exactly one variable:

- **§1** differences the same source at two precisions from the same elements,
  with port error independently shown to be zero.
- **§2** feeds both filters a byte-identical sensor stream so there is no
  trajectory divergence to confound the arithmetic.
- **§3** lets both close their own loops, which is the operational case but
  conflates estimation with control — reported *after* the isolated numbers so
  it cannot be mistaken for them.

**What this does not measure.** Model error, everywhere. The estimator's
reference models are the simulator's truth models, so the 0.022% area figure is
a precision bound and not an accuracy claim — a real magnetometer update also
contends with the 20–30% difference between a dipole and the actual field. The
propagator comparison likewise says nothing about how well SGP4 itself predicts
where the vehicle will be; that is what the TLE uncertainty model is for, and
it is exactly the floor being compared against.

**Scenario dependence.** One object, one epoch, one 72-hour horizon. A higher
B\*, a more eccentric orbit, or a longer horizon would all move the numbers,
and the ratio is most adverse at intermediate horizons (3.2% at 6 h) rather
than at the extremes — so "0.8% at 72 h" is not the number to quote in
isolation.

## What to do with this

- **Phase 4 proceeds as written.** Onboard TCA refinement and Pc evaluation in
  `f32` are defensible on this hardware; the precision error is 30–100× smaller
  than the uncertainty already inherent in the elements being propagated.
- **Keep the propagator's `f64` reference.** It costs nothing on the host and
  it is what makes the claim checkable.
- **State the `libm` caveat wherever the `f32` claim is made.** It is the one
  place this result is softer than it looks.
- **Re-measure if the vehicle changes.** A higher-drag object spends more of
  its error budget in the terms that rounded worst here.
