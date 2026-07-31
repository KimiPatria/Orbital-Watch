# Phase 1 — core dynamics and control

Host only, no emulator. The point of this phase is to get the physics, the
estimator and the controller right at `cargo test` speed, before anything has
to be debugged through Renode.

Run it:

```
cargo xtask t1
```

## Results

All seven acceptance scenarios pass. The flight computer runs in **`f32`**,
because that is what the target's FPU offers and therefore what has to actually
meet these numbers.

| criterion | budget | measured |
|---|---|---|
| Detumble from 15 °/s | under 0.5 °/s within 3 orbits | **0.0014 °/s**, crossed 0.5 °/s at **1.98 orbits** |
| Pointing, steady state | under 2° (95th pct) | **0.18°** (worst 0.27°) |
| Estimator convergence | under 1° within 120 s | **31 s** |
| Estimator through eclipse | — | worst **0.22°** across terminators, 38% of the run in shadow |
| Acquisition from eclipse | — | converges **8 s after sunrise** |
| Wheel momentum over 2 orbits | — | peak **6.7%** of storage |
| `f64` control run | — | 31 s, same as `f32` |

The `f64` control run exists so a failure can be attributed to the algorithm
rather than to precision. During development it earned its place immediately:
the first estimator failure reproduced identically in `f64`, which ruled out
precision in one run and pointed straight at the logic.

**This is not Gate B.** Both precisions converging at 31 s says the algorithm
works in `f32`; it says nothing yet about how the two trajectories diverge over
a multi-day campaign, which is the actual question.

## What was built

* **`fsw-core/attitude.rs`** — quaternion conventions, defined once and held
  there by 19 property tests.
* **`fsw-core/environment.rs`** — tilted rotating dipole field, analytic sun
  vector, cylindrical eclipse. Runs onboard, so it is generic over `f32`.
* **`fsw-core/mekf.rs`** — multiplicative EKF over attitude error and gyro
  bias, Joseph-form covariance update, chi-square innovation gate, TRIAD
  seeding.
* **`fsw-core/control.rs`** — B-dot detumble, quaternion tracking with
  gyroscopic feedforward, cross-product momentum dumping, magnetometer/torquer
  interleave.
* **`fsw-core/modes.rs`** — Detumble / Acquire / Nominal with hysteresis.
* **`fsw-sim/`** — SGP4 orbit from a real catalogue TLE, rigid-body dynamics
  with gravity gradient, aerodynamic and residual-dipole torques, sensor models
  with drifting bias and eclipse, and the closed-loop scenario runner.

## Three findings

### 1. A small covariance is not the same as a correct estimate

The first version let the loop leave Acquire once the filter's reported
uncertainty dropped below a threshold. Starting a scenario in eclipse — which
the FLOCK 4G-15 TLE epoch does, for 740 s — produced this:

```
t=600 s   Nominal   estimator error 32.2°   reported sigma 0.19°
```

The filter was **170 sigma wrong**, had declared itself converged, and the
wheel controller had closed around it.

The cause is observability. A magnetometer constrains two of three attitude
degrees of freedom; rotation about **B** is unobservable. But the covariance
does not stay honest about that — as the body tumbles, different directions
become momentarily observable and the variance collapses in all three. The
filter then gates out the very measurements that would have corrected it.

The fix is not a better tuning. Leaving Acquire now requires a **deterministic
two-vector fix**, not merely a small covariance, so the vehicle waits for
sunrise rather than trusting a confident number. A covariance says "consistent
with what I have seen"; it does not say "correct".

### 2. Mag-only operation corrupts the gyro bias, and resetting attitude is not enough

Attitude error and gyro bias are coupled — a slowly-rotating attitude error and
a bias look identical to the filter. With one reference vector it lacks the
information to separate them, so it attributes part of the unobservable
attitude error to bias.

A deterministic fix that says "your attitude was wrong" is therefore also
evidence that the bias learned during that period is wrong. Seeding attitude
while leaving the bias covariance tiny left the filter confidently holding a
corrupted bias, and because bias is only weakly observable, unwinding it took
**about 30 minutes**. Inflating the bias covariance and dropping the
attitude-bias cross-covariance on a coarse fix brought that to **under two
minutes**.

### 3. The ground segment's atmosphere docstring is stale

`backend/app/astro/atmosphere.py` says the model "returns 4.1e-13" at its
416 km ISS calibration anchor. It returns **4.804e-13**. The Rust port
reproduces that to the last bit — parity across an 80-point grid spanning
120–1200 km and five activity levels agrees to better than 1e-12 relative.

The code is self-consistent and the calibration argument survives: the anchor
is 3.9e-13, so the model is 23% high rather than 5% high, comfortably inside
the 25–35% the ground segment already charges itself via
`density_uncertainty_factor`. Only the number in the prose is wrong. Worth
fixing on the ground side; deliberately not "fixed" here to match the prose.

## Things that are modelled rather than idealised away

* **The torquer interleave costs real authority.** A 0.2 A·m² coil roughly
  10 cm from the magnetometer produces about 40 µT there, against an ambient
  field near 30 µT — sampling while driving does not give a noisy reading of
  the Earth's field, it gives a reading of the spacecraft's own coil. The
  simulator models that contamination explicitly, so the interleave is
  justified by a measurement rather than asserted. The torquers are off 30% of
  every cycle, and detumble takes correspondingly longer.
* **Magnetorquers have no authority about B.** Every control law computes only
  the achievable component. Momentum parallel to the field cannot be dumped,
  and the code returns zero rather than pretending.
* **Sun sensors return `Option`.** "The sun is not visible" is impossible to
  confuse with "the sun is at the origin".
* **Wheels saturate.** A wheel at its momentum limit cannot absorb more in the
  same direction, so phase 3's feasibility question has an answer.
* **Sensor latency.** The magnetometer is sampled at the end of a cycle and is
  not available to the control law until the next one.

## Numbers that are assumptions

Inertia `diag(0.041, 0.053, 0.019)` kg·m², 5 kg, wheels at 1 mN·m and
0.02 N·m·s, torquers at 0.2 A·m², residual dipole 3 mA·m², centre-of-pressure
offset 2 cm. All order-of-magnitude estimates for the vehicle class, consistent
with the ground segment's `vehicles.json`, none of them published figures.

The estimator's reference models are the *same functions* the simulator uses to
generate truth, so model error is not represented — only sensor noise is. A
real magnetometer update would also have to contend with the difference between
a dipole and the actual field, which is 20–30%.
