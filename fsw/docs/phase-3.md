# Phase 3 — drag campaigns

This is where the flight software becomes specific to the mission. Everything
before it was a competent CubeSat ADCS; this is the part that executes a
differential-drag avoidance campaign.

```
cargo xtask t1        # includes the phase 3 acceptance suite
```

## Results

A real three-day plan from the ground segment, flown end to end:

| criterion | result |
|---|---|
| Campaign ratio (achieved ÷ planned area-time) | **0.997** — verdict `on_plan` |
| Area tracking, steady state | **p50 0.12%, p95 0.91%** |
| Downlinked integral vs what was actually flown | **0.56%** apart |
| Peak wheel momentum | **25.9%** of storage |
| Infeasible plan refused | yes, `area_unreachable`, naming the segment |
| Pointing solver cost | **864** attitude evaluations per solve |

The plan is `backend/tests/vectors/uplink_nominal.bin` — a committed golden
vector produced by the same `contract.py` the planner uses, at the real vehicle
envelope from `vehicles.json`. It is decoded, not reconstructed.

The ratio is computed exactly as `contract.py::evaluate_divergence` computes
it, so `on_plan` here means the ground segment would also call it `on_plan`.

## The area-to-attitude solver

A commanded area is **one scalar constraint on three attitude degrees of
freedom**. Two are left over, and they are most of the attitude sphere:
rotation about the velocity vector is entirely free, and the velocity direction
in body coordinates is constrained only to a one-parameter curve.

Those two degrees of freedom are contested:

* **power** wants the wings facing the sun,
* **drag** wants the same wings broadside to the airflow,
* **comms** wants the antenna on the ground station during a pass,
* **momentum** wants an attitude whose gravity-gradient torque is not
  filling the wheels,
* **slew cost** wants to not move.

Because the wings carry both the drag area and the solar cells — by
construction of the vehicle — drag and power contend for the *same axis*. That
is what makes this an arbitration rather than a drag solution with a decorative
power term.

The method is the one the plan committed to: parameterise the feasible set,
evaluate a coarse grid, take the minimum. 16 azimuths × 2 curve branches × 2
hemispheres × 12 rolls, plus the analytic extremes, is 864 evaluations —
affordable at once per minute on a 168 MHz M4F, and deliberately not anything
cleverer.

Two details that are not obvious until the grid exists:

* **The extremes must be added analytically.** Maximum area is a single point
  on the sphere (`c/|c|`, by Cauchy–Schwarz), not an arc, so a finite azimuth
  grid always misses it — and "maximum drag" is the command a campaign spends
  most of its time issuing.
* **Infeasible azimuths are clamped, not skipped.** Each azimuth contributes
  its closest reachable point and an area-error term in the cost decides
  between them. The solver then degrades to "nearest achievable" instead of
  returning nothing.

## Four findings

### 1. Solving against inertial velocity produces an attitude that is perfectly held and wrong

The pointing error was **0.07°** and the achieved area was **20% off the
command**. Both numbers were true.

Drag acts along the airflow, and the atmosphere co-rotates with the Earth —
a few hundred m/s against 7.6 km/s, about two degrees of direction. Two degrees
sounds ignorable. Near *minimum* area it is a fifth of the area, because the
vehicle is on the steep part of the projected-area curve there.

The solver now targets `v − ω_earth × r`, which flight software can compute
from what it already has.

### 2. Area sensitivity to attitude is wildly non-uniform across the envelope

At maximum drag the vehicle sits at a *stationary point* of the area function,
so first-order attitude error costs nothing. At minimum drag it sits on the
steepest part, and the same error costs tens of percent.

A single "area tracking tolerance in percent" is therefore not a meaningful
specification across the envelope. What is meaningful is the **integral**,
which is what displacement actually depends on and what the ground compares —
and the integral is good to 0.56% because pointing error is zero-mean and
averages out.

### 3. A rotating command needs feedforward, not more gain

The commanded attitude is fixed relative to the velocity frame, which sweeps a
full turn every 94 minutes — 3.8°/min. That is a **ramp** input, and PD control
has an irreducible steady-state lag to a ramp of roughly
`ω_cmd / (2ζω_n)` — measured at about 4°.

Two changes removed it: the solution is stored in velocity-frame terms and
rebuilt against the current airflow direction every control cycle rather than
frozen at solve time, and the known commanded rate is fed forward so the
controller damps the rate *error* instead of the rate.

### 4. The manager must look at momentum peaks, not momentum samples

The campaign manager runs once a minute. Wheel momentum moves on the magnetic
dumping timescale, which is faster. Handing it the instantaneous value at the
moment it happens to look meant it **missed saturation entirely** — wheels
pinned at 100% for minutes at a time, and the plan never degraded.

It now receives the high-water mark since the previous solve. What it needs to
know is whether the wheels have been near full *at all*, not whether they
happen to be full right now.

A fifth, smaller one: at a slew weight of 0.15 the solver commanded a **142°
slew for no change in area at all**, hopping between equivalent points on the
constraint curve. Every such slew costs wheel momentum — the resource the
campaign is already short of — and buys nothing. The weight is now 0.5.

## Feasibility is a real answer

Holding maximum drag may be impossible for reasons that have nothing to do with
drag: a high-area attitude is an extreme attitude, gravity-gradient torque
scales with how far the principal axes are from local vertical, and
magnetorquers have no authority about **B**. The wheels can fill before the
orbit offers a window to empty them.

When that happens the manager degrades the commanded area toward the minimum —
a less extreme attitude, less gravity-gradient torque — and reports
`STATUS_DEGRADED` while continuing to downlink the *planned* area so the ground
can see the gap. With hysteresis, so a vehicle hovering at the threshold does
not oscillate between commanded and degraded areas, which would be worse for
momentum than either.

Demonstrated by shrinking the wheels by an order of magnitude: momentum reaches
100%, and 9 600 cycles report `DEGRADED` rather than silently under-delivering.

## Power can override the drag command

The commanded area is the mission's objective, but a flat battery ends the
mission. Below a state-of-charge threshold the solver is permitted to abandon
the commanded area in favour of a sunlit attitude, and reports
`AreaOverriddenForPower` when it does.

The override is *visible*, which is the point. A campaign that quietly
under-delivers because the vehicle was managing its power budget is
indistinguishable on the ground from one that under-delivered because the drag
model was wrong.

## Refusal

Two kinds, both with reasons:

* **At accept time** — `wrong_satellite`, `stale_plan_id`, `already_expired`,
  and `area_unreachable`. The last is the one the contract cannot make: the
  message's own header bounds come from `vehicles.json`, which is an
  *assumption* about the vehicle. The projected-area geometry is what the
  vehicle actually has. A plan built from wrong vehicle properties passes every
  structural check and is still unflyable, and this is where that surfaces —
  naming the segment and the requested area so the ground can fix it.
* **At execution time** — degradation, above.

## Limitations specific to this phase

- **The campaign layer is tested against truth, not against the estimator.**
  Phase 1 established what the estimator contributes; feeding both in at once
  would make an area shortfall unattributable. The two have not been run
  together over a multi-day campaign.
- **The ground station model is one station and a spherical Earth.** Good
  enough to decide "point the antenna roughly there"; not a link budget.
- **The battery model is one bus and a constant load.** It exists so the power
  term has consequences, not to be an electrical simulation.
- **Feasibility is reactive, not predictive.** The manager degrades when
  momentum is already high. It does not look ahead at the orbit's dumping
  geometry and refuse a segment it can predict it cannot hold — which is the
  stronger version of this the brief describes, and it is not built.
- **The plan is a golden vector, not a live planner output.** Producing one
  requires running the screening pipeline against live TLEs; the vector is
  generated by the same `contract.py` at the same vehicle envelope, which
  makes it representative but not identical to an end-to-end run.
