# Orbital Collision Watch

Conjunction screening for a watchlist of satellites against the full public
tracked-object catalog. The system combines a learned TLE-uncertainty model
that feeds the collision-probability math, a maneuver detector trained on
TLE history, a differential-drag avoidance planner for propulsion-less
CubeSats, a React + Three.js operations UI, and a thin, threshold-gated
LLM briefing layer that degrades gracefully to $0.

**Stack:** FastAPI + SQLite + numpy/SGP4 backend, offline training scripts
with frozen JSON artifacts, React (Vite) + react-three-fiber frontend,
GitHub Actions scheduling. Every data source has a real free tier.

---

## How it works

```
CelesTrak GP groups ──┐
(SATCAT reference) ───┤   ingest    ┌──────────────┐  sieve + coarse   ┌────────────┐
                      ├────────────►│ SQLite store │──────────────────►│ screening  │
Space-Track (opt.) ───┘             │  tle_history │   SGP4 batches    │ TCA refine │
                                    └──────┬───────┘                   └─────┬──────┘
                                           │ accumulates daily              │ Pc needs σ
                             training/ (offline) ─────────┐          ┌──────▼──────────┐
                             build_error_dataset          │ frozen   │ uncertainty     │
                             train_uncertainty   ─────────┼─────────►│ model: quantile │
                             train_anomaly                │ artifacts│ reg + conformal │
                                                          └─────────►│ maneuver detect │
                                                                     └──────┬──────────┘
                                    threshold gate (Pc or miss) ────────────┤
                                    ┌───────────────────────────┐           │
                                    │ briefing: ONE LLM call,   │◄──────────┘
                                    │ daily cap, template       │           │
                                    │ fallback                  │           │
                                    └───────────────────────────┘           │
CelesTrak space weather ──► F10.7 / Ap ──┐                                  │
(observed + 45-day forecast)             ▼                                  │
                              ┌──────────────────────┐   drag schedule      │
                              │ drag-campaign planner│◄─────────────────────┘
                              │ (steerable assets)   │   re-scored through
                              └──────────┬───────────┘   the SAME chain
                                         ▼
                              uplink command (DRGC v1) ──► flight software
                                                           (fsw/, this repo)
```

### Screening

Three stages, mirroring how real screening services stay tractable:

1. **Apogee/perigee sieve**: discard every catalog object whose altitude
   band cannot intersect the asset's band (+50 km pad).
2. **Coarse sampling**: batch-propagate survivors on a shared time grid
   (SGP4's C kernel via `SatrecArray`). The capture radius is sized so a
   true sub-threshold approach cannot hide between samples:
   `capture = threshold + v_rel_max · Δt/2`.
3. **Refinement**: re-sample flagged windows at 1 s and fit a parabola to
   the *squared* distance for a sub-second TCA, then compute geometry and
   probability. Squared, because under straight-line relative motion
   d² = miss² + v²(t − tca)² is exactly quadratic. The distance itself is
   V-shaped at km misses. Until 2026-12-02 the fit used it, which put TCA up
   to 84 ms late and overstated the miss by up to 4 km. On one frozen-clock
   screening that kept 4 true sub-km passes (0.41-0.83 km) above the 1 km
   alert gate. Now TCA is within 0.1 ms and the miss within 1 m.
   Events stored before the fix were re-derived in place from their original
   TLEs with `backend/scripts/recompute_conjunctions.py` (dry-run by default,
   writes a DB backup first); each row keeps its previous values in its
   geometry JSON under `recomputed.previous`.

Quasi-co-orbital pairs, such as docked vehicles or formation flyers, are
excluded via a relative-speed floor. They are not conjunctions, and the
short-encounter Pc formulation does not apply to them.

### The ML layer

**1. TLE uncertainty model.** Public TLEs ship with no covariance, and this
project does not fabricate one. Instead it learns how SGP4 position error
actually grows with TLE age: for successive TLEs of the same object,
propagate the older one to the newer one's epoch and measure the difference
in the newer TLE's RSW frame. At catalog scale that yields a usable error
signal.

The interesting part is what happens to that signal afterwards, because the
first version of this model got it wrong in a way worth describing.

*What the first version did.* It fitted `log σ = coef · features(age,
perigee alt, ecc, B*)` by OLS on `log|err|` with a half-normal intercept
correction - a correction that is only valid if the errors are Gaussian.
Holdout 2σ coverage came out at **0.81 / 0.77 / 0.84** against a 0.954
target. It also trimmed the top 0.1% of errors before fitting, discarding
exactly the tail whose under-coverage was the defect.

*Where the tail actually came from.* Debris and spent rocket bodies have no
propulsion. Split the same dataset by SATCAT object type and the along-track
|z| at the 95.4th percentile is **2.38 for debris** - against a Gaussian
ideal of 2.0 - but **10.2 for payloads**. The heavy tail was overwhelmingly
unmodelled maneuvers, not propagation physics. The model was learning "SGP4
error plus unmodelled burns" and reporting it as "SGP4 error".

*What it does now.* Two layers, neither of which assumes a distribution:

- **Quantile regression** (pinball loss, IRLS, pure numpy) on `log|err|`,
  one coefficient vector per component per probability level. Predicting the
  quantile directly beats predicting a scale and multiplying by a Gaussian z:
  it cut pinball loss by 58% on along-track.
- **Split-conformal calibration, Mondrian by orbit regime.** On a held-out
  calibration split the residual `log|err| − predicted quantile` has its
  (1−α) empirical quantile taken per regime; adding it back gives
  finite-sample, distribution-free coverage *whether or not layer 1 is any
  good*. Per-regime rather than global because conditional coverage is not
  implied by marginal coverage, and measurably so - a single global
  multiplier tuned to fix GEO over-inflates high LEO by an order of
  magnitude.

The training set is also maneuver-screened first, using the frozen detector
below: a TLE pair that brackets a burn measures the burn, not propagation.
So the model is explicitly conditional on *no detected maneuver*, which
matches what the system already claims elsewhere - a flagged secondary
invalidates its screening.

Measured on held-out **objects** (not rows - rows from one object are
heavily correlated):

| component | 1σ | 2σ | 3σ | 2σ before |
|---|---|---|---|---|
| radial (R) | 0.687 | **0.955** | 0.997 | 0.784 |
| along-track (S) | 0.665 | **0.947** | 0.997 | 0.696 |
| cross-track (W) | 0.657 | **0.947** | 0.997 | 0.855 |

A Student-t maximum-likelihood scale model was tried and **rejected**: it
fitted ν of 0.5–1.8 (no finite mean) and its raw coverage was *worse* than
OLS, because it fits the body and ignores the tail. That is recorded in the
artifact under `rejected_models` rather than quietly dropped.

Training exports a frozen JSON artifact; live inference is a numpy dot
product plus an additive log-space offset. Until trained, a clearly-labeled
physics prior ships in-repo, and every API response carries both the
provenance (`prior` vs `tle_history`) and the calibration status - because
"modeled uncertainty" and "modeled uncertainty with a measured coverage
guarantee" are different claims.

**2. Maneuver and anomaly detection.** Between consecutive TLEs, per-day
element rates (mean motion, eccentricity, inclination, RAAN/argp residuals
after subtracting the analytic J2 secular drift) are scored against robust
per-regime statistics (median and MAD) learned offline from the same
history. Element rates do not move independently - a genuine in-plane burn
changes mean motion and eccentricity together - so the decision score is the
robust **Mahalanobis** distance over the z vector, while the per-feature z
vector is still what names which element moved.

The threshold is **measured, not assumed**. There is no public maneuver log
to score against, but debris and rocket bodies cannot maneuver, so their flag
rate *is* a false-positive rate. That gives a labeled-negative set and an
unlabeled mixture - a positive-unlabeled setting - and the operating point is
chosen at a target FPR on the population that physically cannot fire:

| | threshold | FPR (no propulsion) | flagged (payloads) | implied prevalence |
|---|---|---|---|---|
| previous | 419.5 | **0.000%** | 0.76% | - |
| current | 21.9 | 1.01% | 15.5% | **14.6%** |

The previous threshold came from an assumed contamination rate applied to a
heavy-tailed score distribution, and the detector it produced was inert. The
most-flagged objects under the current one are Starlink and Kuiper, which is
the face-validity check that matters. `training/eval_anomaly.py` produces the
full sweep and the score-function comparison.

Train and serve parity is structural: training scripts import the same
feature module the live pipeline serves with (`backend/app/ml/features.py`),
including the scoring functions themselves, so the score a threshold was
calibrated against is the score that threshold is later applied to.

### PI-GAT uncertainty model (opt-in)

The quantile model above is marginal: it gives three per-component widths
from four inputs (age, perigee altitude, eccentricity, B\*) and says nothing
about how the components co-vary. Pc integrates a full covariance projected
onto the encounter plane, so the off-diagonal terms change the answer.
**PI-GAT** is a second model that predicts a full 3x3 RSW covariance (and a
mean error) per TLE:

- **Graph.** An edge-conditioned GATv2 over the catalog links each TLE to its
  orbital-shell neighbours, using only TLEs with epoch strictly before the
  query's snapshot day.
- **Covariance head.** A Cholesky head makes the covariance positive-definite
  by construction.
- **Physics residuals.** Secular Clohessy-Wiltshire / Schweighart-Sedwick J2
  terms plus a drag term driven by a learned exospheric-temperature offset.
- **Calibration.** The same Mondrian split-conformal calibration per regime,
  applied to the Mahalanobis radius as well as to each component.

It is trained offline on GPU with torch and served as plain JSON weights
through a numpy forward pass, so the backend still never imports a training
stack.

Measured once on the pre-registered test split (the same held-out objects as
the table above: 12,430 pairs, 3,552 objects; full report in
[`docs/pigat.md`](docs/pigat.md)):

| | v2 (quantile) | PI-GAT |
|---|---|---|
| marginal coverage at 2σ, R / S / W | 0.955 / 0.947 / 0.947 | 0.954 / 0.949 / 0.947 (3-seed mean) |
| median 2σ half-width, R / S / W | 1.93 / 35.2 / 0.61 km | 0.69 / 19.8 / 0.42 km (3-seed mean) |
| joint 95.4% ellipsoid coverage | 0.9531 (as a diagonal covariance) | 0.9464 [0.9375, 0.9538] (production seed, object-bootstrap 95% CI) |
| debris marginal coverage at 2σ | 0.996 / 0.996 / 0.989 (too wide) | 0.969 / 0.966 / 0.958 (3-seed mean) |

The honest reading:

- **It is much sharper at about the same coverage, in LEO.** The 95.4%
  ellipsoid is about 4.6% of v2's volume (per-row median), and 92% of rows get
  a smaller one. The coverage difference against v2 is not significant. This
  gain also survives a day-clustered re-check on the validation split.
- **On GEO it is worse.** Its ellipsoid is about 2.4× v2's volume, 40% wider
  along-track, and it overcovers more than v2 does.
- **The test CIs are too narrow.** They resample objects only, while errors of
  different objects on the same day are correlated and about 70% of test rows
  sit on three days. The slight joint undercoverage (0.9464, CI stopping just
  short of 0.954) is therefore not shown to be real.
- **Most of the gain does not come from the graph, and whether the graph helps
  at all is not established.** An MLP with the same features and no neighbours
  gets most of it. The graph's extra gain comes almost entirely from two
  snapshot days. On full-catalog days, which is what live serving sees, the
  same weights without edges are slightly sharper (point estimate). With day clustering, none
  of the ablation differences excludes zero. The one exception is the learned
  correlation, and only on a row-paired statistic.
- **The physics terms gave no measurable benefit** on validation or on test.
  They stay in the shipped model only because it was pre-registered before the
  test split was read.
- **It undercovers on small-catalog days.** On snapshot days with under 1,000
  catalog objects, joint coverage is 0.910 [0.881, 0.935].
- **It exposed a Pc bug, now fixed.** A shortcut in `pc_2d` (and its flight
  mirror) returned Pc ≈ 0.15 at a 20 km miss for thin, tilted encounter
  ellipses. On a full frozen-clock screening, it caused every Pc ≥ 1e-4 alert:
  123 under PI-GAT and 64 under v2. The branch now integrates the disk
  directly, and neither model produces an alert on that screening.
- **On the worked example below it certifies.** With catalog context, the
  combined along-track σ is 31.2 km instead of 63.4 km, so the drag planner
  certifies the plan. That is one event, with no ground truth, and both
  objects were in the training data, for v2 too.

**Enable it** (the default stays `quantile`):

```bash
OCW_UNCERTAINTY_MODEL=pigat          # serve backend/ml_artifacts/pigat_model.json
OCW_PIGAT_CONTEXT=true               # default; false = isolated mode (no catalog graph)
OCW_PIGAT_MEAN_CORRECTION=false      # default; true shifts positions by the learned mean
```

If the artifact is missing or invalid, v2 is served and the reason goes into
provenance. Every response is tagged `pigat_conformal` with its context mode
(`catalog_graph` or `isolated`). A cold catalog context costs about 8 s per
snapshot day, so a full screening currently takes about 3.5× v2's wall time.
The drag planner scores Pc with PI-GAT's full covariance (and mean shift, if
enabled), so its baseline Pc equals screening's for the same event. Before
this was wired through, it used a diagonal approximation that was off by more
than 10× on 28% of events and once certified a plan that raised Pc 18× (see
[`docs/pigat.md`](docs/pigat.md) 6.10).
The setting is read by every backend script that builds the model: screening,
replay and the planner all follow it. The flight-constant export always uses v2.

**Retrain** (GPU; the test split is read only by the last step, once):

```bash
pip install -r training/requirements-pigat.txt     # torch, training only
python training/build_graph_dataset.py --device cuda
python training/train_pigat.py all --device cuda:0  # sweep -> seeds -> select on val
python training/eval_pigat.py all --split test --scratch <scratch dir>
python training/review_checks.py --device cuda:0    # post-review checks, val/cal only
```

The selection and test records (`data/training/pigat_runs/summary.json`,
`eval.json`, `eval.txt`, logs, `review_checks.json`) are committed, not
regenerated: rerunning the test benchmark would read the test split twice.

The contract these scripts are built against is
[`docs/pigat-design.md`](docs/pigat-design.md).

### Collision probability

Standard short-encounter 2D formulation: project the combined covariance
onto the plane perpendicular to the relative velocity, then integrate over
the combined hard-body circle. This is computed with Chan's series, which
is exact for isotropic covariance and a standard few-percent approximation
otherwise. Where the series would need too many terms (miss many sigma out,
or uncertainty tiny against the disk) the disk integral is computed
directly by adaptive Gauss-Kronrod quadrature. The
encounter-plane ellipse shown in the UI is the actual covariance used in
the integral. This is hand-implemented in `backend/app/astro/pc.py`; no
external Pc library is used.

**1. Per-object covariance, RSW to TEME.** The uncertainty model outputs
1-sigma values in each object's own radial/along-track/cross-track frame.
Rotate to a shared inertial frame and combine:

```
C_i     = M_i · diag(σ_R², σ_S², σ_W²) · M_iᵀ      (i = 1, 2; M = RSW basis)
C       = C_1 + C_2
```

**2. Encounter-plane basis.** Relative motion near TCA is treated as a
straight line, so the encounter plane is the one perpendicular to the
relative velocity:

```
r_rel = r_2 - r_1                 v_rel = v_2 - v_1
ŷ     = v_rel / |v_rel|                                (along relative velocity)
m     = r_rel - (r_rel · ŷ) ŷ                          (miss vector, in-plane)
x̂     = m / |m|                    ẑ = x̂ × ŷ           (in-plane, out-of-plane axes)
```

**3. Project covariance and miss vector into that plane** (2x3 projector
B stacks x̂ and ẑ):

```
C_p = B · C · Bᵀ                   (2x2 encounter-plane covariance)
C_p = Q · diag(w) · Qᵀ             (eigendecomposition, principal axes)
σ_x = √w_1        σ_y = √w_2
μ'  = Qᵀ · [d, 0]                  (miss vector, d = |m|, rotated into principal frame)
```

**4. Reduce to two scalars** (R = hard-body radius, the combined object
size):

```
u = R² / (σ_x · σ_y)
v = (μ'_x / σ_x)² + (μ'_y / σ_y)²
```

**5a. Chan's series**, used when u and v are at most 1000: the
probability that a 2D Gaussian, offset by v, falls inside a disk of size
u, written as an infinite sum of Poisson terms so nothing overflows:

```
Pc = Σ_{m=0}^∞  Poisson(m; v/2) · P[ Poisson(u/2) > m ]
```

This is exact when the covariance is isotropic (σ_x = σ_y) and a standard
few-percent approximation otherwise, which is accurate enough given TLE
uncertainty is itself only order-of-magnitude.

**5b. Near-deterministic fallback**, used when u or v exceed 1000, meaning
either the uncertainty is tiny relative to the object size or the miss
distance is many sigma away and the series would not converge in a
reasonable number of terms. The calculation collapses to a 1D normal CDF
along the miss axis:

```
σ_r = √(μ̂ᵀ · C_p · μ̂)             (μ̂ = unit vector along the miss direction)
z   = (R - d) / σ_r
Pc  = Φ(z) = ½ · (1 + erf(z / √2))
```

SGP4 supplies none of this. It only produces the raw `r, v` state vectors
that feed step 2. The probability math is entirely separate and runs at
full precision on whatever covariance, learned or prior, it is handed.

**6. Which σ the Gaussian integral gets, and the band around it.** The
formulation above needs a covariance, but the calibrated model predicts
*quantiles* of a distribution that is measurably not Gaussian. No single
Gaussian matches a heavy-tailed distribution at every level, so the choice of
where to match it is a real one, and it is not free: for a hard-body radius
much smaller than σ and a miss small compared with σ - the usual case here,
a few km against tens of km - Pc goes as `R²/(2 σ_x σ_y)`, so Pc scales as
1/σ² and the anchor level directly scales the reported probability.

Matching at a high quantile would inflate σ several-fold, spread the
probability over a much larger ellipse, and *lower* Pc, which is the unsafe
direction for a warning system. The integral has its mass in the body of the
error distribution, so the equivalent Gaussian is matched there: σ is the
value with 68.3% coverage, which is exactly what 1σ means for a Gaussian.

The tail is not thereby ignored - it is reported. Every event carries
`pc_lo`/`pc_hi` from re-running the same integral at the calibrated median
and 99.7% equivalent-Gaussians (three deterministic evaluations, no Monte
Carlo). The endpoints are taken as the min and max of what those produce
rather than assumed from the input ordering, because a tighter covariance
*raises* Pc at a close pass and *lowers* it once the miss is many σ out. The
encounter-plane view draws the ellipse family the range came from.

### Uncertainty in 3D

The 3D encounter inspector (click a TCA marker on **3D Orbits**, or
**◉ synthetic encounter**) draws what the uncertainty models say at the
closest approach, at true scale:

- **Ellipsoids riding the objects.** Each object's k-σ ellipsoid is
  re-oriented every frame by that object's own RSW frame, so it turns with
  the orbit. v2 gives three independent widths, an axis-aligned needle
  along-track. PI-GAT gives a full correlated covariance that can tilt.
  Switch models on the same encounter to compare them.
- **The encounter plane at TCA.** Seen face-on (the "encounter plane" view
  looks along the relative velocity), it shows the combined covariance's
  1/2/3-σ contours around the secondary, the hard-body circle around the
  asset, and the in-plane miss between them: Pc is the share of the
  ellipse's probability inside that circle. Optional shells show the
  calibrated band ends and a sample cloud shows Gaussian draws.
- **Data.** `GET /api/conjunctions/{id}/encounter/uncertainty` evaluates both
  models at the exactly refined TCA from current TLEs, with `pc_band`, the
  screening chain's own function. On **3D Orbits**, each satellite can carry
  its served-model ellipsoid (true scale or a labelled exaggeration). These
  ellipsoids are withheld when a TLE is older than the 12 days the models
  were fitted on.

**Synthetic encounter.** The archive's conjunctions are all in the past, so
`GET /api/scenarios/synthetic-encounter` builds one on demand. It takes a
watchlist asset's real TLE and solves for a secondary TLE (NORAD 99001) that
meets it at a chosen miss, crossing angle and pair of TLE ages. The solve is
Gauss-Newton on SGP4 itself, by continuation in age. Both models then
evaluate the pair as they would any TLEs. Nothing is stored, and the scenario
is labelled synthetic everywhere it appears
([`backend/app/services/synthetic_encounter.py`](backend/app/services/synthetic_encounter.py)).

### The agent layer

- No agentic loop: one threshold, one non-streaming LLM call, one memo.
- Fires only when `Pc ≥ 1e-4` or `miss ≤ 1 km` (tunable), so it is rare by
  design.
- All context (object identity, launch data, risk trend, anomaly flags) is
  assembled from the local database by deterministic code; the model's
  only job is turning structured JSON into readable prose.
- A hard daily cap is enforced in SQLite. Beyond the cap, or on any API
  error, refusal, or missing key, a deterministic template renders the
  same memo structure at zero cost.

### Historical replay (backtest)

The **Replay** view reruns the exact live screening chain against archival
TLEs to show what the pipeline would have reported ahead of a real, publicly
known event. The first preset is the **Iridium 33 / Cosmos 2251 collision**
(2009-02-10 16:56 UTC, NORAD 24946 / 22675): for every TLE update in the 30
days before impact, the then-current TLE pair goes through the same
refine → uncertainty → Pc code (imported from `screening.py`, unmodified)
with the frozen ML artifacts as-is - replay is a new *ingestion source*,
not new physics, and nothing is retrained on 2009-era data.

Replayed against the real archive, the pipeline reproduces the event:
predicted TCA within ~1 s of the actual collision time at 11.65 km/s, the
miss estimate converging from ~50 km a month out to ~1 km on the final day,
and the alert gate (Pc ≥ 1e-4 or miss ≤ 1 km) crossing days before impact.
The frozen maneuver detector confirms neither object maneuvered in the
lead-up.

Mechanics and guardrails:

- **Sources & caching:** archival TLEs come from Space-Track's `gp_history`
  (free tier) on first run, then are cached as committed 3LE snapshots in
  `data/replay/` and in the `replay_tles` SQLite table - the demo reproduces
  offline without an account and never re-hits their rate limits.
- **Training isolation:** `replay_tles` is deliberately separate from
  `tle_history` (the training corpus), so historical replay data can never
  leak into model training.
- **Provenance:** every replay row and API response is tagged
  `data_source: "historical_replay"` (mirroring the `prior` / `tle_history`
  distinction), and the UI is styled as an archive surface so it cannot be
  mistaken for live monitoring.
- **Honest scope:** the view demonstrates the *methodology* on a known case.
  It is not a claim the system existed in 2009 or that TLE-grade screening
  is operationally decisive - real conjunction assessment uses
  special-perturbation ephemerides and tracked covariances that public TLEs
  don't carry.

New scenarios are one `Scenario` entry in `backend/app/services/replay.py`.

### Differential-drag avoidance planning

Everything above stops at advisory: the briefing prompt is explicitly
forbidden from recommending a maneuver. This is the half that comes after,
for the one class of asset that can act without propulsion.

Atmospheric drag scales with frontal area, so a spacecraft that can change
its attitude can change its drag, and therefore its along-track position.
It is slow and weak, but conjunction screening gives *days* of warning and
along-track displacement grows with the square of lead time. Planet Labs
phases its entire Dove constellation this way. Given a flagged event against
a steerable asset, the **Avoidance** view searches for a drag-area schedule
that pushes the recomputed Pc back below the alert gate - and refuses,
with a reason, when none exists.

**The seam is the same one replay uses.** A candidate schedule becomes a
phase-shifted `ParsedTLE`, and that goes straight into
`screening._refine_window` and `screening._build_event`, imported unmodified.
Replay was a new *ingestion source* for the screening chain; a campaign is a
new *trajectory input* to it. No Pc math is reimplemented - if it were, the
planned and live numbers could drift apart, which is exactly what the seam
prevents. The campaign's own uncertainty enters by *decorating* the frozen
uncertainty model (the asset's along-track sigma gains the campaign's
prediction error in quadrature), so `_build_event` computes the covariance
and probability without knowing anything happened.

#### Propagation: what was chosen, and what was rejected

This is the technically contestable part, so here is the whole argument.

SGP4 takes a TLE in and gives a state out; there is no obvious place to
inject "hold twice the drag area for the next eighteen hours". The natural
candidate - and the one evaluated first - is that SGP4 already carries a
drag term: B\* is proportional to the ballistic coefficient, so a campaign
is a piecewise time-varying B\*. Measuring what a B\*-scaled propagation
actually does (archived ISS TLE, 3-day span, area ratio 2) gives:

| Measurement | Result |
| --- | --- |
| `sgp4init` at ratio 1 vs `twoline2rv` | 0.13 m over 3 days |
| Perturbation, decomposed in RSW | S = **9.029 km**, R = −0.057 km, W = 0.004 km |
| Growth exponent, `log s` vs `log t` | **2.001** (analytic expectation: 2) |
| Linearity in area ratio, 1.1× → 5.0× | linear to **0.07 %** |

So the B\* drag perturbation is, to 0.6 %, a **pure along-track phase shift
that grows as t² and superposes linearly**. Those three properties are
exactly what is needed to generalise a single constant-B\* result to an
arbitrary piecewise schedule, so the campaign trajectory is the *unmodified*
nominal ephemeris evaluated at a shifted time:

```
r_plan(t) = r_nom(t + s(t)/|v|)

  rate(t) = 3 * INT_0^t da(tau) dtau      drift rate accumulates
  s(t)    =     INT_0^t rate(tau) dtau    displacement integrates the rate
  da      = a_nominal * (A(t)/A_nom - 1)
```

Note what the second integral says: when a segment ends the accumulated rate
does **not** go away - the vehicle keeps drifting. That is physically right,
and it is why acting early is worth so much more than acting late.

**Rejected: piecewise B\* directly.** It is exact for a *constant* area (one
`sgp4init`, no inversion), but a piecewise schedule needs the propagated
state converted back to SGP4 *mean* elements at every segment boundary - an
iterative differential correction. That injects fit noise into every planner
output, and it breaks the cleanest available test: a zero-modulation
campaign would only recover the nominal trajectory to fit tolerance. The
phase-shift form recovers it *identically*, because zero displacement means
zero time shift and the shim is never installed.

**Also considered and rejected:** full numerical propagation of the
perturbed trajectory, which would mean carrying a force model and an
integrator this repo has no other use for, to chase a correction smaller
than the uncertainty already dominating every number downstream.

**How it was validated** (`backend/tests/test_campaign.py`):

- a null schedule returns the object unchanged - nominal reproduced exactly,
  not approximately;
- displacement follows t² (doubling the time quadruples the shift) with the
  correct sign: more drag lowers the orbit, which *raises* mean motion, so a
  high-drag attitude moves the vehicle **ahead**, not behind;
- the analytic piecewise double integral matches a 200,000-step brute-force
  numerical one to 0.2 %;
- and the resulting trajectory matches a B\*-scaled SGP4 propagation - the
  rejected alternative, used here as an independent reference - to **43 m on
  a 9 km displacement over 3 days**, i.e. under 1 %.

That residual is the radial decay term the phase shift does not model. It is
not hidden: it is 0.7 % of the along-track displacement, and every plan
reports it as `model_validity.radial_term_neglected_km`.

#### Drag authority, and why B\* is used but never converted

Displacement scales with the object's nominal drag acceleration, so that
number has to be right. It is **measured from SGP4 itself**, by finite
differencing in B\*: propagate the object with its own B\* and with B\*
scaled, fit `s = 1.5·a·t²` to the divergence, and divide out the ratio. The
fit converges by a 12 h arc with under 0.5 % residual.

This works because of an asymmetry worth stating plainly. B\* is *not* the
physical ballistic coefficient - for the archived ISS TLE the textbook `rho0`
conversion returns 3.33 m²/kg against a true value near 0.008, off by a
factor of ~400, because B\* absorbs the error in SGP4's own crude density
model. But the *acceleration* it produces is fitted to the object's real
observed decay, and back-solves to 3.9e-13 kg/m³ at 416 km in December 2019 -
squarely in the accepted range for deep solar minimum. So: scaling B\* by an
area **ratio** is legitimate (the absorbed model error is common to both and
cancels); converting B\* *into* a ballistic coefficient is not. The code does
the first and never the second.

The atmosphere model (`backend/app/astro/atmosphere.py`) then plays three
roles rather than being the primary source: it supplies the *time variation*
across the campaign window from the F10.7/Ap forecast, an *independent
cross-check* on the B\* measurement, and - where the two disagree - a direct
per-object input to the error bars. When B\* is unusable (zero or negative,
which happens on bad fits and high orbits) the physical model takes over and
the provenance says so.

**Why not NRLMSISE-00.** It is ~1500 lines of coefficient tables needing
local solar time and geodetic latitude, buying accuracy this pipeline cannot
use - the solar-flux *forecast* driving any multi-day plan is itself good
only to tens of percent. A layered exponential whose scale height responds to
solar and geomagnetic activity is enough. Activity is applied in *altitude*,
not as a density multiplier, because heating inflates the thermosphere rather
than scaling it uniformly; that costs the same and gets the asymmetry right
for free (at 400 km the model gives ~3× the reference density at solar
maximum but ~1/8 at minimum, matching the observed lopsidedness that a
symmetric exponential-in-flux correction cannot reproduce). Checked against
the tracking-derived anchor above, it agrees to 3 %.

#### When it refuses

A refusal is a first-class result, and for this feature it is the *common*
one. A plan is certified only when, in the worst case at ±2σ of the predicted
displacement in **both** directions:

1. the displacement exceeds its own error bar;
2. the displacement exceeds the pair's combined **along-track position
   uncertainty**;
3. the event no longer crosses the alert gate;
4. and Pc is not *worse* than doing nothing.

Test 2 is the one that matters, and it replaces what would otherwise be an
arbitrary "Pc must fall by N×" constant with a physical statement. Below that
threshold the asset is only being slid around inside its own error ellipse:
Pc is approximately `HBR² / (2·σx·σy)` in that regime and barely depends on
where the predicted miss sits, so a schedule can raise the miss well past the
gate while the actual risk is unchanged. An early version of this planner
certified exactly such a plan - miss 0.95 km → 22.8 km, Pc 9.5e-7 → 7.7e-7 -
which is what motivated the test.

Test 4 catches the opposite failure. Adding the campaign's own displacement
uncertainty *widens* the combined covariance, and in the near-deterministic
tail a wider covariance **raises** Pc. Some plans displace the asset by
kilometres and still make the event worse; the planner says so and declines.

Note also test 1's structure: because the displacement error is
multiplicative (`sigma = frac · displacement`), "displacement > k·sigma"
reduces to `frac < 1/k` - a gate on how well drag is *predicted*, not on how
big the plan is. At k = 2 that demands better than 50 % fractional accuracy.

**There is a ceiling, and it is worth knowing.** Both displacement and
uncertainty grow with lead time, so waiting does not monotonically help. As
lead time grows the campaign's own uncertainty comes to dominate, and the
achievable displacement-to-uncertainty ratio asymptotes to `1/frac` ≈ 2.2 -
peaking around **3 days** and declining slowly after. For the assets here
that ceiling sits just above what a meaningful Pc reduction needs, which is
why certification is possible but never comfortable.

#### The command and telemetry contract

`backend/app/campaign/contract.py` defines the interface to the flight
software that would execute a schedule. That software lives in a separate
repository (Rust, `no_std`, Renode-emulated) and does not exist yet, so this
is designed as a public API and versioned from the first byte.

Fixed-size little-endian records, naturally aligned, CRC32 over the whole
message: a 4-segment uplink is 100 bytes. `MAX_SEGMENTS` is part of the
contract so flight software can declare `[Segment; 16]` and never allocate,
and `header_bytes` rides on the wire so a v1 decoder meeting a longer v2
header rejects it cleanly instead of reading fields at the wrong offsets.

Four safety properties are enforced by the format rather than by convention:

- **A malformed uplink cannot command something physically impossible.** The
  vehicle's own area bounds ride in the header and every segment is checked
  against them at decode time; areas are unsigned centimetres squared, so
  `u16` caps the value at 6.55 m² by construction.
- **Replay and stale plans are rejected.** `plan_id` is strictly increasing
  per satellite.
- **A lost link cannot strand the vehicle in a high-drag attitude.**
  `valid_until_s` is a deadman - past it, flight software reverts to
  `safe_area_cm2` without being told, so an uncancelled campaign expires
  safely on its own.
- **Cancellation is a plan, not a special case** - an ordinary uplink with
  zero segments and the CANCEL flag, subject to the same CRC and ordering
  checks. There is no unauthenticated "stop" path.

Telemetry reports the *integral* of achieved area over time, not just the
instantaneous value, because displacement depends on that integral and
nothing else. The ground differences consecutive `u32` counters (correct
across wraparound) and compares against the planned integral; past a
tolerance the campaign is marked diverged and must be re-planned from the
current state. Partial execution is not silently accepted - a campaign that
achieved 60 % of its area-time achieved roughly 60 % of its displacement.

#### A worked example

**FLOCK 4G-15** (NORAD 62678, a real Planet Labs SuperDove at 472 × 479 km)
approaching **STARLINK-6194** at 10.8 km/s, 52 h out. Both objects, their
TLEs and the encounter are real; planning is pinned to
`2026-07-27T12:00:00Z` so the numbers below reproduce exactly - this is the
same case `test_end_to_end_plan_against_a_real_screened_event` asserts on:

```
lead time           52.3 h to TCA
miss distance       1.23 km
Pc                  7.22e-07
drag authority      4.54e-07 m/s^2   (SGP4 B* finite difference, 476 km)
                    4.99e-07 m/s^2   (density-model cross-check, 9% apart)
best schedule       +39.37 km along-track displacement
combined sigma_S    63.4 km          (asset TLE 3.2 d old, secondary 3.1 d)
verdict             REFUSED - displacement smaller than the position
                    uncertainty it would have to beat
```

**This event does not certify, and that is the honest answer.** The planner
refuses it in one sentence:

> the best schedule displaces the asset 39.37 km, but the pair's combined
> along-track position uncertainty at TCA is 63.4 km. Moving the asset less
> far than its own position is known to does not reduce collision
> probability: Pc is dominated by the size of the error ellipse, not by where
> the predicted miss sits inside it, so it only went from 7.22e-07 to
> 6.89e-07. Fresher tracking data, not a better schedule, is what this event
> needs.

Under the previous, uncalibrated uncertainty model the same event certified
comfortably - combined along-track σ came out at 26.2 km, and a 39.4 km
displacement cleared it. That σ was too small: its stated 2σ interval
contained the true along-track error only 69.6% of the time. Calibrating the
model raised the σ this feature has to beat by roughly 3×, and the worked
example went from certified to refused without a single line of the planner
changing.

That is the most useful thing in this section. A refusal that is *correct* is
worth more than a certification that rests on an under-stated error bar, and
the arithmetic that produced the old answer was never wrong - only the
uncertainty it was handed. The feature still certifies plans where the
tracking supports it: a 39 km displacement clears the combined σ when both
TLEs are younger than about 0.9 days.

(The figures in this section were measured when the planner scored Pc with a
diagonal covariance under PI-GAT; it now uses the same full covariance as
screening, so its baseline equals the screening row for the same TLEs. The
default v2 model is unaffected.)

Both the before and after figures are recomputed from the TLEs current at
planning time through the same chain - never taken from the stored screening
row, which was scored against whatever TLEs were current when the event was
found. Comparing a stale `pc_before` against a fresh `pc_after` produces
spectacular-looking improvements that are really just a TLE update; the plan
reports `baseline.miss_drift_km` so the difference is visible rather than
hidden. Here that drift is visible in the numbers above: the screening row
recorded Pc 4.06e-06 at 1.42 km, the recomputed baseline is 7.22e-07 at
1.23 km.

`test_end_to_end_plan_against_a_real_screened_event` asserts the full
certified path and skips with the refusal reason when no plan certifies, so
this outcome is recorded by the suite rather than hidden by it.

## Limitations

- **No public covariance exists** for TLEs. The Pc values here use modeled
  uncertainty from the trained model, or the labeled prior. Treat
  them as order-of-magnitude screening indicators, not operational Pc.
  Real CDMs from operators or 18 SDS remain authoritative.
- **The "truth" signal in training is itself a TLE.** The reference epoch
  state carries its own few-hundred-metre error, so near-zero-age samples
  measure reference noise. The fitted sigma floor absorbs this; growth
  rates, the useful part, are unaffected.
- **The conformal guarantee assumes exchangeability, and clustered data
  bends it.** Split conformal gives finite-sample coverage when calibration
  and test points are exchangeable. Here they are split by *object*, and rows
  within one object are heavily correlated, so the effective sample size is
  far below the row count and the guarantee is best read as marginal over
  objects. Measured holdout coverage lands at 0.947–0.955 against a 0.954
  target; the residual few tenths of a percent is this, not noise in the
  arithmetic.
- **The uncertainty model is conditional on "no detected maneuver."** Pairs
  spanning a flagged burn (11.0% of them) are excluded from fitting and
  calibration. For an object that is actively maneuvering, the honest answer
  is not a wider σ - it is that the screening is invalid, which the detector
  reports separately.
- **The maneuver labels are weak, not ground truth.** The false-positive rate
  is measured against debris and rocket bodies, which genuinely cannot
  maneuver, but they are not payloads: their orbits, ballistic coefficients
  and altitude distribution differ, so a threshold calibrated on them is an
  indication for payloads rather than a measurement. The prevalence estimate
  additionally assumes the detector fires on a quiet payload at the same rate
  it fires on debris. Both beat assuming a contamination rate outright, which
  is what produced a threshold of 419 and a detector that flagged nothing.
- **GEO is close to out of domain, and MEO is worse.** The feature vector
  clips normalised perigee altitude, so everything above ~2800 km collapses
  to one value and the model cannot distinguish a 3000 km orbit from GEO.
  Conformal calibration still delivers coverage there by widening the
  interval a long way, but a very wide certified interval is not the same as
  a useful one. MEO has too few calibration samples to express a 99.7% level
  at all and falls back to the global offset - recorded in the artifact under
  `conformal_fallbacks` rather than hidden. The catalogue this system watches
  is LEO; that is where the model is competent.
- **No debris exists in the low-LEO, MEO or GEO regimes of the detector's
  training data**, so the measured false-positive rate comes from the main
  LEO band and is extrapolated to the others. The artifact lists which.
- **SGP4 and TEME approximations:** ground tracks rotate by GMST only, with
  no polar motion and no TEME-to-PEF equinox correction, an error of
  hundreds of metres, far below TLE error.
- **Maneuver detection lags** by one TLE update: an event is only visible
  once the post-burn TLE is published.
- **Docked or formation pairs are excluded** by the relative-speed floor
  rather than analyzed. Secular proximity analysis is a different problem.
- **GitHub Actions cache is best-effort.** Deep TLE history can be evicted;
  a free Space-Track account restores 90+ days on demand.

Specific to differential-drag avoidance planning:

- **The flight software exists, but nothing has ever flown it.** `fsw/` is a
  `no_std` Rust implementation for an STM32F4-class MCU that decodes the
  contract in `campaign/contract.py`, and the two decoders are checked against
  shared golden vectors - including agreeing on which messages to *reject*, and
  why. Its attitude determination and control meet their targets both natively
  and running on the emulated MCU under Renode, driven by a host physics model
  over a virtual UART, and it flies a real three-day plan from this repository
  end to end at 99.7 % of the planned area-time - `on_plan` by
  `evaluate_divergence`'s own arithmetic. But it runs only in emulation against
  a modelled atmosphere and modelled sensors, and no hardware has ever run it.
  **Every campaign here remains a counterfactual**, tagged `campaign_plan` and
  styled as such throughout the UI. See [`fsw/README.md`](fsw/README.md) for
  what is and is not verified.
- **The atmosphere docstring overstates its own agreement.**
  `astro/atmosphere.py` says the model "returns 4.1e-13" at its 416 km ISS
  calibration anchor; it returns 4.80e-13, so it is 23 % high against the
  tracking-derived 3.9e-13 rather than 5 % high. That is still inside the
  25–35 % this module already charges itself via `density_uncertainty_factor`,
  and the calibration argument survives - only the number in the prose is
  stale. The Rust port in `fsw-sim` reproduces the *code* to better than
  1e-12 relative across an 80-point grid.
- **The vehicle properties are assumed, not measured.** The orbits, TLE
  history and screened encounters are real catalogue data; the mass, frontal
  area range and drag coefficient in `vehicles.json` are order-of-magnitude
  estimates for the vehicle class. They are chosen to be consistent with the
  ballistic coefficient implied by each object's own fitted B\*, and
  deliberately not fitted more tightly than that - B\* moves by tens of
  percent between consecutive TLEs, so a closer match would be chasing fit
  noise. No operator publishes these numbers.
- **The density model is approximate and the solar forecast more so.** The
  layered exponential is good to perhaps 25 % in the well-tabulated
  300–600 km band, and a plan days out runs on *predicted* F10.7, which
  cannot anticipate a geomagnetic storm at all - an Ap spike can double
  thermospheric density for a day or two. Both terms are in the reported
  error budget, and both feed the certification margin.
- **Drag authority collapses near solar minimum.** The same attitude change
  at 500 km buys roughly an eighth of the displacement at F10.7 = 70 that it
  does at 140. A feature that certifies plans comfortably in 2026 would
  refuse nearly everything in 2019.
- **B\* modulation approximates a process SGP4 was never designed to
  represent.** SGP4's drag term is a fitted parameter in a simplified
  density model, not a physical ballistic coefficient responding to
  attitude. Using it as the *measurement* of drag authority is defensible
  because it is calibrated to observed decay; treating the result as a
  high-fidelity maneuver prediction is not.
- **The linearised model has a stated domain.** Nominal drag acceleration is
  treated as constant, which stops being true once a campaign has changed
  the orbit by an appreciable fraction of a density scale height. The
  planner charges an uncertainty term proportional to that fraction and
  refuses outright past one scale height.
- **The axis this feature controls is the axis the uncertainty model
  predicts worst - and calibrating that model made the feature harder, not
  easier.** Differential drag moves an asset along-track, and along-track was
  where the previous model had its documented 2σ undercoverage (0.696 against
  a 0.954 target, the worst of the three components). That undercoverage was
  not free: it meant campaigns were being certified against an along-track
  uncertainty that was roughly **3× too small**.

  With the calibrated model the σ it must beat is the honest one, and the
  consequence is concrete. The worked example below - a real screened event
  with 3.2-day-old TLEs - no longer certifies: the best schedule displaces
  the asset 39.4 km against a combined along-track uncertainty of 63.4 km,
  and moving an asset less far than its own position is known to does not
  reduce collision probability. The feature still certifies plans on fresher
  tracking data (a 39 km displacement clears the combined σ for TLEs younger
  than about 0.9 days), but the window is narrower than it looked.

  This is the same physics from both ends - along-track error grows as t² for
  the same reason displacement does - which is why the achievable
  displacement-to-uncertainty ratio has a ceiling rather than improving with
  lead time. The previous version of this README predicted that ceiling; the
  calibration is what made it bite. It is a real limitation of the feature,
  not a tuning problem, and **the correct response is fresher tracking data,
  not a better schedule.**
- **Lead time is capped by the screening horizon.** `horizon_days` defaults
  to 2.0, and displacement grows as t², so the shipped default finds events
  too late for most campaigns to certify. Planning is materially more useful
  at `OCW_HORIZON_DAYS=5`, at the cost of a longer screening pass.
- **The planner assumes the secondary does not maneuver**, and models only
  the asset. A maneuvering secondary invalidates the plan exactly as it
  invalidates the screening; the frozen maneuver detector flags this
  separately but the planner does not consume it yet.

## Running it

### Backend

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
python -m app.pipeline all        # seed + ingest + screen + detect + brief + plan
uvicorn app.main:app --port 8010
```

`all` runs seed → ingest → (satcat) → spaceweather → screen → anomalies →
briefings → campaigns, and takes ~2–4 min at the default 2-day screening
horizon. Differential-drag campaigns need days of lead time, so if you want
the **Avoidance** view to have something to certify, screen further ahead:

```bash
OCW_HORIZON_DAYS=5 python -m app.pipeline all    # ~6-8 min
```

### Frontend

```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173, proxies to :8010
```

### Tests

```bash
cd backend && python -m pytest tests -q    # astro, Pc math, ML, briefing gate,
                                           # replay, drag campaigns + contract,
                                           # PI-GAT, synthetic encounters
python -m pytest training/tests -q         # PI-GAT trainer/evaluator (needs torch;
                                           # CI runs it on the CPU wheel)
cd fsw && cargo xtask t0 && cargo xtask t1 # flight software, host tiers
```

### Training (offline)

```bash
# Option A: just run the pipeline daily; every ingest appends to tle_history
# Option B: deep history now, with a free space-track.org account:
python training/collect_history.py --days 90 --sample 200

python training/build_error_dataset.py     # TLE-vs-next-TLE error samples
python training/train_uncertainty.py       # -> backend/ml_artifacts/uncertainty_model.json
python training/train_anomaly.py           # -> backend/ml_artifacts/anomaly_model.json
```

The live pipeline prefers trained artifacts over the shipped priors on the
next start. No code changes or redeploy are required.

`collect_history.py` follows Space-Track's usage policy for `gp_history`
("download an object's history once; store it, don't re-download it"):
it checks each target's newest already-stored Space-Track epoch and skips
objects fetched within the last 20 h outright, fetches only the gap since
the last stored epoch for the rest (a full `--days` backfill only ever
happens the first time an object is seen), and batches up to 50 objects
per request via `gp_history`'s comma-delimited `NORAD_CAT_ID` predicate
instead of one request per object. `.github/workflows/train.yml` persists
`data/ocw.sqlite3` (via the same rolling cache `pipeline.yml` uses) across
runs specifically so this incremental logic has state to compare
against - without that, every dispatch would look "first-time" and
re-download everything, which is what caused a prior account suspension.

**Post-incident safeguards** (added after that suspension, which was
production Space-Track getting hammered with `gp_history` calls from a
misbehaving GitHub Actions run):

- **Test host by default.** `SpaceTrackClient` (`backend/app/services/spacetrack.py`)
  talks to Space-Track's dedicated test environment
  (`for-testing-only.space-track.org`) unless production is *deliberately*
  opted into by setting **both** `OCW_SPACETRACK_BASE_URL=https://www.space-track.org`
  and `OCW_SPACETRACK_ALLOW_PRODUCTION=true` - either alone is refused. A
  local run, a forked CI job, or a copy-pasted `.env` can no longer point at
  production by accident.
- **Paced, non-bursty requests.** Every request (login, `gp`, `gp_history`,
  including the batch/per-object fallback path in `collect_history.py`)
  goes through the same client instance's `_get`, which enforces a ~3 s
  floor between requests for the client's full lifetime - well under
  Space-Track's ~30 req/min limit, and not resettable per-call.
- **No retry-on-failure.** A failed request (rate limit, auth, timeout)
  raises immediately instead of retrying; `collect_history.py` only reacts
  to a failed batch by falling back to smaller/per-object requests (still
  paced by the same client), never by re-hitting the same request in a
  loop. There is no backoff logic because there is no retry loop for it to
  guard.
- **`train.yml` is dispatch-only.** No `schedule:` trigger - it only runs
  when a human explicitly runs it via `workflow_dispatch`. (`pipeline.yml`
  does run on a cron, but it only calls CelesTrak, never Space-Track
  `gp_history` - confirmed via `backend/app/pipeline.py`, which imports
  nothing from `spacetrack.py`.)

### LLM briefings (optional)

Set `GEMINI_API_KEY` (or `OCW_GEMINI_API_KEY` in `backend/.env`).
Without a key the system produces template briefings and costs nothing.

### Scheduling

`.github/workflows/pipeline.yml` runs the pipeline every 6 h on free public
runners and persists the SQLite store via the Actions cache, so scheduled
runs build the training corpus automatically. `train.yml` is a manual
dispatch that trains and, optionally, commits fresh artifacts.

## Configuration

Everything is `OCW_`-prefixed env vars (see `backend/.env.example`):
screening horizon/step/thresholds, alert gates, LLM model and daily cap,
CelesTrak group list, Space-Track credentials and base URL (test by
default; production needs both `OCW_SPACETRACK_BASE_URL` and
`OCW_SPACETRACK_ALLOW_PRODUCTION=true` - see above), and the drag-campaign
knobs (`OCW_CAMPAIGN_*`: segment count and minimum length, drag levels
searched, certification margin, execution error).

Vehicle properties are deliberately *not* env vars - they are data, in
`backend/vehicles.json`. An asset becomes steerable by acquiring an entry
there; assets without one are reported as not-steerable with a reason rather
than silently skipped.

## Repo layout

```
backend/
  app/astro/       TLE parsing, SGP4 batches, frames, ground tracks, Pc (Chan's
                   series + adaptive disk quadrature), atmosphere model, drag
                   authority + campaign trajectories
  app/services/    CelesTrak/SATCAT ingest, Space-Track client, screening,
                   anomaly scan, historical replay, space weather, encounter
                   view payloads + synthetic encounters
  app/ml/          frozen-artifact loading + numpy-only inference (+ shared features)
  app/briefing/    threshold gate, context assembly, LLM call, template fallback
  app/campaign/    drag-schedule planner, vehicle properties, flight contract
  app/api/         REST routes + WebSocket status bridge
  ml_artifacts/    committed model artifacts (priors ship; trained replace them)
  vehicles.json    vehicle properties: which assets are steerable, and by how much
  scripts/         flight-constant export; recompute_conjunctions.py (re-derive
                   stored events after a screening fix, from their original TLEs)
  tests/           pytest suite
training/          offline scripts: collect, build dataset, train, evaluate,
                   export (incl. eval_anomaly.py: weak-label detector scoring;
                   PI-GAT: train_pigat.py, eval_pigat.py, review_checks.py)
data/replay/       committed archival TLE snapshots for replay scenarios
docs/              PI-GAT design contract and report (pigat-design.md, pigat.md)
fsw/               Rust no_std flight software (see fsw/docs)
frontend/          React + Vite: dashboard, 3D orbit view, encounter geometry
                   with uncertainty ellipsoids, uncertainty-model explorer,
                   briefings, historical replay, drag-avoidance planning
.github/workflows/ scheduled pipeline, manual training, CI
```
