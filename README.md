# Orbital Collision Watch

**Calibrated collision screening from public TLEs, with a learned covariance model.**

Public two-line element sets (TLEs) are the only free, catalog-wide orbit product, and
they carry no covariance. A probability of collision (Pc) needs one. This project
screens a satellite watchlist against the full public catalog (18,746 objects), learns
the missing covariance from TLE history, and shows the result on a 3D globe console.

Two uncertainty models are compared on the same held-out objects:

- **v2:** per-component quantile regression with split-conformal calibration (default).
- **PI-GAT:** a physics-informed graph attention network that predicts a full 3x3
  covariance (opt-in).

At matched coverage, PI-GAT's 95.4% error ellipsoid is a median **4.6% of v2's
volume**, and 92% of test rows get a smaller ellipsoid. The gain is confined to LEO. On
GEO, PI-GAT's ellipsoid is 2.4x larger.

**Stack:** FastAPI, SQLite, numpy/SGP4 · React, Vite, three.js, Blueprint · offline
PyTorch training, frozen JSON artifacts · Rust `no_std` flight software · GitHub Actions.
Every data source has a free tier. The running cost is $0.

**Contents**

- [Part I. The system](#part-i-the-system): [console](#1-the-console) ·
  [pipeline](#2-pipeline) · [screening and Pc](#3-screening-and-pc) ·
  [drag avoidance](#4-differential-drag-avoidance) ·
  [other ML: density, drag policy](#5-other-learned-components) · [running it](#6-running-it)
- [Part II. The uncertainty models](#part-ii-the-uncertainty-models):
  [problem](#7-problem) · [data](#8-data-and-protocol) · [v2](#9-v2-quantile-regression--conformal) ·
  [PI-GAT](#10-pi-gat) · [results](#11-results) · [discussion](#12-discussion) ·
  [limitations](#13-limitations) · [reproducing](#14-reproducing-the-results)

---

# Part I. The system

## 1. The console

One globe is the landing page. A list sits on the left, an inspector on the right and a
timeline below. Selecting something in any of them selects it in all of them, and the
address bar links to it (`/?event=…`, `/?object=…`, `/?replay=…`). The full catalog is
propagated in the browser (SGP4 in a web worker, checked against the backend), so every
panel reads the same scene clock.

![Globe console: conjunction list, catalog globe, situation summary and timeline](docs/img/globe.png)
*Figure I.1. Landing view. 128 events at watch level or above in the next 24 h, sorted by Pc. The
timeline plots every screened event by Pc against time.*

![A conjunction opened on the globe](docs/img/conjunction.png)
*Figure I.2. FLOCK 4G-15 vs STARLINK-6194: a 1.18 km miss at 10.8 km/s. The inspector
shows Pc at each TLE update, the calibrated Pc band and the encounter plane at the time
of closest approach (TCA).*

![Uncertainty tab: v2 and PI-GAT side by side](docs/img/uncertainty.png)
*Figure I.3. The same event in the encounter-plane view. Both models are evaluated at
the refined TCA. Here v2 gives a combined 1σ of 43.8 km x 1.58 km and PI-GAT gives
12.9 km x 444 m, so their Pc values differ by 12x (7.2e-7 vs 8.7e-6).*

![Avoidance tab: a refused drag plan](docs/img/avoidance.png)
*Figure I.4. Differential-drag planner (Section 4). It refuses this event: a 10 km shift
cannot beat a 22 km along-track position uncertainty.*

![Historical replay of Iridium 33 / Cosmos 2251](docs/img/replay.png)
*Figure I.5. Backtest of the 2009 Iridium 33 / Cosmos 2251 collision on archival TLEs,
through the unmodified live screening chain. The miss gate trips at T-14.3 d. Pc crosses
1e-4 at T-22 h, and the predicted TCA is within 1 s of the real collision.*

The **Model report** and **Flight software** pages are separate because they have no
place on a globe. Figure I.6 shows the flight-software page.

![Flight software telemetry film](docs/img/flight.png)
*Figure I.6. The Rust flight software flying a three-day drag campaign under Renode
emulation. It achieves 99.7% of the planned area-time. No hardware has run it.*

## 2. Pipeline

```
CelesTrak GP + SATCAT -> ingest -> SQLite (tle_history) -> screening -> uncertainty model -> Pc band
                                        |                                    ^                 |
                                        +--> training/ (offline, GPU) ------+ frozen JSON     |
                                                                                               v
     briefing (one gated LLM call, template fallback) <-- alert gate --> drag planner -> uplink -> fsw/
```

- **Training is offline, inference is frozen.** The backend loads JSON artifacts from
  `backend/ml_artifacts/` and never imports torch. Training and serving share one
  feature module, so the score a threshold was set on is the score it is applied to.
- **Provenance is on every number.** Responses carry the model (`prior`, `tle_history`,
  `pigat_conformal`), the calibration status, the graph context mode and the data
  source (`historical_replay`, `campaign_plan`).
- **The LLM layer is thin.** It fires only when `Pc ≥ 1e-4` or `miss ≤ 1 km`, makes one
  call, and is capped per day in SQLite. Without a key, a deterministic template
  writes the same memo.

## 3. Screening and Pc

**Screening** runs in three stages:

1. An apogee/perigee sieve with a 50 km pad.
2. Batched SGP4 on a shared time grid. The capture radius
   `threshold + v_rel_max·Δt/2` stops a close pass from hiding between samples.
3. A 1 s refinement with a parabola fitted to the squared distance. Under straight-line
   motion `d² = miss² + v²(t - tca)²` is exactly quadratic, which puts TCA within 0.1 ms
   and the miss within 1 m.

Pairs below a relative-speed floor (docked vehicles, formations) are excluded, because
the short-encounter Pc model does not apply to them.

**Pc** uses the standard short-encounter 2D formulation. Each object's RSW covariance is
rotated to TEME and the two are summed. The sum is projected onto the plane normal to
the relative velocity and integrated over the combined hard-body disk. This is
hand-written in `backend/app/astro/pc.py`:

- **Integration.** Chan's series where it converges. Elsewhere, adaptive Gauss-Kronrod
  quadrature over the disk.
- **Which σ.** The integral gets the 68.3%-coverage Gaussian. Matching a high quantile
  would inflate σ, and because `Pc ≈ R²/(2σxσy)` that lowers Pc, the unsafe direction.
- **The band.** Every event also carries `pc_lo`/`pc_hi`, from re-running the integral
  at the calibrated 50% and 99.7% levels.

## 4. Differential-drag avoidance

A CubeSat without propulsion can still shift along-track by changing its frontal area.
For a flagged event, the planner searches drag schedules (up to 81 per start time) for
one that brings Pc back below the alert gate. Each schedule is re-scored through the
unmodified screening chain, as a phase-shifted TLE.

- **Trajectory model.** The SGP4 B\* drag perturbation is, to 0.6%, a pure along-track
  shift that grows as t² and adds linearly. So the campaign trajectory is the nominal
  ephemeris at a shifted time. It matches a B\*-scaled SGP4 run to 43 m on a 9 km shift.
- **Drag authority.** Measured from SGP4 itself, by finite differences in B\*. Scaling
  B\* by an area ratio is valid. Converting B\* into a ballistic coefficient is not, and
  is never done.
- **Density.** At 434-527 km the planner uses the app's density model corrected by a
  network trained on Swarm satellite densities, and charges the measured error (about 19%)
  instead of an assumed 25%. The app model alone measured about 47% there (Section 5.1).
- **Certification.** A plan is accepted only if, at ±2σ of its predicted shift, the
  shift exceeds the pair's combined along-track uncertainty and Pc falls below the gate
  without rising. Refusal, with a stated reason, is the common outcome.

Uplinks use a versioned, CRC-checked binary contract (`backend/app/campaign/contract.py`).
It has a deadman expiry and a vehicle-bounded area range, and it rejects replayed plan
IDs. `fsw/` decodes that contract on an emulated STM32F4. See
[`fsw/README.md`](fsw/README.md).

A learned drag policy was studied and not built (Section 5.2). The grid is already
optimal. What limits certification is position uncertainty, which is why PI-GAT
certifies twice as many plans (Section 11.3).

## 5. Other learned components

| component | method | result | doc |
|---|---|---|---|
| Pairwise maneuver detector | robust Mahalanobis on J2-corrected element rates; threshold set at 1% FPR on debris, which cannot maneuver | flags 15.5% of payload pairs; top objects are Starlink and Kuiper | Section 9 |
| Sequence maneuver detector | gradient boosting + pretrained transformer on ~30 days of TLEs, labelled by 15 satellites' real burn logs | 75% of 274 held-out burns found (pairwise: 15%), precision 0.69; the transformer adds nothing shown | [`maneuver.md`](docs/maneuver.md) |
| Final-Pc forecaster | GBM and causal transformer on ESA Kelvins CDMs | **negative**: none beat reading the latest Pc (L 0.688 vs 0.694); not shipped | [`risk-forecast.md`](docs/risk-forecast.md) |
| Thermospheric density correction | small network correcting the app's density model, trained on ESA Swarm densities | halves the app model's error on a forward-in-time test; shipped to the drag planner | Section 5.1 |
| Learned drag policy | RL or imitation of a dense search, proposing schedules for the planner | **negative**: the grid is already optimal; not built | Section 5.2 |

### 5.1 Thermospheric density correction

The drag planner's density came from a layered exponential model with an *assumed* 25%
error bar. Debris decay could not measure it (5 deep-history debris objects below
600 km), so the truth is density measured by ESA's Swarm satellites
([`docs/density.md`](docs/density.md)).

- **Data.** 198,066 orbit-mean densities from Swarm A, B and C (DNSxPOD_2), 2014 to
  2026, at 430-530 km. That brackets the two steerable Doves (475 and 504 km).
- **Target.** `ln(ρ_measured / ρ_app)` per orbit, from daily space weather of the kind
  the app stores, altitude, season and local solar time. No satellite identity.
- **Split by time.** Train 2014-22, validate 2023, test 2024-26 (solar-cycle 25 maximum
  and the May 2024 storm), read once. CIs come from a 27-day moving-block bootstrap
  over days.
- **Rule.** Ship only if the learned model beats a constant recalibration (B1), with
  the CI of the difference excluding zero.

**Table I.1.** Test split, 43,061 orbits over 1,004 days. RMS of the natural-log error.

| model | RMS log error (95% CI) | bias | storm days (Ap ≥ 30) |
|---|---:|---:|---:|
| B0, app model | 0.384 [0.318, 0.452] | -0.211 | 0.462 |
| B1, recalibrated | 0.325 [0.277, 0.378] | -0.055 | 0.367 |
| ridge | 0.420 [0.343, 0.494] | -0.252 | 0.511 |
| GBM | 0.218 [0.198, 0.238] | -0.034 | **0.251** |
| **MLP (shipped)** | **0.195** [0.177, 0.212] | **-0.006** | 0.255 |

- The app model's error is about 47% at 1σ, not 25%, and it reads about 20% high
  in 2024-26.
- MLP minus B1 is -0.130 [-0.181, -0.083], so the MLP ships. On storm days, both learned
  models still leave about 25%.
- Its 68.3% band, fitted on 2023 residuals, covered 68.4% of test orbits (61.8-73.6%
  across Ap levels).
- It feeds the planner only, at 434-527 km. `atmosphere.density_kg_m3` is unchanged, so
  PI-GAT's inputs do not move. Each plan stores its density source and error, and the
  Avoidance tab shows them.

### 5.2 Learned drag policy: not built

The question is whether RL, or a network imitating a dense search, could beat the
planner's grid (at most 81 schedules per start). Speed is not a case, because the grid
takes about 1 s. For quality, 300 synthetic flagged encounters were run, and every grid
schedule was scored next to a 161-point scan of along-track displacement
([`docs/drag-policy.md`](docs/drag-policy.md)).

- **Choosing a schedule is one-dimensional.** All 24,092 grid schedules matched the
  scan's worst-case Pc at the same displacement to 0.001 in log10. No verdict differed.
- **The grid leaves nothing.** It certified exactly the encounters the scan certified.
- **Every refusal is physics.** In all of them, the most displacement the vehicle could
  deliver was smaller than the pair's along-track position uncertainty.

So no policy is built. Better orbit knowledge is the only lever, which the follow-up in
Section 11.3 tests.

## 6. Running it

```bash
# backend (Python 3.11+)
cd backend && python -m venv .venv && .venv/Scripts/activate   # or: source .venv/bin/activate
pip install -r requirements.txt
python -m app.pipeline all              # seed, ingest, screen, detect, brief, plan (~2-4 min)
uvicorn app.main:app --port 8010

# frontend
cd frontend && npm install && npm run dev   # http://localhost:5173, proxies /api to :8010

# tests
cd backend && python -m pytest tests -q
python -m pytest training/tests -q          # PI-GAT trainer (needs torch)
cd fsw && cargo xtask t0 && cargo xtask t1  # flight software, host tiers
```

**Configuration.** All settings are `OCW_*` environment variables
(`backend/.env.example`):

- `OCW_UNCERTAINTY_MODEL=pigat` serves PI-GAT. The default is v2.
- `OCW_HORIZON_DAYS=5` screens far enough ahead for drag plans to certify.
- `GEMINI_API_KEY` enables LLM briefings.

Vehicle properties are data, in `backend/vehicles.json`.
`.github/workflows/pipeline.yml` runs the pipeline every 6 h on free runners.

**Space-Track safety.**
- The client defaults to Space-Track's test host. Production needs both
  `OCW_SPACETRACK_BASE_URL` and `OCW_SPACETRACK_ALLOW_PRODUCTION=true`.
- Requests are spaced at least 3 s apart and are never retried.
- Production requests are refused outside :10-:20 and :40-:50 UTC, the quiet
  minutes Space-Track asks scripts to use.
- No code touches `gp_history`. Bulk history comes from Space-Track's yearly
  zip bundles (`training/load_tle_zip.py`, no API requests). New element sets
  come from one GP query filtered on `CREATION_DATE` greater than the previous
  check, at most once a day (`training/collect_history.py`).
- CI never contacts Space-Track.

These guards were added after a misbehaving CI job got the account suspended.

**Public site.** The public deployment has no backend. After each scheduled
screening, `pipeline.yml` exports the API's responses as static JSON
(`backend/scripts/export_static.py`), builds the frontend with
`VITE_DATA_MODE=static`, and deploys the folder to Vercel. It is a read-only
snapshot refreshed every 6 h: drag planning, briefings, replay runs and
synthetic encounters need the local backend. The exporter refuses a database
holding Space-Track rows and withholds replay scenarios built on Space-Track
TLEs, so the 2009 replay is local-only for now. To preview the public build
from a local database (never deploy this):

```bash
cd backend && python scripts/export_static.py build --out ../frontend/public/data --local-preview
cd ../frontend && VITE_DATA_MODE=static npm run build && npx vite preview
```

The deploy job runs once the repo has the `VERCEL_TOKEN`, `VERCEL_ORG_ID` and
`VERCEL_PROJECT_ID` secrets; set the `SITE_URL` variable for absolute
link-preview images. See `docs/public-launch-plan.md`.

---

# Part II. The uncertainty models

## 7. Problem

SGP4 error grows with TLE age, most along-track, and it depends on altitude, drag and
space weather. Its tail is dominated by unmodelled maneuvers. When the hard-body radius
R is much smaller than the encounter-plane sigmas (metres of body against kilometres of
sigma), Pc ≈ R²/(2σxσy):

- An **overstated** σ dilutes Pc and hides risk.
- An **understated** σ overstates confidence.

So an uncertainty model is judged on two things, in order:

1. **Coverage.** The stated 95.4% region must contain the true error about 95.4% of the
   time.
2. **Sharpness.** Among models that cover, the smaller region is better.

The off-diagonal terms matter too. Radial and along-track errors are dynamically
coupled, and the projected ellipse depends on the ellipsoid's orientation.

## 8. Data and protocol

| | |
|---|---|
| Archive | 131,993 TLEs of 18,787 objects, 2026-04-17 to 2026-07-28 (CelesTrak) |
| Label | propagate a TLE to its successor's epoch; error in the successor's RSW frame (km) |
| Pairs | 67,909; **60,432** after dropping pairs that bracket a detected maneuver (11.0%) |
| Split | by object, 60 / 20 / 20 fit / calibrate / test, identical for both models |
| Test | 12,430 pairs, 3,552 objects, 97 snapshot days, **read once** (2026-11-30) |

Every PI-GAT choice (arms, selection statistic, seeds) was pre-registered in
[`docs/pigat-design.md`](docs/pigat-design.md) before the test split was read. The
evaluator hashes 26 frozen files before and after reading test. Both models are
conditional on *no detected maneuver*. A maneuvering object invalidates its screening,
and the detector reports that separately.

## 9. v2: quantile regression + conformal

**Inputs:** four scalars per TLE (age, perigee altitude, eccentricity, B\*).

1. **Quantile regression.** Pinball loss on `log|err|` per component and level, solved
   by IRLS in numpy. It cut along-track pinball loss by 58% against a Gaussian-scale fit.
2. **Split-conformal calibration, Mondrian by orbit regime.** The calibrate split's
   residual quantile is added back per regime. This gives distribution-free marginal
   coverage, and conditional coverage per regime, which a global multiplier does not.

**Why the first version failed.** v1 fitted `log σ` by OLS with a Gaussian correction
and trimmed the top 0.1% of errors. Its 2σ coverage was 0.784 / 0.696 / 0.855 (R / S / W)
against 0.954. Split by object type, the along-track 95.4th-percentile |z| is **2.38 for
debris and 10.2 for payloads**. The heavy tail was unmodelled maneuvers, not SGP4
physics, which is why training pairs are now maneuver-screened. A Student-t scale model
was also tried and rejected (fitted ν 0.5-1.8). It is recorded in the artifact under
`rejected_models`.

**v2 held-out coverage**, measured on held-out objects:

| | 1σ (0.683) | 2σ (0.954) | 3σ (0.997) |
|---|---:|---:|---:|
| radial | 0.687 | 0.955 | 0.997 |
| along-track | 0.665 | 0.947 | 0.997 |
| cross-track | 0.657 | 0.947 | 0.997 |

v2 is marginal. It gives three independent widths and says nothing about correlation.

## 10. PI-GAT

PI-GAT predicts a mean and a full RSW covariance per TLE, conditioned on the TLE and on
its orbital neighbours.

- **Graph.** For each snapshot day T, a context node is each object's latest TLE in
  `[T - 10 d, T)`. Each query links to its 8 nearest shell neighbours (|Δperigee| ≤ 30 km,
  |Δinc| ≤ 5°). Causality is enforced in shared code: context epochs are before T, and
  queries feed nothing.
- **Features.** 29 per node: orbit shape, B\*, element rates against the previous TLE,
  SGP4-measured drag, SATCAT type and causal space weather. There are 17 per edge.
- **Network.** Three edge-conditioned GATv2 layers (d = 64, 4 heads; 130,603
  parameters). Neighbour dropout is p = 0.15, so the edge-free mode stays in
  distribution.
- **Covariance head.** `Σ = D C D + εI`, with C from a row-normalised Cholesky factor, so
  Σ is positive-definite by construction.
- **Physics residuals.** Secular Clohessy-Wiltshire terms with the Schweighart-Sedwick J2
  correction, plus a drag forcing driven by a learned exospheric-temperature offset.
  These constrain the mean via autograd at collocation ages.
- **Calibration.** The same Mondrian split-conformal as v2, applied to the Mahalanobis
  radius (joint) and to each component (marginal).
- **Serving.** A numpy forward pass reproduces torch to 2e-5 relative.

Training took about 3 h on a 4 GB laptop GPU (RTX 3050 Ti). Full method:
[`docs/pigat.md`](docs/pigat.md).

## 11. Results

### 11.1 Headline

![PI-GAT vs v2 comparison, four panels](docs/figures/pigat_vs_v2.png)

*Figure II.1. PI-GAT vs v2 on the test split.*
- *(a) Joint-ellipsoid reliability over 24 levels. The raw network Gaussian misses by up
  to 4.8 points, so the conformal layer is required.*
- *(b) Median 95.4% ellipsoid volume ratio by regime. MEO (36 rows) is omitted.*
- *(c) Joint coverage at 95.4% with object-bootstrap CIs.*
- *(d) Ablation arms, as median per-row volume ratio against v2.*

*Generated from `eval.json` by
[`docs/figures/make_pigat_vs_v2.py`](docs/figures/make_pigat_vs_v2.py).*

**Table II.1.** Test split, 95.4% level unless stated.

| metric | v2 | PI-GAT |
|---|---:|---:|
| joint ellipsoid coverage (95% CI) | 0.9531 [0.946, 0.960] | 0.9464 [0.938, 0.954] |
| marginal coverage R / S / W | 0.955 / 0.947 / 0.947 | 0.954 / 0.949 / 0.947 |
| median half-width R / S / W (km) | 1.93 / 35.2 / 0.61 | **0.69 / 19.8 / 0.42** |
| median ellipsoid volume, per row, vs v2 | 1 | **0.046** |
| rows with a smaller ellipsoid than v2 | | 92% |
| median Gaussian NLL | 5.54 | **4.03** |
| debris marginal coverage R / S / W | 0.996 / 0.996 / 0.989 | **0.969 / 0.966 / 0.958** |
| GEO ellipsoid volume vs v2 | 1 | **2.4x** (worse) |
| joint coverage, days with < 1k catalog objects | 0.943 | **0.910** [0.881, 0.935] |
| screening wall time | 1x | ~3.5x |

Notes:
- Coverage CIs are object-bootstrap CIs.
- PI-GAT joint-coverage rows are the production seed. All other PI-GAT rows are 3-seed
  means.

### 11.2 Ablations

The same arms were evaluated on identical rows, as the mean over 3 seeds. Lower is
sharper.

| arm | what changes | volume vs v2 | Δ median log det vs PI-GAT |
|---|---|---:|---:|
| A4 **PI-GAT** | shipped arm | **0.046** | |
| A2 | MLP, same features, no graph | 0.059 | +0.29 |
| A7 | PI-GAT weights, edges removed | 0.058 | +0.28 |
| A5 | diagonal covariance head | 0.062 | +0.11 |
| A3 | no physics terms | 0.047 | -0.02 (no effect) |
| A6 | + conjunction edges | 0.047 | +0.11 (seed sd 0.12) |

### 11.3 Downstream

- **Drag planner.** These are the 300 encounters of Section 5.2. Each secondary's
  uncertainty is that of a real catalog object crossing the asset's altitude, identical
  under both models.

  | | v2 certifies | PI-GAT certifies | only PI-GAT | only v2 |
  |---|---:|---:|---:|---:|
  | all 300 | 81 | **165** | 92 | 8 |
  | FLOCK 4G-15 (159) | 26 | 85 | 59 | 0 |
  | FLOCK 4H-22 (141) | 55 | 80 | 33 | 8 |

  - Exact McNemar p = 3e-19.
  - On 4G-15 the gain is the asset's own along-track σ: a median of 114 km under v2 and
    24 km under PI-GAT. On 4H-22 the asset is the same under both models, and the gain
    comes from the secondaries, which PI-GAT puts about 35% tighter.
  - The extra plans are not riskier. Scored by v2, the 92 schedules only PI-GAT
    certifies have a median worst-case Pc of 8e-8, and none reaches 1e-4.
  - A constructed secondary with no tracking history flattered v2: 156 certified, against
    81 with real objects.
  - Switching campaign planning to PI-GAT is recommended but not made, because
    `OCW_UNCERTAINTY_MODEL` switches screening too.
- **FLOCK 4G-15 vs STARLINK, one real event:**
  - v2 refuses. A 39.4 km shift is less than the 63.4 km combined along-track σ.
  - PI-GAT with catalog context certifies, against a combined σ of 31.2 km.
  - This is one event with no ground truth.
- **An integration finding.** PI-GAT exposed a shortcut in `pc_2d` and its flight
  mirror, which predated it. That shortcut returned Pc ≈ 0.15 at a 20 km miss for thin,
  tilted ellipses, and on one frozen-clock screening it caused every Pc ≥ 1e-4 alert. It
  is now replaced by direct disk quadrature.

## 12. Discussion

**What holds:**
- PI-GAT is much sharper than v2 in LEO at coverage that cannot be told apart from v2's.
- A post-review re-check on validation, with object x day two-way clustering, keeps that
  gain: median volume ratio 0.048, CI [0.023, 0.142], with v2 in-sample there.
- On debris, the control group that cannot maneuver, PI-GAT is far closer to nominal,
  because it sees object type and v2 cannot.

**What does not:**
- **The graph is not shown to help.** An MLP with the same features reaches 0.059. The
  graph's extra gain comes almost entirely from two snapshot days. With day clustering,
  no graph ablation excludes zero. On full-catalog days, the edge-free mode is slightly
  sharper.
- **The physics terms give no measurable benefit** on validation or test. They lower
  their own residuals without improving the distribution. They stay in the model only
  because the arm was pre-registered.
- **Learned correlation** is the only ablation gain that survives day clustering, and
  only on a row-paired statistic.
- **The test CIs are too narrow.** About 70% of test rows sit on three days, and errors
  on the same day are correlated. The slight joint undercoverage (0.9464) is therefore
  not shown to be real.

**The honest summary:** most of the improvement comes from per-object conditioning (29
features instead of 4, a learned heteroscedastic scale, a joint construction), not from
the graph or the physics. PI-GAT ships opt-in. v2 remains the default.

## 13. Limitations

- **No real covariance.** Pc here is a screening indicator from modelled uncertainty,
  not operational Pc. Operator CDMs remain authoritative.
- **The label is itself a TLE.** The reference state carries a few hundred metres of
  error, which the fitted σ floor absorbs.
- **Weakened conformal guarantee.** Calibration and test rows are clustered by object
  and by day, so coverage is marginal over objects.
- **Domain.** Both models are competent in LEO. MEO has too few samples. On GEO, v2
  is very wide and PI-GAT is wider. PI-GAT undercovers when the catalog context is
  small (0.910), and the regime-only Mondrian partition cannot correct that.
- **Short archive.** 3.4 months of TLEs, one solar regime. The object split is not a
  time split.
- **Drag planning** rests on assumed vehicle properties and forecast F10.7, which cannot
  anticipate storms. The density correction is tested only at 434-527 km, in near-polar
  orbits, on orbit means. Its forecast-lead term (6% per day) is still assumed. The
  planner assumes the secondary does not maneuver, and the drag studies' secondaries are
  not weighted by how often each object really comes close. Every campaign is a
  counterfactual: nothing has flown.

## 14. Reproducing the results

```bash
python training/load_tle_zip.py 2025.zip --sample 200       # optional: Space-Track yearly bulk zip
python training/collect_history.py --sample 200             # optional: new Space-Track TLEs, once a day
python training/build_error_dataset.py                      # TLE-vs-next-TLE pairs
python training/train_uncertainty.py                        # v2 -> backend/ml_artifacts/
python training/train_anomaly.py                            # maneuver detector

pip install -r training/requirements-pigat.txt              # torch, training only
python training/build_graph_dataset.py --device cuda
python training/train_pigat.py all --device cuda:0          # sweep, seeds, select on val
python training/eval_pigat.py all --split test --scratch <dir>   # reads test ONCE
python training/review_checks.py --device cuda:0            # post-review, val/cal only

python docs/figures/make_pigat_vs_v2.py                     # Figure II.1 (needs matplotlib)

python training/fetch_swarm_density.py                      # ESA Swarm densities, 2014 on
python training/train_density.py val --device cuda          # model choice on 2023
python training/train_density.py test                       # reads test ONCE
python training/train_density.py export                     # -> backend/ml_artifacts/

python training/drag_study.py --n 300                       # grid vs displacement scan
python training/drag_study.py --replay study.json --proxy --model quantile
python training/drag_study.py --replay study.json --proxy --model pigat
python training/drag_study_compare.py study_quantile_proxy.json study_pigat_proxy.json
```

The test records are committed and frozen: `data/training/pigat_runs/` (`eval.json`,
`summary.json`, `review_checks.json`) and `density_runs/test.json`. Rerunning a
benchmark would read its test split twice. The drag studies keep only their logs; the
study files regenerate from a fixed seed.

**Repository layout:**

```
backend/app/        astro (SGP4, frames, Pc, atmosphere, drag) · services (ingest, screening,
                    replay, maneuvers) · ml (numpy inference, shared features) · campaign
                    (planner, flight contract) · briefing · api
backend/ml_artifacts/  frozen model JSON
training/           offline data, training and evaluation scripts
frontend/src/globe/ the globe console
fsw/                Rust no_std flight software (Renode-emulated)
docs/               PI-GAT report and design contract, study write-ups, figures
```

## References

1. F. R. Hoots and R. L. Roehrich, *Spacetrack Report No. 3*, 1980.
2. D. A. Vallado et al., "Revisiting Spacetrack Report #3", AIAA 2006-6753.
3. F. K. Chan, *Spacecraft Collision Probability*, Aerospace Press, 2008.
4. S. Brody, U. Alon and E. Yahav, "How Attentive are Graph Attention Networks?", ICLR 2022.
5. W. H. Clohessy and R. S. Wiltshire, "Terminal guidance system for satellite
   rendezvous", *J. Aerospace Sciences* 27(9), 1960.
6. S. A. Schweighart and R. J. Sedwick, "High-fidelity linearized J2 model for satellite
   formation flight", *JGCD* 25(6), 2002.
7. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, 2005.
8. J. Lei et al., "Distribution-free predictive inference for regression", *JASA* 113, 2018.
9. ESA Swarm, DNSxPOD_2 thermospheric density (TU Delft processing),
   swarm-diss.eo.esa.int. Density results in Section 5.1 use ESA Swarm data.
