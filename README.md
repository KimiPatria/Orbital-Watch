# Orbital Collision Watch

Conjunction screening for a watchlist of satellites against the full public
tracked-object catalog. The system combines a learned TLE-uncertainty model
that feeds the collision-probability math, a maneuver detector trained on
TLE history, a React + Three.js operations UI, and a thin, threshold-gated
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
                             train_uncertainty   ─────────┼─────────►│ model (JSON     │
                             train_anomaly                │ artifacts│ artifact)       │
                                                          └─────────►│ maneuver detect │
                                                                     └──────┬──────────┘
                                    threshold gate (Pc or miss) ────────────┤
                                    ┌───────────────────────────┐           │
                                    │ briefing: ONE LLM call,   │◄──────────┘
                                    │ daily cap, template       │
                                    │ fallback                  │
                                    └───────────────────────────┘
```

### Screening

Three stages, mirroring how real screening services stay tractable:

1. **Apogee/perigee sieve**: discard every catalog object whose altitude
   band cannot intersect the asset's band (+50 km pad).
2. **Coarse sampling**: batch-propagate survivors on a shared time grid
   (SGP4's C kernel via `SatrecArray`). The capture radius is sized so a
   true sub-threshold approach cannot hide between samples:
   `capture = threshold + v_rel_max · Δt/2`.
3. **Refinement**: re-sample flagged windows at 1 s and parabola-fit for a
   sub-second TCA, then compute geometry and probability.

Quasi-co-orbital pairs, such as docked vehicles or formation flyers, are
excluded via a relative-speed floor. They are not conjunctions, and the
short-encounter Pc formulation does not apply to them.

### The ML layer

**1. TLE uncertainty-growth model.** Public TLEs ship with no covariance,
and this project does not fabricate one. Instead it learns how SGP4
position error actually grows with TLE age: for successive TLEs of the
same object, propagate the older one to the newer one's epoch and measure
the difference in the newer TLE's RSW frame. At catalog scale that yields
a usable error signal. The model is log-linear per RSW component
(`log σ = coef · features(age, perigee alt, ecc, B*)`), fit by OLS on
`log|err|` with a half-normal intercept correction, and validated by
per-object holdout sigma coverage (|err| ≤ 1σ should hold approximately
68% of the time). Training exports a frozen JSON artifact; live inference
is a bare numpy dot product. Until trained, a clearly-labeled physics
prior ships in-repo, and every API response carries the provenance
(`prior` vs `tle_history`).

**2. Maneuver and anomaly detection.** Between consecutive TLEs, per-day
element rates (mean motion, eccentricity, inclination, RAAN/argp residuals
after subtracting the analytic J2 secular drift) are scored against robust
per-regime statistics (median and MAD) learned offline from the same
history. The score is the maximum robust z-value; the alert threshold is
set from the training score distribution at a target contamination rate.
A flagged secondary is called out in briefings, since a maneuvering object
invalidates its screening.

Train and serve parity is structural: training scripts import the same
feature module the live pipeline serves with (`backend/app/ml/features.py`).

### Collision probability

Standard short-encounter 2D formulation: project the combined covariance
onto the plane perpendicular to the relative velocity, then integrate over
the combined hard-body circle. This is computed with Chan's series, which
is exact for isotropic covariance and a standard few-percent approximation
otherwise, with an analytic near-deterministic fallback. The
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
with the frozen ML artifacts as-is — replay is a new *ingestion source*,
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
  `data/replay/` and in the `replay_tles` SQLite table — the demo reproduces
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
  is operationally decisive — real conjunction assessment uses
  special-perturbation ephemerides and tracked covariances that public TLEs
  don't carry.

New scenarios are one `Scenario` entry in `backend/app/services/replay.py`.

## Limitations

- **No public covariance exists** for TLEs. The Pc values here use modeled
  uncertainty from the trained growth model, or the labeled prior. Treat
  them as order-of-magnitude screening indicators, not operational Pc.
  Real CDMs from operators or 18 SDS remain authoritative.
- **The "truth" signal in training is itself a TLE.** The reference epoch
  state carries its own few-hundred-metre error, so near-zero-age samples
  measure reference noise. The fitted sigma floor absorbs this; growth
  rates, the useful part, are unaffected.
- **SGP4 and TEME approximations:** ground tracks rotate by GMST only, with
  no polar motion and no TEME-to-PEF equinox correction, an error of
  hundreds of metres, far below TLE error.
- **Maneuver detection lags** by one TLE update: an event is only visible
  once the post-burn TLE is published.
- **Docked or formation pairs are excluded** by the relative-speed floor
  rather than analyzed. Secular proximity analysis is a different problem.
- **GitHub Actions cache is best-effort.** Deep TLE history can be evicted;
  a free Space-Track account restores 90+ days on demand.

## Running it

### Backend

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
python -m app.pipeline all        # seed + ingest + screen + detect + brief (~2-4 min)
uvicorn app.main:app --port 8010
```

### Frontend

```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173, proxies to :8010
```

### Tests

```bash
cd backend && python -m pytest tests -q    # astro, Pc math, ML, briefing gate, replay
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
against — without that, every dispatch would look "first-time" and
re-download everything, which is what caused a prior account suspension.

**Post-incident safeguards** (added after that suspension, which was
production Space-Track getting hammered with `gp_history` calls from a
misbehaving GitHub Actions run):

- **Test host by default.** `SpaceTrackClient` (`backend/app/services/spacetrack.py`)
  talks to Space-Track's dedicated test environment
  (`for-testing-only.space-track.org`) unless production is *deliberately*
  opted into by setting **both** `OCW_SPACETRACK_BASE_URL=https://www.space-track.org`
  and `OCW_SPACETRACK_ALLOW_PRODUCTION=true` — either alone is refused. A
  local run, a forked CI job, or a copy-pasted `.env` can no longer point at
  production by accident.
- **Paced, non-bursty requests.** Every request (login, `gp`, `gp_history`,
  including the batch/per-object fallback path in `collect_history.py`)
  goes through the same client instance's `_get`, which enforces a ~3 s
  floor between requests for the client's full lifetime — well under
  Space-Track's ~30 req/min limit, and not resettable per-call.
- **No retry-on-failure.** A failed request (rate limit, auth, timeout)
  raises immediately instead of retrying; `collect_history.py` only reacts
  to a failed batch by falling back to smaller/per-object requests (still
  paced by the same client), never by re-hitting the same request in a
  loop. There is no backoff logic because there is no retry loop for it to
  guard.
- **`train.yml` is dispatch-only.** No `schedule:` trigger — it only runs
  when a human explicitly runs it via `workflow_dispatch`. (`pipeline.yml`
  does run on a cron, but it only calls CelesTrak, never Space-Track
  `gp_history` — confirmed via `backend/app/pipeline.py`, which imports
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
`OCW_SPACETRACK_ALLOW_PRODUCTION=true` — see above).

## Repo layout

```
backend/
  app/astro/       TLE parsing, SGP4 batches, frames, ground tracks, Pc (Chan)
  app/services/    CelesTrak/SATCAT ingest, Space-Track client, screening,
                   anomaly scan, historical replay
  app/ml/          frozen-artifact loading + numpy-only inference (+ shared features)
  app/briefing/    threshold gate, context assembly, LLM call, template fallback
  app/api/         REST routes + WebSocket status bridge
  ml_artifacts/    committed model artifacts (priors ship; trained replace them)
  tests/           pytest suite
training/          offline scripts: collect, build dataset, train, export
data/replay/       committed archival TLE snapshots for replay scenarios
frontend/          React + Vite: dashboard, 3D orbit view, encounter geometry,
                   uncertainty-model explorer, briefings, historical replay
.github/workflows/ scheduled pipeline, manual training, CI
```
