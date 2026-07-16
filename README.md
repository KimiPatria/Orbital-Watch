# Orbital Collision Watch

Conjunction screening for a watchlist of satellites against the full public
tracked-object catalog — with a learned TLE-uncertainty model feeding the
collision-probability math, a maneuver detector trained on TLE history, a
React + Three.js operations UI, and a deliberately thin, threshold-gated LLM
briefing layer that degrades gracefully to $0.

**Stack:** FastAPI + SQLite + numpy/SGP4 backend · offline training scripts
with frozen JSON artifacts · React (Vite) + react-three-fiber frontend ·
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

### Screening (watchlist vs catalog, not all-vs-all)

Three stages, mirroring how real screening services stay tractable:

1. **Apogee/perigee sieve** — discard every catalog object whose altitude
   band can't intersect the asset's band (+50 km pad).
2. **Coarse sampling** — batch-propagate survivors on a shared time grid
   (SGP4's C kernel via `SatrecArray`). The capture radius is sized so a
   true sub-threshold approach cannot hide between samples:
   `capture = threshold + v_rel_max · Δt/2`.
3. **Refinement** — re-sample flagged windows at 1 s and parabola-fit for a
   sub-second TCA, then compute geometry and probability.

Quasi-co-orbital pairs (docked vehicles, formation flyers) are excluded via
a relative-speed floor — they aren't conjunctions, and the short-encounter
Pc formulation doesn't apply to them.

### The ML layer (the part that carries the technical weight)

**1. TLE uncertainty-growth model.** Public TLEs ship **no covariance**, and
this project refuses to fake one. Instead it learns how SGP4 position error
actually grows with TLE age: for successive TLEs of the same object,
propagate the older one to the newer one's epoch and measure the difference
in the newer TLE's RSW frame. At catalog scale that yields a usable error
signal. The model is log-linear per RSW component
(`log σ = coef · features(age, perigee alt, ecc, B*)`), fit by OLS on
`log|err|` with the half-normal intercept correction, validated by
per-object holdout **sigma coverage** (|err| ≤ 1σ should hold ~68%).
Training exports a frozen JSON artifact; live inference is a bare numpy dot
product. Until you train, a clearly-labeled physics prior ships in-repo —
every API response carries the provenance (`prior` vs `tle_history`).

**2. Maneuver / anomaly detection.** Between consecutive TLEs, per-day
element rates (mean motion, eccentricity, inclination, RAAN/argp residuals
after subtracting the analytic J2 secular drift) are scored against robust
per-regime statistics (median + MAD) learned offline from the same history.
Score = max robust z; the threshold is set from the training score
distribution at a target contamination rate. A flagged secondary is called
out in briefings — a maneuvering object invalidates its screening.

Train/serve parity is structural: training scripts import the **same**
feature module the live pipeline serves with (`backend/app/ml/features.py`).

### Collision probability

Standard short-encounter 2D formulation: project the combined covariance
onto the plane perpendicular to the relative velocity, integrate over the
combined hard-body circle — computed with **Chan's series** (exact for
isotropic covariance, standard few-percent approximation otherwise), with an
analytic near-deterministic fallback. The encounter-plane ellipse shown in
the UI is the actual covariance used in the integral.

### The agent layer (deliberately thin)

- **No agentic loop.** One threshold, one non-streaming LLM call, one memo.
- Fires only when `Pc ≥ 1e-4` or `miss ≤ 1 km` (tunable) — rare by design.
- All context (object identity, launch data, risk trend, anomaly flags) is
  assembled from the local database by deterministic code; the model's only
  job is turning structured JSON into readable prose.
- **Hard daily cap** enforced in SQLite. Beyond the cap — or on any API
  error, refusal, or missing key — a deterministic template renders the
  same memo structure at zero cost.

## Honest limitations (design decisions, not fine print)

- **No public covariance exists** for TLEs. The Pc values here use *modeled*
  uncertainty from the trained growth model (or the labeled prior). Treat
  them as order-of-magnitude screening indicators, not operational Pc. Real
  CDMs from operators/18 SDS remain authoritative.
- **The "truth" signal in training is itself a TLE** — the reference epoch
  state carries its own few-hundred-metre error, so near-zero-age samples
  measure reference noise. The fitted sigma floor absorbs this; growth
  *rates* (the useful part) are unaffected.
- **SGP4 + TEME approximations:** ground tracks rotate by GMST only (no
  polar motion, no TEME→PEF equinox correction) — hundreds of metres,
  far below TLE error.
- **Maneuver detection lags** by one TLE update: an event is only visible
  once the post-burn TLE is published.
- **Docked/formation pairs are excluded** by the relative-speed floor
  rather than analyzed — secular proximity analysis is a different problem.
- **GitHub Actions cache is best-effort** — deep TLE history can be evicted;
  a free Space-Track account restores 90+ days on demand.

## Running it

### Backend

```bash
cd backend
python -m venv .venv && .venv/Scripts/activate   # or source .venv/bin/activate
pip install -r requirements.txt
python -m app.pipeline all        # seed + ingest + screen + detect + brief (~2-4 min)
uvicorn app.main:app --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev                        # http://localhost:5173, proxies to :8000
```

### Tests

```bash
cd backend && python -m pytest tests -q    # 20 tests: astro, Pc math, ML, briefing gate
```

### Training (offline, optional but the whole point)

```bash
# Option A: just run the pipeline daily — every ingest appends to tle_history
# Option B: deep history now, with a free space-track.org account:
python training/collect_history.py --days 90 --sample 300

python training/build_error_dataset.py     # TLE-vs-next-TLE error samples
python training/train_uncertainty.py       # -> backend/ml_artifacts/uncertainty_model.json
python training/train_anomaly.py           # -> backend/ml_artifacts/anomaly_model.json
```

The live pipeline prefers trained artifacts over the shipped priors on next
start — no code changes, no redeploy.

### LLM briefings (optional)

Set `ANTHROPIC_API_KEY` (or `OCW_ANTHROPIC_API_KEY` in `backend/.env`).
Without a key the system produces template briefings and costs nothing.

### Scheduling

`.github/workflows/pipeline.yml` runs the pipeline every 6 h on free public
runners and persists the SQLite store via the Actions cache — which means
**scheduled runs build the training corpus automatically**. `train.yml` is a
manual dispatch that trains and (optionally) commits fresh artifacts.

## Configuration

Everything is `OCW_`-prefixed env vars (see `backend/.env.example`):
screening horizon/step/thresholds, alert gates, LLM model + daily cap,
CelesTrak group list, Space-Track credentials.

## Repo layout

```
backend/
  app/astro/       TLE parsing, SGP4 batches, frames, ground tracks, Pc (Chan)
  app/services/    CelesTrak/SATCAT ingest, Space-Track client, screening, anomaly scan
  app/ml/          frozen-artifact loading + numpy-only inference (+ shared features)
  app/briefing/    threshold gate, context assembly, LLM call, template fallback
  app/api/         REST routes + WebSocket status bridge
  ml_artifacts/    committed model artifacts (priors ship; trained replace them)
  tests/           pytest suite
training/          offline scripts: collect, build dataset, train, export
frontend/          React + Vite: dashboard, 3D orbit view, encounter geometry,
                   uncertainty-model explorer, briefings
.github/workflows/ scheduled pipeline, manual training, CI
```
