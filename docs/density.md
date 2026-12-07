# Learned thermospheric density: does it beat the app's model?

Phase 4 of the ML plan. Protocol written 2026-12-07, before any density data was
analysed (only two days had been fetched, to test the downloader).

## Why, and why not from debris decay

The drag-campaign planner predicts how far a Dove can move by changing its drag, and
how uncertain that is. Both depend on density from `app/astro/atmosphere.py`: a
layered exponential with a Jacchia-style temperature correction, checked against one
ISS anchor. Its error bar (`density_uncertainty_factor`, 25% in the 300-600 km band) is
an assumption, not a measurement.

The plan was to learn density from the decay of debris. The local database cannot
support that: it holds 102 days of TLEs (2026-04-17 to 07-28), and only 5 debris objects
below 600 km have a deep history. So the truth used here is density *measured* by
satellites instead.

## Data

- **Density.** ESA Swarm DNSxPOD_2 (TU Delft processing), from
  `swarm-diss.eo.esa.int`, public, no login. Swarm A, B and C, 2014-01 to the latest
  day served. It is derived from precise orbits, so it resolves about one orbit, not
  less. The unit of data is one orbit (ascending node to ascending node, at least 90% of
  samples flagged nominal): its mean density, mean altitude, and local solar time at the
  ascending node. Swarm A and C fly side by side at about 430-470 km, B at about
  500-530 km. That brackets the two steerable Doves (475 and 504 km).
  `training/fetch_swarm_density.py`; per-file sha256 in
  `data/training/density_runs/swarm_manifest.csv`. Some samples flagged nominal carry
  ESA's fill value (9.99e32), so any orbit with a mean outside 1e-16 to 1e-9 kg/m^3 is
  dropped. This was found in the smoke test, which used only 2014-15 data.
- **Space weather.** CelesTrak `SW-All.csv` (the same source the app ingests, full
  history), cached in `data/cache/spaceweather/`.

## Target and models

Target: `y = ln(rho_measured / rho_app)` per orbit. `rho_app` is
`atmosphere.density_kg_m3` at the orbit's mean altitude, called the way the app calls
it: that day's F10.7, the centred 81-day mean, and that day's Ap.

| | what |
|---|---|
| B0 | the app's model as is (y_hat = 0) |
| B1 | B0 times one constant, fitted on train (a recalibration) |
| B2 | ridge regression of y on the features below |
| M-GBM | gradient boosting on the same features |
| M-MLP | a small neural network on the same features (GPU) |

Features use only daily space weather of the kind the app stores: F10.7 for the day
and the day before, the centred 81-day mean, and Ap for the day and the two before it.
Also altitude, `ln rho_app`, day of year (annual and semiannual terms), and local solar
time at the ascending node (sine and cosine). No satellite identity
(`backend/app/ml/density_features.py`). A trailing 81-day mean was dropped before any
analysis, because the app's database does not store it.

## Split (by time)

- **Train:** 2014-01-01 to 2022-12-31.
- **Validation:** 2023. Used for model choice (GBM or MLP), hyperparameters, early
  stopping, and calibrating the uncertainty.
- **Test:** 2024-01-01 to the end of the data. Read once. It holds the solar-cycle 25
  maximum and the May 2024 storm, so it is a hard, forward-in-time test.

## Metrics and decision

Primary: root-mean-square of the log error per orbit on the test period (natural log,
so 0.10 is about 10%). CIs come from a moving-block bootstrap over days (27-day blocks,
one solar rotation), with satellites in a block resampled together.

1. **The app's own error, measured.** Report B0's test bias and RMS, by satellite and
   for storm days (Ap at least 30). That replaces the assumed 25%, whatever else happens.
2. **Ship the learned correction** (the better of GBM and MLP on validation) only if its
   test RMS is lower than B1's, with the 95% CI of the difference excluding zero.
   Beating B0 is not enough, because a constant recalibration could do that.
3. If it does not, ship B1 if it beats B0 by the same rule. Otherwise ship nothing.
4. **Uncertainty.** Whatever ships also gets a measured error bar: the 68.3% interval of
   its validation residuals (by Ap level), checked for coverage on test. That replaces
   the static term of `density_uncertainty_factor` inside the altitudes Swarm covers.
   Outside them, the existing value stays and the code says so.

Where it would plug in: the planner's density only, not
`atmosphere.density_kg_m3` itself. PI-GAT's features were trained on the current
function and must not shift under it.

## Result (2026-12-07)

198,066 orbits were fetched (13,945 daily files, none failed). Test: 2024-01-01 to
2026-09-30, 1,004 days, 43,061 orbits. `data/training/density_runs/{val,test}.json`
and `.log`.

**Validation (2023), for model choice.** RMS log error: B0 0.350, B1 0.344, B2 0.311,
GBM 0.229, MLP 0.201 (three seeds averaged). The MLP was chosen.

**Test, read once:**

| | RMS log error | 95% CI | bias | storm days (Ap 30+, 3,420 orbits) |
|---|---|---|---|---|
| B0, the app's model | 0.384 | 0.318 to 0.452 | -0.211 | 0.462 |
| B1, recalibrated | 0.325 | 0.277 to 0.378 | -0.055 | 0.367 |
| B2, ridge | 0.420 | 0.343 to 0.494 | -0.252 | 0.511 |
| GBM | 0.218 | 0.198 to 0.238 | -0.034 | 0.251 |
| **MLP** | **0.195** | 0.177 to 0.212 | -0.006 | 0.255 |

- **The app's own error, measured.** It is about 0.38 in log (roughly 47% at 1 sigma),
  not the assumed 25%. It also runs about 20% high in 2024-26, and about 0.46 on storm
  days. The ridge fit got *worse* on test than on validation: a linear correction
  learned in quieter years extrapolated badly into the solar maximum.
- **The learned correction halves it.** MLP minus B1: -0.130 (CI -0.181 to -0.083), so
  it ships under rule 2. Each satellite gets 0.19 to 0.21. It is not better than the
  GBM on storm days (0.255 against 0.251), where both still leave about 25%.
- **Its error bar holds.** The 68.3% band from 2023 residuals covered 68.4% of test
  orbits: 67.6%, 73.6%, 61.8% and 70.8% across the four Ap levels.

**What shipped.**
- `backend/ml_artifacts/density_model.json`: the three networks, served in numpy by
  `app/ml/density_model.py`. They match torch to 3e-7.
- `app/campaign/density.py`: the planner's density. The correction is used inside
  434-527 km on days with real space weather, under `settings.density_model =
  "learned"` (the default). Elsewhere the app model stays, and the reason is reported.
- **Three planner inputs change:** the physical cross-check on drag authority, the
  density ratio across the campaign window, and the density term of the displacement
  budget. That term is now the measured error (about 19% learned, about 31-35% for the
  app model) instead of the assumed 25%.
- **The plan shows it.** Each plan stores its density (value, source, correction,
  measured error), and the globe's Avoidance tab shows it under "Drag authority".
- `atmosphere.density_kg_m3` is unchanged, so PI-GAT's inputs do not move.

**Effects and limits.**
- On a copy of the database, event 7254 (FLOCK 4G-15), planned as of 3 days before
  closest approach, used the correction (-16%), and its density budget term was 19.5%
  instead of 25%.
- Phase 3's study used default space weather, so it now gets the app model's measured
  error (about 33%) instead of 25%. Its refusals were all position uncertainty, so that
  conclusion does not depend on it. It was not rerun.
- Coverage is about 434-527 km, near-polar orbits (Swarm), and orbit means. Densities on
  shorter scales, other inclinations, and forecast space weather were not tested. The
  forecast-lead term (6% per day) is still the old assumption.
- Data: ESA Swarm (DNSxPOD_2, TU Delft processing) and CelesTrak space weather. Credit
  ESA when results are shown.
