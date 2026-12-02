# PI-GAT design contract

Physics-Informed Graph Attention Network for TLE position uncertainty.
This file is the **contract** every PI-GAT component is built against. If an
implementation has to deviate, it updates this file in the same change and says
why. Measured findings go in `docs/pigat.md` (the report), not here.

## 0. Non-negotiables (inherited from the repo)

- **$0, free data only.** No new data collection in this work: Space-Track is
  blocked; train on the existing `data/ocw.sqlite3` (`tle_history`: 131,993
  TLEs / 18,787 objects, epochs 2026-04-17 .. 2026-07-28; `space_weather`
  observed 2021-01-01 .. 2026-07-26).
- **Training offline, inference frozen, numpy only.** PyTorch is a
  *training-only* dependency (`training/requirements-pigat.txt`). The backend
  loads `backend/ml_artifacts/pigat_model.json` and runs a numpy forward pass.
  **No ONNX / onnxruntime** — it would be the first non-numpy runtime ML
  dependency and break the "runtime never needs a training stack" property the
  repo documents. The artifact is plain JSON weights + conformal tables.
- **Train/serve parity by shared code.** Every node/edge feature and the graph
  construction live in `backend/app/ml/pigat_features.py` (numpy, no torch),
  imported by both `training/build_graph_dataset.py` and `backend/app/ml/pigat.py`
  — the same rule `features.py` follows.
- **Never fake precision.** Provenance `"calibration": "pigat_conformal"` plus
  context mode (`catalog_graph` vs `isolated`) on every response.
- **Unchanged:** Chan's series and `pc_2d` (`backend/app/astro/pc.py`), the
  campaign package (`backend/app/campaign/`), `fsw/`, the replay data isolation
  (`replay_tles` is never read by training), the v2 quantile artifact and its
  flight export. `screening.py` should not need edits.
  *(Lifted by the owner on 2026-12-02 for `pc_2d` / Chan and its flight mirror
  (the out-of-series branch bug, 7.1) and for `app/campaign/planner.py` (the
  decorator now passes PI-GAT's full band through). See docs/pigat.md 6.10,
  6.12.)*
- **Windows console is cp1252** — ASCII-only log/progress strings.
- Run Python with `backend/.venv/Scripts/python.exe`; training scripts bootstrap
  `backend/` onto `sys.path` via `training/_common.py`.

## 1. Data: pairs, splits, causality

### 1.1 Pairs (labels)
Exactly the pairs of `training/build_error_dataset.py`: reuse its
`iter_object_series`, `pairs_for`, `step_scores` (import, don't copy). Label
`y = r_pred - r_ref` in the reference TLE's RSW frame (km), signed, 3-vector.
`tau = age_days = epoch_ref - epoch_old`. The builder must reproduce the CSV's
67,909 rows (assert count; spot-check `(norad_id, age_days, err_*)` equality).
Each row additionally records `epoch_old`, `epoch_ref`, the index of the old
TLE in the object series, `maneuver_score`, `object_type`.

### 1.2 Screening and split (identical to v2, so the test set is identical)
`keep = maneuver_score < anomaly_artifact["threshold"]` (same as
`train_uncertainty.py`). Object-level split replicated **exactly**:
`rng = np.random.default_rng(42); uniq = np.unique(ids[keep]); rng.shuffle(uniq)`
then 60% fit / 20% calibrate / 20% test by object. Validation for early stopping
and every hyperparameter choice = 15% of *fit objects* (`default_rng(7)`).
**The test split is touched once per arm, after all choices are frozen.**

### 1.3 Snapshots and causality (the leakage rules)
Graphs are built per **snapshot day** `T` = 00:00 UTC of a calendar day.
A pair with old-TLE epoch `t0` belongs to snapshot `T = floor_day(t0)`; so
`T <= t0 < t_ref`.

- **Query node** = the pair's old TLE (epoch `t0`). Its own features use that
  TLE plus its own *previous* TLE (epoch < `t0`) for rates.
- **Context nodes** at `T` = for every object, its latest TLE with
  epoch `< T` and staleness `T - epoch <= 10 d`. Features use only TLEs with
  epoch `< T`.
- **Space weather** for a node is taken at `D = floor_day(reference) - 1 day`
  (query: `floor_day(t0) - 1`; context: `T - 1`), observed rows only
  (`data_type in (OBS, INT)`), never `PRD/PRM`. `f107_c81` in the DB is a
  *centered* 81-day mean (it contains ~40 days of future) and **must not be
  used**; compute a trailing 81-day observed mean instead.
  *Audit correction:* an `INT` row is CelesTrak's interpolation over a missing
  F10.7 day (in this archive 2026-05-09 = mean(05-08, 05-10) exactly), so it
  contains the flux of `D + 1`, measured after `T`. It may appear inside a
  trailing window of a later `D` but is **never used as `D` itself**; that
  day falls back to the latest observed day in `D-3 .. D-1` (below).
- **Edges:** context->context and context->query only. **No query->query and
  no query->context edges** (a query's TLE can postdate `T`). A query never
  links to its own object.
- Test objects may appear as *context* for fit queries (their past TLE
  features only, never a label). This is not label leakage; state it.

### 1.4 As implemented (Track A; `training/build_graph_dataset.py`, `training/graph_data.py`)
Pinned-down choices the contract left open, and the few deliberate deviations:

- **Every CSV row is a query**, maneuver-flagged ones included (`q_manv`
  lets the trainer apply `keep`); queries feed nothing, so this cannot change
  any other node. `q_manv` is the CSV's 3-dp value, so `keep` is v2's to the
  row (60,432 kept). The full CSV is compared field by field, not spot-checked.
- `q_regime` uses the CSV-rounded perigee (exactly v2's bins); the
  `QUERY_PHYSICS` `regime` uses the unrounded perigee (what serving computes).
  They differ on 1 of 67,909 rows.
- **Validation split:** `fit_ids` sorted, `default_rng(7).shuffle`, first
  `int(0.15 * n_fit)` objects are validation and leave `fit`
  (`graph_data.v2_split_masks`).
- Context includes objects with a single TLE in the archive (161 objects
  `iter_object_series` skips because they cannot form a pair).
- **Missing space weather** (no observed row for D): atmosphere reference
  conditions, `WeatherTerms.defaulted = True` (provenance, not a feature).
  The training archive is fully covered (every D and its 81-day window); the
  builder asserts it.
- The fit-window weather means (D-3..D) are taken over F10.7, the trailing
  81-day mean and Ap separately, then pushed through the temperature /
  density formula once (not a mean of temperatures).

*Audit (adversarial review of Track A) -- changes and findings:*
- **Weather carry-forward, one rule for train and serve**
  (`pigat_features.snapshot_weather`): `D = floor(T) - 1`; if `D` has no
  usable row (missing, or `INT`), the latest row in `D-3 .. D-1`
  (`WeatherTerms.carried_days`), else reference conditions (`defaulted`).
  At serving time the strict rule defaulted to F10.7 = 140 for every query
  from 2026-07-28 on, because the cached file's last observed day is 07-26;
  the builder now calls the same function. In the archive it fires once
  (snapshot 2026-05-10 uses D = 05-08); recorded in
  `meta.params.weather_carried_snapshots`.
- **Serving builds graphs from the DB without the training script:**
  `catalog_nodes(conn, T, detector)` (each object's latest TLE in
  `[T - 10 d, T)` from `tle_history` + `tle_current`, plus its predecessor
  within 15 d, the anomaly-rate gap limit), `query_nodes(conn, tles, detector)`
  and `snapshot_weather`. Only epochs `< T` are ever read for context. On the
  real archive these reproduce the stored snapshots 2026-07-24 (18,374
  context nodes), 07-16, 05-27 and 04-18 bit for bit (features, edges and
  query links). **Serving must use `T = snapshot_day(query epoch)`**,
  not "now": that is the only `T` the model is trained on.
- Causality is by **epoch**, not by publication: 30.2% of context TLEs were
  first *downloaded* into this archive at or after their snapshot `T` (the
  sparse full-catalog pulls backfill older epochs). Real publication lag is
  typically hours. A real-time system at `T` would have held most of them,
  but not necessarily those within hours of `T`. No label information is
  involved, but this is not a replay of what the system knew at `T`.
- `type_unk` is identically 0 in training (the archive's 18,787 objects are
  PAY 16,149 / DEB 2,636 / R/B 2), so an `UNK` or rocket-body query at
  serving time is out of distribution in that feature.
- The frozen maneuver detector's per-regime statistics were fitted on the
  whole archive (as for v2). This is a global-statistics dependence, not
  per-sample leakage.

## 2. Features (`backend/app/ml/pigat_features.py`)

Fixed transforms only (no fitted scalers), so the artifact needs no scaler and
parity is by code. Exact formulas are the implementer's, but names, order and
meaning below are the contract (exported as `NODE_FEATURES`, `EDGE_FEATURES`,
`QUERY_PHYSICS` lists; the artifact stores the lists and inference refuses a
mismatch, as `uncertainty.py` does).

**NODE_FEATURES** (query and context share the space):
perigee_alt_norm, apo_minus_peri_log, ecc_log, cos_inc, sin_inc, bstar_norm,
bstar_sign, mean_motion_norm, ndot_slog (TLE first derivative of mean motion,
rev/day^2, signed-log), staleness_log (0 for queries), type_pay, type_deb,
type_rb, type_unk, has_prev, dn_rev_day2_slog, de_per_day_slog,
dinc_deg_day_slog, draan_resid_slog, dargp_resid_slog (the five
`anomaly_pair_features` rates vs the previous TLE, 0 when none), prev_dt_log,
maneuver_last_log (frozen detector score of the last step / threshold, log1p),
drag_accel_log, drag_accel_valid (`astro.drag.measure_sgp4_drag_accel`),
f107_norm, f107_trail81_norm, ap_log, dap_log (Ap(D) vs mean Ap over D-3..D-1),
rho_ratio_log (log of `density_kg_m3(h_mean, weather at D)` over density at the
mean weather of D-3..D, i.e. the density change SGP4's frozen B* cannot see).

**EDGE_FEATURES** (source j -> target i):
dperigee (/30 km), dapogee (/30 km), dinc (/5 deg), sin_draan, cos_draan,
dmean_motion, is_shell, is_conj, conj_dr_r, conj_dr_s, conj_dr_w (/100 km),
conj_dv_r, conj_dv_s, conj_dv_w (/10 km/s), conj_tca_frac (t_TCA-T over the
horizon), conj_vrel (/15 km/s), src_staleness_log. Conj fields are 0 on shell
edges.

**Shell edges:** candidates with |dperigee| <= 30 km and |dinc| <= 5 deg;
distance sqrt((dperi/30)^2 + (dapo/30)^2 + (dinc/5)^2); k = 8 nearest. All
source object types (type is a node feature, so attention can learn that
debris is a non-maneuvering density probe). Built with sort-by-perigee windows,
never an N x N matrix (N ~ 18k).

**Conjunction edges** (ablation only): screening Stage 1 (perigee/apogee band,
+50 km pad) + Stage 2 (coarse SGP4 sampling over [T, T + 2 d] -- the repo's
`horizon_days` default -- capture radius as in `screening.py`), query vs context, up
to 8 closest per query, attributes at the coarse minimum. Not servable in
production (screening never computes the secondaries' own conjunctions), so a
conj arm can only *inform*, not ship.

**As implemented** (`pigat_features.py`; the module docstring has the why):
- `sin_draan`/`cos_draan` compare RAANs moved to `T` along each TLE's J2
  secular rate (a 10-day-stale LEO node has drifted tens of degrees).
- `has_prev` = the five rates are available (a previous TLE exists *and*
  `anomaly_pair_features` accepts the gap, 0.02 <= dt <= 15 d); `prev_dt_log`
  and `maneuver_last_log` are 0 otherwise. `ndot` is the TLE field as printed
  (the ndot/2 convention), rev/day^2.
- `rho_ratio_log` evaluates density at `min(h_mean, 1500 km)`: above that the
  profile's extrapolation underflows (GEO gives 0/0) and drag is irrelevant.
  `QUERY_PHYSICS.h_mean_km` is unclipped, so a torch density port must apply
  the same clip.
- Every feature is clipped to a fixed range (nodes +-10, edges +-20 except
  `dinc`, bounded at +-36 by construction and left unclipped) and
  checked finite; no fitted scaler anywhere.
- **Conjunction edges, deviations:** attributes are taken at the *refined*
  TCA (not the coarse minimum). Refinement = linearised TCA from the sampled
  states, then Newton on `dr.dv` with SGP4 (`pigat_features.refine_tca`;
  agrees with a 1 ms resample to < 3e-6 km). An approach counts when refined
  miss < `screen_threshold_km`, relative speed >= `min_rel_speed_kms` (as
  screening's `_build_event`), and TCA lies inside `[T, T + horizon]`; one
  edge per (query, object), its closest valid approach. The all-pairs coarse
  scan runs on the GPU with torch inside the (training-only) builder;
  `pigat_features` holds the numpy sieve / capture-radius / refinement pieces.
  Per query, minima are refined in order of linearised miss until K are held
  and the next is > K-th + 3 km; on 300-query samples of four days this gave
  edge sets identical to refining every minimum below 60 km (max linearised
  error 0.21 km).

**QUERY_PHYSICS** (per query, not network inputs; consumed by the physics loss):
n_rad_day (mean motion), sma_km, inc_rad, ecc, h_mean_km, a_drag_kmday2
(SGP4 drag accel in km/day^2, 0 when invalid), drag_valid, T_now_K and T_fit_K
(exospheric temperatures from `atmosphere._exospheric_temperature` at D and at
the D-3..D mean weather), regime index.

## 3. Model (`training/pigat_model.py`; numpy mirror in `backend/app/ml/pigat.py`)

d = 64, 4 heads, SiLU everywhere differentiability matters (the head must be
C^2 in tau; no ReLU in the head).

1. Node encoder: Linear(F_node, d) -> SiLU -> Linear(d, d). Edge encoder:
   Linear(F_edge, 32) -> SiLU. Shared by query and context nodes.
2. Edge-conditioned **GATv2** layer: per head
   `score = a^T LeakyReLU_0.2(W_s h_j + W_t h_i + W_e e_ij)`, softmax over the
   target's incoming edges **plus a self-loop** (zero edge features, `is_self`
   handled by the zero vector), message `W_v h_j + W_ev e_ij`, heads concatenated,
   `h_i <- LN(h_i + W_o m_i)`, `h_i <- LN(h_i + FFN(h_i))`, FFN d->2d->d SiLU.
   The self-loop makes an isolated node (no neighbors) well defined: it is the
   replay / no-catalog fallback, and training uses **neighbor dropout**
   (drop all of a query's edges with p = 0.15) so that mode is in-distribution.
3. Layers: L1, L2 context->context (shell edges); L3 context->query.
4. Head on `z = [h_q, phi(tau)]`, `phi = [log1p(tau), tau/10, sqrt(tau/10)]`:
   MLP d+3 -> d -> d -> 9, SiLU, giving `mu(tau)` (3, km), `log sigma(tau)` (3),
   3 correlation params. **Covariance:** `Sigma = D C D + eps I`,
   `D = diag(sigma)`, `C = L_c L_c^T` with `L_c` lower-triangular whose rows are
   normalised to unit length (so `C` has unit diagonal and is PD by
   construction); `eps = (0.01 km)^2`. ~~The exported Cholesky is `D L_c`.~~
   *Implemented (Track B):* the exported `chol` is the closed-form 3x3
   Cholesky of `Sigma` **including** `eps I` (identical formula in torch and
   numpy) -- `D L_c` factors `D C D` only, so it would not be the factor the
   NLL and Mahalanobis scores use. The 3 correlation params are soft-bounded,
   `p = 10 tanh(raw/10)` (identity for small raw), so a float32 Cholesky never
   meets a numerically singular `C`: |corr_RS|, |corr_RW| <= 10/sqrt(101) =
   0.995, |corr_SW| <= sqrt(200/201) = 0.9975 (the S-W entry is a dot product
   of two rows and can exceed the single-entry bound; audit correction, was
   stated as 0.995 for all three), det C >= 1/(101*201) = 4.9e-5. Output affine
   `mu = raw * mu_scale_km`, `log sigma = raw + log_sigma_bias` (config
   vectors, default 1 / 0, set by the trainer from fit-split scale; stored in
   the artifact). `phi` clamps `tau >= 0`.
5. tau-independent drag latent from `h_q` only: `dT_i` (K) = 300 tanh(u) and
   `g_free_i` (km/day^2, small, regularised to 0). *Implemented:*
   `[u, v] = Linear(32, 2)(SiLU(Linear(d, 32)(h_q)))`, `g_free = 0.05 v`.

*Implemented details (Track B):* the self-loop's edge vector is zero in the
**encoded** 32-d space (`W_e`, `W_ev` have no bias), not raw zero features
pushed through the edge encoder, so no real edge can alias the self-loop.
`W_s` and `W_v` carry the bias, `W_t` does not (it would be redundant).
LayerNorm eps 1e-5. At d = 64, 4 heads, F_node = 29, F_edge = 17: **130,603
params** (MLP arm 17,323; the diag arm has the same count -- its correlation
outputs are ignored). The numpy mirror is `backend/app/ml/pigat_nn.py`
(`PigatNet`); `backend/app/ml/pigat.py` wraps it.

The **MLP arm** skips L1-L3 (query encoder -> head). The **diag arm** forces
`C = I`. Size ~100-150k params; the proposal's 300k-800k would be overfit on
~60k pairs, so it is sized to the data.

Export: JSON with feature lists, layer weights (float, 7 sig. digits), the
conformal tables (section 5), metrics, ablations, and **golden parity
vectors** (a small fixed graph with inputs and torch outputs) so the backend
test checks the numpy forward against torch without importing torch.

## 4. Physics loss (`training/physics_loss.py`)

Units: km, days, `n` in rad/day. Linearised relative motion of the *error*
(pred - truth) about the reference orbit, secular (orbit-averaged) form of the
Clohessy-Wiltshire equations with the Schweighart-Sedwick J2 correction
`c = sqrt(1 + s)`, `s = (3 J2 R_E^2 / (8 a^2)) (1 + 3 cos 2i)`:

- R-equation, secular: `R'' - 2 n c S' - (5c^2 - 2) n^2 R = f_R`, with
  `R'' ~ 0`, `f_R ~ 0` for the mean gives the **Keplerian radial-to-along-track
  coupling** `S' = -kappa n R`, `kappa = (5c^2 - 2) / (2c)` (= 3/2 when c = 1).
  `L_kep` penalises `r_kep = d mu_S/d tau + kappa n mu_R`. **`L_J2` is not a
  separate penalty**: J2 enters as `c != 1` in both equations; the "kep-only"
  ablation sets `c = 1`. (Expected effect is ~1e-3 relative; report it.)
- S-equation, secular: `S'' + 2 n c R' = f_S` combined with the above gives
  `S'' = -3 g` for a constant tangential forcing `g`. `L_drag` penalises
  `r_drag = d^2 mu_S/d tau^2 + 3 g_i` where
  `g_i = a_drag_i * (rho(h_mean; T_now + dT_i) / rho(h_mean; T_fit) - 1) + g_free_i`
  computed with a **torch port of `atmosphere.density_kg_m3`** parameterised by
  exospheric temperature (gradients flow into `dT_i`). With `dT = 0` this is the
  space-weather prior. Sign check: density up -> true object decelerates more ->
  truth moves *ahead* -> error (pred - truth) along-track goes negative ->
  `S'' < 0` with `g > 0`. Prior penalties `(dT/150 K)^2`, `(g_free/0.05)^2`.
  *Implemented (Track B):* the exact secular solution of these two equations
  is `S'' = -beta g`, `beta = (5c^2 - 2)/(2 - c^2)`, which is 3 only at
  `c = 1`; the loss uses `beta(c)` so that J2 enters "as c != 1 in both
  equations" consistently (`r_drag = mu_S'' + beta g_i`). Both `kappa` and
  `beta` are verified by RK4 integration of the full linear equations
  (`training/tests/test_physics_loss.py`, residual < 3e-9 relative; with
  an exaggerated `c = 1.1` the `c = 1` coefficients are off by 19% / 71%).
  Real J2 at LEO: `kappa - 3/2` = +2.5e-3 (equatorial, 400 km) .. -1.1e-3
  (98 deg, 800 km), `beta - 3` = +1.2e-2 .. -4.8e-3. `L_drag` is applied to
  every query; with `a_drag = 0` or `drag_valid = 0` it reduces to
  `S'' = -beta g_free`. The density ratio in `g_i` is evaluated at `h_mean`
  clipped to `pigat_features.RHO_ALT_CAP_KM` (1500 km), exactly as the
  `rho_ratio_log` feature is (audit fix: without the clip the top-layer
  extrapolation made a GEO object with any valid drag accel give
  g ~ 6e24 km/day^2 at dT = +300 K).
- Derivatives by autograd w.r.t. tau at **collocation points** (4 per query,
  log-uniform on [0.05, 12] d) -- no labels needed there.
- Residuals are made dimensionless with stop-gradient scales
  (`sigma_S/tau + kappa n sigma_R` for kep, `sigma_S/tau^2` for drag) and
  Huber-ised.
- These constrain the **mean**. TLE radial error at one instant also contains
  short-period / eccentricity-phase terms with zero orbit-average; they belong
  in `Sigma`, not `mu`.

Total: `L = L_NLL + lam_kep L_kep + lam_drag L_drag + priors`, NLL = multivariate
Gaussian NLL of `y` under `(mu(tau), Sigma(tau))`, maneuver-flagged pairs
already excluded (1.2). A Huber-capped Mahalanobis variant is allowed if Gaussian
NLL is unstable on validation; the choice is made on validation and recorded.

## 5. Conformal layer (Mondrian, per orbit regime -- `features.UNCERTAINTY_REGIMES`)

On the calibrate split, for each level in `UNCERTAINTY_LEVELS`
`[0.5, 0.683, 0.954, 0.997]`, per regime with the `_global` fallback and the
`min_calibration_samples` / >= 50 rule of `train_uncertainty.calibrate`:

- **Joint (ellipsoid):** `d_i = sqrt(e^T Sigma^-1 e)`, conformal order statistic
  `q_level`. Calibrated covariance at a level:
  `Sigma_level = Sigma * q_level^2 / chi2_3(level)` (so a Gaussian with that
  covariance has its `level` ellipsoid on the empirical one). Pc anchor =
  `SIGMA_ANCHOR_LEVEL` (0.683) for nominal, 0.5 for `lo`, 0.997 for `hi` --
  the existing band semantics.
- **Marginal (per component):** `|e_k| / sqrt(Sigma_kk)` order statistic -> the
  per-component quantiles the API's `quantile_rsw_km` returns, directly
  comparable with v2's 0.955/0.947/0.947.
- Two residual sets: **corrected** `e = y - mu` (used only when the mean
  correction is applied to positions) and **uncorrected** `e = y` with
  `Sigma' = Sigma + mu mu^T` (used when positions stay pure SGP4, the default).
  Calibrating corrected residuals and then using uncorrected positions would
  understate the error -- the two must never be mixed.
- Floors/caps on sigma as v2 (`sigma_floor_km`, `sigma_cap_km`), applied by
  rescaling `D` so correlation is preserved.
- chi^2_3 quantiles by bisection on its closed-form CDF (no scipy).
  For reference: 0.5 -> 2.365974, 0.683 -> 3.529159, 0.954 -> 8.000566,
  0.997 -> 13.931423 (checked against a 50-digit incomplete-gamma series).
- *Implemented (Track B, `app/ml/pigat_nn.py`):* `conformal_quantile` uses the
  exact expression of `train_uncertainty.conformal_offset`
  (`np.quantile(s, ceil((n+1) level)/n, method="higher")`). With numpy's
  "higher" rule that is the (k+1)-th order statistic, one rank above the
  textbook k-th -- conservative by one rank; kept so v2 and PI-GAT coverages
  are computed identically.

### 5.1 Artifact schema (`backend/ml_artifacts/pigat_model.json`) -- shared by trainer and backend

`pigat_model.export_artifact_json(model, cfg, lists, extra=...)` output plus
these top-level `extra` keys (level keys are the strings `"0.5"`, `"0.683"`,
`"0.954"`, `"0.997"`, as in v2; regime keys are `REGIME_NAMES` plus `"_global"`):

```
"kind": "pigat_conformal", "version": 1, "trained_at": ISO-8601 UTC,
"arm": "A4", "seed": int, "selected_by": "<pre-registered criterion, text>",
"levels": [0.5, 0.683, 0.954, 0.997], "sigma_anchor_level": 0.683,
"sigma_floor_km": [3], "sigma_cap_km": [3],      # copied from the v2 artifact
"maneuver_screening": {...},                      # copied from the v2 artifact
"conformal": {
  "uncorrected": {                                # e = y, Sigma' = Sigma + mu mu^T
    "joint":    {regime: {level: q}},             # Mahalanobis order statistic
    "marginal": {regime: {level: [qR, qS, qW]}},  # |e_k| / sqrt(Sigma'_kk)
    "n":        {regime: int},
    "fallbacks": [regime, ...]                    # regimes that use _global
  },
  "corrected": { same keys }                      # e = y - mu, Sigma
},
"conformal_isolated": { same as "conformal" },    # fitted on cal with ALL
                                                  # edges removed (A7 mode);
                                                  # serving uses it whenever
                                                  # the query has no context
                                                  # (empty DB, replay, old T)
"training": {hyperparameters, lambdas, epochs, early-stop epoch, wall time,
             dataset rows/objects per split, torch version, device},
"validation": {per-arm-seed summary used for selection (no test numbers)}
```

Serving, for a query with network outputs `(mu, Sigma)` and regime `r`:
the set is `uncorrected` unless `pigat_mean_correction` is on;
`S = Sigma'` (uncorrected) or `Sigma` (corrected);
`cov_<end> = clip(S * q_joint[r][L]^2 / chi2_3(L))` for
`(lo, nominal, hi) = (0.5, 0.683, 0.997)`;
the sigma vectors are `sigma_k = sqrt(S_kk) * q_marg[r][L][k] / z(L)`, where
`z(L)` is the z of `features.SIGMA_BAND_ENDS` (0.674489750196 at 0.5, 3.0 at
0.997) and `sigma_anchor_z` = 1.0 at 0.683. So `nominal` is the plain
`sqrt(S_kk) * q`, the same semantics as v2's `sigma_band_rsw_km`, and the
band carries `"spread": True`.
Floors and caps are applied as in §5.

*Implemented (Track T, `training/train_pigat.py`) -- training notes:*
- **Table filling.** Every regime in `REGIME_NAMES` carries every level in
  both `joint` and `marginal`. A (regime, level) whose cal count is below
  `max(min_calibration_samples(level), 50)` holds the `_global` value (the
  per-level rule of `train_uncertainty.calibrate`), and `fallbacks` lists
  the regimes that fell back at *every* level (count < 50, or absent), i.e.
  whose whole entry is `_global`. Serving and the trainer's validation
  metrics pick the entry with one shared function,
  `pigat_nn.conformal_table_regime` (listed or missing regime -> `_global`,
  else the regime's own entry, which already holds `_global` at the levels
  it fell back at). The exact (regime, level) pairs follow from
  `n[regime]` and `min_calibration_samples`. On the real cal split
  (n = 11,939: leo_low 6,323 / leo_mid 3,784 / leo_high 1,270 / meo 86 /
  geo 476) only `meo` falls back, and only at 0.997 (86 < 333); `fallbacks`
  is `[]`. *Corrected after the training audit:* `fallbacks` was first the
  union over levels (`["meo"]`), so serving used `_global` for meo at every
  level while the val metrics used meo's own 0.5 / 0.683 / 0.954 values --
  the earlier claim that the two were consistent was wrong (see 6.1, Audit
  corrections).
- **Conformal inputs.** The torch head runs in float32 on the GPU (eval mode,
  no neighbour dropout); its raw 9-vector is cast to float64 and pushed
  through `pigat_nn.covariance_from_raw`, so `Sigma`, `mu` and the scores are
  the serving code's own float64 construction. No floor / cap is applied
  when fitting or when computing validation metrics.
- **`conformal_isolated`** is fitted on cal with the query edges *and* the
  context removed (an isolated query's `h_q` cannot depend on the context,
  so this is the same forward, cheaper).
- **Step = one snapshot's fit queries, or a chunk of <= 512 of them**
  (random partition per epoch, context re-encoded per chunk), weighted by
  rows / mean rows per step, physics terms included. With one optimiser step
  per whole snapshot, three snapshots (10,041 / 7,668 / 4,519 fit rows of
  30,721) would carry most of each epoch's update. This keeps "one snapshot
  per step" (a step never mixes snapshots).
- **No drag mask.** `L_drag` is applied to every query as `physics_terms`
  does (with `drag_valid = 0` it is `mu_S'' = -beta g_free`).
- **Early stopping** on the val mean of the *training* likelihood (plain or
  Huber, NLL only, no physics). `training.best_val_objective` is that value.
- **GPU nondeterminism.** `index_add` / `scatter_reduce` on CUDA use atomics,
  so a rerun of the same seed is close but not bit-identical.
- **Per-run artifacts** (`data/training/pigat_runs/<arm>_s<seed>.json`,
  gitignored) carry this schema plus `run` (spec, epoch history, golden
  check); their `validation` holds the full val metrics (`catalog_graph`,
  `isolated`, `selection`). The production file keeps exactly the 5.1
  top-level keys; its `validation` is `{candidates, why, selected, note}`.

## 6. Evaluation (pre-registered)

Arms (3 seeds each for neural arms; mean +- std):
A0 SGP4 (mu = 0; RMSE row only) | A1 v2 quantile + conformal (existing artifact;
its sigmas as a diagonal Sigma for the volume comparison, with the same
Mahalanobis conformal on the calibrate split) | A2 MLP + physics (no graph) |
A3 GAT, no physics | **A4 PI-GAT (shell edges + physics) -- the pre-registered
production arm** | A5 PI-GAT diagonal | A6 PI-GAT + conjunction edges |
A7 = A4 evaluated with all edges removed (isolated / replay mode).

Metrics on the identical test split: per-component marginal coverage at each
level and by regime and by type (PAY vs DEB, the control group); joint
ellipsoid coverage; sharpness = median ellipsoid volume at 0.954 and median
per-component 0.954 quantile; NLL at the anchor covariance; mean-correction RMSE
vs SGP4; learned correlation by regime; `dT` distribution DEB vs PAY.
Downstream: FLOCK 4G-15 (62678) vs STARLINK (57077) combined along-track sigma vs
the 39.37 km displacement and 63.4 km v2 combined sigma, and whether the
planner certifies; Iridium 33 / Cosmos 2251 replay Pc series v2 vs PI-GAT
(isolated mode: no 2009 catalog, no 2009 space weather in the DB -- defaults,
flagged); cross-object residual correlation for co-shell vs crossing pairs
(tests the proposal's claim that C1 and C2 are correlated).

The production artifact is A4 (best validation seed), chosen before the test
split is read. Whether PI-GAT becomes the default model is the user's call;
it ships opt-in.

### 6.1 Pre-registered training protocol (Track T, `training/train_pigat.py`)

Written into this file **before** the hyperparameter sweep and the seed runs
were started; the numbers they produce are in `data/training/pigat_runs/summary.json`
and in the measured notes appended below this subsection.

- **Data use.** Gradients only from `keep & fit` rows; early stopping and
  every hyperparameter / seed choice on `val`; conformal tables fitted on
  `cal`. The trainer never moves a `test` row to the device, never forwards
  one and computes no metric on one (`assert_not_test`, plus an end-of-run
  check that no touched row is a test row). Phase 3 reads test once per arm.
- **Selection criterion (sweep and A4 seed alike).** For each candidate:
  forward `cal` and `val` (eval mode, catalog-graph mode), fit the Mondrian
  joint conformal tables of section 5 on `cal`, apply them to `val`.
  Eligible = val joint coverage of the **uncorrected** set at 0.954 in
  `[0.934, 0.974]`. Among eligible candidates the winner has the lowest val
  **median log det of the uncorrected 0.954 calibrated covariance**
  `log det(Sigma' q_r(0.954)^2 / chi2_3(0.954))` (no floor / cap). If no
  candidate is eligible, or two tie (|difference| < 1e-6), the lower val mean
  plain Gaussian NLL (raw `mu`, `Sigma`) decides.
- **Sweep.** A4, seed 0, a 2 x 2 x 2 factorial: `lr` in {1e-3, 3e-3} x
  `lam_kep = lam_drag` in {0.1, 1.0} x likelihood in {plain Gaussian NLL,
  Huber-capped Mahalanobis NLL with delta = 3.0}; max 30 epochs, patience 6.
  The winning config is then used unchanged by every neural arm: A2 forces
  `use_graph=False`, A3 forces `lam_kep = lam_drag = 0`, A5 forces
  `diag=True`, A6 adds the conjunction edges; A7 is each A4 seed evaluated
  with all query edges removed, with its own conformal tables fitted on
  `cal` in that mode (`conformal_isolated`).
- **Seeds.** 0, 1, 2 for each of A2..A6; max 80 epochs, early-stop patience
  10 on the val objective (the training likelihood -- plain or Huber as
  chosen -- mean over val rows, NLL only, no physics terms); the best-val
  epoch's weights are kept.
- **Fixed, not swept:** AdamW (weight decay 1e-4), 1-epoch linear warm-up,
  ReduceLROnPlateau (factor 0.5, patience 4) on the val objective, gradient
  norm clip 5.0, neighbour dropout 0.15 (contract 3), 4 collocation points
  per query (contract 4), `use_j2=True`, `mu_scale_km` = fit-split robust
  scale `1.4826 median|y|`, `log_sigma_bias` = its log.
- **Audit corrections (after the training runs; the bullets above are
  unchanged).** Three audits (leakage, conformal, physics) re-derived the
  splits, the tables and the val numbers. They found no leakage, and the
  selection was not changed (sweep winner `sweep_c3`, production `A4_s1`).
  No run was retrained. What changed, and what is only reported:
  - *Fixed: the test guards were weaker than the "Data use" bullet says.*
    The cache check compared the masks with themselves (test is defined as
    the complement of fit|cal, so it could not fail), and `touched` was not
    checkpointed, so the end-of-run check of a resumed run (A5_s0 after
    epoch 48, A6_s2 after epoch 47) skipped the epochs before the resume.
    Now `touched` is saved in the checkpoint (an older checkpoint counts
    every cached row as touched), and `main` derives the test *objects*
    independently from `error_dataset.csv` (`independent_test_norads`: v2's
    split, test taken positively). It refuses to start if the masks
    disagree, and `build_cache` refuses a cache that shares an object with
    that set. On the real data this gives 3,552 test objects, identical to
    the masks, and a 48,002-row cache with no test object. The audit had
    already checked the two resumed runs independently: their cache was
    exactly fit|val|cal, with 0 test rows. `--device` now defaults to
    `cuda:0` and exits if CUDA is unavailable; before, it fell back to CPU
    silently. Every recorded run used the RTX 3050 Ti.
  - *Fixed: served meo calibration differed from the measured one.*
    `fallbacks` was the union over levels (`["meo"]`), so serving used
    `_global` for meo at every level, while the val metrics used meo's own
    0.5 / 0.683 / 0.954 quantiles. Now `fallbacks` lists only regimes on
    `_global` at every level (`[]` on the real cal split), and serving and
    `split_metrics` share `pigat_nn.conformal_table_regime`. Regenerated:
    the `fallbacks` lists only, in all 23 run JSONs (92 blocks, `["meo"]` ->
    `[]`), checked so that every (regime, level) below its count threshold
    already holds the `_global` value. Then `select` was re-run. summary.json
    is identical except for `generated_at`, and pigat_model.json differs
    only in its 4 `fallbacks` lists. The stored val numbers already
    described the corrected serving: an A4 re-forward on cuda:0 under the
    shared rule reproduces them, e.g. A4_s1 graph coverage@0.954 0.958068
    and median log det 0.784404 (stored 0.784405). Effect on meo, A4_s1,
    uncorrected joint coverage at 0.954: cal (86 rows, 16 objects) 0.965
    own vs 0.884 `_global`; val (68 rows, 6 objects) 0.985 vs 0.971. These
    are small, clustered samples.
  - *Reported, not changed:*
    - **lo wider than nominal.** On the production tables, 6 of 24 served
      tables have a `lo` joint covariance wider than `nominal` (the
      uncorrected leo_low / leo_high / _global tables, graph and isolated,
      i.e. the default serving tables), and 15 of 24 have a marginal `lo`
      sigma above nominal on at least one component (see 7.1; corrected
      after review, which found the 15 was the marginal count).
    - **Mean val NLL is a tail statistic.** For A4 seeds 0/1/2, the 10
      worst of 5,342 val rows carry 0.58 / 0.74 / 0.63 of the summed NLL.
      Medians are 3.45 / 3.37 / 3.53, and means without the top 1% are
      3.03 / 2.93 / 3.04. Report `nll_median` or a trimmed mean, and do not
      rank arms on mean NLL. The NLL tie-break was not triggered.
    - **The sweep's sharpness did not replicate.** The sweep cell's 0.304
      log det (c3: one nondeterministic GPU run, truncated, best epoch
      29/30) did not replicate. The same config and seed run to early stop
      (A4_s0) gives 0.845, and the A4 arm is 0.825 +- 0.035. Quote the arm.
    - **Coverage by context size is not controlled** (Mondrian by regime
      only). A4_s1 val at 0.954, with object-bootstrap 95% intervals:
      - lt1k: 0.933 [0.900, 0.960], n 1,267, 101 objects. Not
        distinguishable from 0.954 once rows are clustered by object.
      - 1k_10k: 0.970 [0.962, 0.977]. Overcovers.
      - ge10k: 0.958 [0.948, 0.968].

      Re-check on test in phase 3.
    - **Object split over shared days** (leakage audit, not re-measured
      here). Query weather identifies the snapshot (99 distinct tuples over
      100 snapshots), so PI-GAT can learn day-level error levels from fit
      objects. v2's inputs cannot. The audit measured a small same-day
      effect (R^2 0.013 of val row variance) that it could not separate
      from causal weather signal. State this as a limitation next to the
      PI-GAT vs v2 comparison. A time-blocked supplemental run is the
      user's call.
    - **Physics is a negative result on val** (physics audit; arm means
      +- std over 3 seeds, from summary.json):
      - A3 (no physics) vs A4: median log det 0.806 +- 0.027 vs
        0.825 +- 0.035; `nll_median` 3.277 +- 0.051 vs 3.448 +- 0.080;
        radial corrected RMSE 11.935 +- 0.040 vs 12.028 +- 0.024 km
        (SGP4 12.186).
      - Physics does lower its own residuals: median |r_kep| 0.349 vs
        0.170, |r_drag| 0.186 vs 0.075.

      The audit's further points were not re-measured here: dT mostly
      cancels the forcing (max |dT| 77 K), and the Keplerian coupling does
      not fit these labels.

### 6.2 Test benchmark and explorer payload (`training/eval_pigat.py`, `backend/ml_artifacts/pigat_report.json`)

The phase-3 evaluation of section 6, run once on `test` after everything in
6.1 was frozen. Outputs: `data/training/pigat_runs/eval.json` (everything),
`eval.txt` (the readable tables), and the compact explorer payload below.
Measured results belong in the report, not in this contract.

*Protocol as implemented:*
- **Guards.** The sha256 of `pigat_model.json`, every `*_s*.json` and
  `sweep_c*.json` run file, `summary.json` and `uncertainty_model.json` is
  recorded before any test row is read and re-checked after the benchmark,
  after the downstream stage and at the end; a change aborts the run. One
  process reads the split once: one device cache of test queries, one read of
  `error_dataset.csv`. The split is re-derived from the CSV (v2's recipe, test
  taken positively) and must equal the graph masks row for row. `--split val`
  is a dry run that writes only to `--out-dir`.
- **Forwards.** Every arm in torch on `cuda:0` (float32, raw head cast to
  float64 and pushed through `pigat_nn.covariance_from_raw`), from the run
  JSONs' rounded (served) weights. Each loaded model is checked against its
  golden vectors, and its `cal` forward must reproduce its stored conformal
  tables. The production arm is also scored through the numpy `PigatNet`
  (serving parity on test).
- **A1 (v2).** Marginal: v2's own per-level quantiles from the artifact's
  coefficients and offsets, on `train_uncertainty.load_dataset` features; the
  artifact's stored test metrics are recomputed (`reproduction`). Joint /
  volume: `Sigma = diag(q_0.683^2)` (v2's nominal sigma, no floor/cap),
  `mu = 0`, with the Mondrian joint and marginal conformal of section 5 fitted
  on `cal`; the same metric code as the network arms.
- **Metrics** use the cal-fitted tables through
  `pigat_nn.conformal_table_regime`, with no floor / cap (a floor/cap row is
  reported for production). The log det is that of the calibrated
  covariance, `logdet(S) + 3 log(q^2 / chi2_3(L))`. The volume ratio vs A1 is
  the per-row median of `exp((ld_arm - ld_A1)/2)`. NLL is reported as its
  mean, median and 1%-trimmed mean (6.1 audit).
- **Bootstrap.** Test objects (NORAD ids) are resampled with replacement,
  2000 reps, `default_rng(20261130)`. The CIs are percentile 2.5 / 97.5.
  Coverage is the weighted mean, the median log det the weighted median. An
  arm's statistic is the mean over its three seeds within each replicate, so
  its CI carries object sampling only (seed std is reported separately).
  *Post-review (2026-12-02):* this design under-states uncertainty. Residuals
  of different objects on one snapshot day are correlated and ~70% of test
  rows sit on three days, so a snapshot-day or two-way cluster bootstrap was
  needed. `eval.json` keeps no per-row test outputs, and re-running the test
  forward is forbidden, so the substitute is `training/review_checks.py`:
  object / snapshot / two-way bootstraps on **val** (v2 in-sample there),
  plus a same-time control for the cross-object correlation on **cal**. Its
  output `review_checks.json` is committed; docs/pigat.md 6.0 reads it. A
  future benchmark should store per-row test outputs (or bootstrap two-way
  in the single pass) and pre-register a row-stable sharpness statistic
  such as the median paired log-det difference.
- **Cross-object correlation.** Pairs of evaluated rows in one snapshot, of
  different objects:
  - `co_shell`: one row's object is a shell-kNN source of the other's query
    node.
  - `conjunction`: the same, through a conjunction edge.
  - `random_same_snapshot` and `random_same_snapshot_regime`: random pairs,
    5x the co-shell count in each snapshot.

  The residual is normalised per component by `sqrt(diag(Sigma + mu mu^T))`
  of A4_s1 (also: corrected by `sqrt(diag(Sigma))`, and by v2's nominal
  sigma). The statistics are the Pearson and rank (uniform-score) correlation
  of the symmetrised pair sample and the sign agreement. Snapshot days are
  the bootstrap clusters (1000 reps). Results are given for test, cal and
  test+cal, and again for pairs whose reference epochs lie within 0.5 d.
- **Downstream** (no test rows):
  - FLOCK 4G-15 / STARLINK planner runs under v2 and PI-GAT, with the
    campaign code unmodified. Runs: (a) an empty scratch DB plus the seeded
    event, which are the backend test's conditions; (b) a scratch copy of
    `data/ocw.sqlite3`, with the catalog context and real weather; (c) the
    same copy with `pigat_context` off.
  - Combined along-track sigma at the refined TCA, computed three ways: the
    planner's `hypot(sigma_S_a, sigma_S_b)`, the joint `cov_nominal` S
    diagonal, and the combined TEME covariance projected on the asset's
    along-track axis.
  - Iridium 33 / Cosmos 2251: the replay loop runs in memory, on the
    committed flat files and a DB copy. No replay table is written.

*`pigat_report.json` schema* (version 1, compact JSON, < 300 KB; R/S/W lists are
`[R, S, W]`; CIs are `{point, lo, hi}`; levels are the strings of 5.1):

```
"kind": "pigat_eval_report", "version": 1,
"provenance": {arm, seed, selected_by, production_sha256, v2_sha256,
               run_sha256: {run name: sha256}, eval_date, split, rows, objects,
               script, protocol, limitations: [text]},
"levels": [0.5, 0.683, 0.954, 0.997],
"arms": [                                   # A0, A1, A2..A6, A7 in that order
  {arm, desc, n_seeds,
   rmse_km: [3]                             # A0 only
   metrics: {flattened key: {mean, std}},   # A1..A7; keys below
   volume_ratio_vs_A1: {mean, std}, note?}],
   # metric keys: uncorrected.joint_coverage.<L>, uncorrected.marginal_coverage.<L>.<R|S|W>,
   # uncorrected.median_logdet.0.954, uncorrected.median_halfwidth_km.0.954.<R|S|W>,
   # uncorrected.nll_anchor.median, uncorrected.nll_anchor.trimmed_mean_1pct,
   # corrected.joint_coverage.0.954, corrected.median_logdet.0.954,
   # mean_correction.rmse_corrected_km.<R|S|W>   (A1: marginal = v2's own quantiles)
"reliability": {grid: [24 nominal levels],
                v2: {marginal: {R,S,W: [24]}, joint_diag: [24]},
                pigat: {seed, marginal: {R,S,W: [24]}, joint: [24], joint_raw: [24],
                        joint_isolated: [24]}},          # empirical coverage on test
"coverage_by_group": {by_regime | by_type | by_bucket: {group:
    {n, n_objects, pigat_joint_0954: CI, pigat_isolated_joint_0954: CI,
     v2_diag_joint_0954: CI, pigat_marginal_0954: [3], v2_marginal_0954: [3],
     pigat_median_logdet_0954}}},                        # pigat = production seed
"correlation_by_regime": {regime | "_global": {RS, RW, SW, n}},   # median C, production
"bootstrap": {reps, cluster, differences: {"A4-A1" | "A4-A3" | "A4-A2" | "A4-A6" |
    "A4-A5" | "A4-A7" | "A4_s1-A1": {joint_coverage_0954: CI+, median_logdet_0954: CI+}}},
    # CI+ = CI plus boot_mean, boot_sd, reps, frac_gt_0
"cross_correlation": {normalisation, statistic, split,
    components: {R|S|W: {co_shell | conjunction | random_same_snapshot |
        random_same_snapshot_regime: {n, rank: CI, pearson: CI},
        co_shell_minus_<random kind>_<rank|pearson>: CI}}},
"flock": {event: {asset, secondary, tca, plan_now, readme_displacement_km,
                  readme_v2_combined_sigma_km},
          runs: {run key: {context_mode, sigma_S_asset_km, sigma_S_object_km,
                 combined_alongtrack_marginal_km, combined_alongtrack_joint_cov_km,
                 combined_projected_km, pc, planner_status, planner_displacement_km,
                 planner_sigma_alongtrack_combined_km, failing_test}},
          backend_test_skip: [pytest lines]},
"replay": {scenario, quantile | pigat: {n_points, peak_pc, peak_at, context_modes,
           weather_defaulted_all, series: [[as_of, pc, miss_km]]}, paired},
"examples": [{label, level: 0.683, frame: "RSW", units: "km^2",
              pigat_cov: 3x3, pigat_corr: 3x3, v2_cov_diag: 3x3, source | rule, y_km?}]
```

## 7. Integration (backend)

- `config.py`: `uncertainty_model: str = "quantile"` (`"quantile" | "pigat"`),
  `pigat_mean_correction: bool = False`, `pigat_context: bool = True`.
- `UncertaintyModel()` with no artifact argument dispatches to
  `PigatUncertaintyModel` when `uncertainty_model == "pigat"` and the artifact
  exists (else v2, with the reason in provenance). Screening, replay and the
  campaign pick it up without source changes.
- `PigatUncertaintyModel`: same interface (`sigma_for_tle`,
  `sigma_band_for_tle`, `provenance`, `growth_curve`, `quantile_rsw_km` /
  `sigma_rsw_km` where meaningful). `sigma_band_for_tle` returns the usual
  sigma vectors (from the **uncorrected** set -- safe for the campaign, whose
  decorator rebuilds the dict from the vectors only) plus `cov_lo`,
  `cov_nominal`, `cov_hi` (3x3 RSW) and, only when the mean correction is on,
  `mean_rsw_km`.
- Catalog context: built lazily per snapshot day from the DB with the same
  `pigat_features` code (`catalog_nodes` + `snapshot_weather` +
  `build_context`, then `query_nodes` + `link_queries`; `T =
  snapshot_day(query epoch)`), cached in-process; empty DB / old epochs ->
  isolated mode, flagged in provenance (as are `WeatherTerms.carried_days` /
  `defaulted`). Measured cost of the context at a full-catalog `T`: about 8 s
  (18.6k nodes), so the cache matters.
- `pc.py`: `covariance_teme` accepts a (3,) sigma vector or a (3,3) RSW
  covariance; `pc_band` prefers `cov_*` when present (per object) and shifts
  positions by `-M mu` when `mean_rsw_km` is present. `_chan_pc` and `pc_2d`
  untouched at the time (both fixed 2026-12-02; see the `pc_2d` item below).
- Campaign: at the time it saw PI-GAT's marginal sigmas (diagonal) because its
  decorator rebuilt bands from vectors. Since 2026-12-02 the decorator passes
  the whole band through (`cov_*` with the campaign sigma added to the asset's
  S-S variance, and `mean_rsw_km`), so planner Pc equals screening Pc.
- Tests (`backend/tests/test_pigat.py`, numpy only): golden-vector parity,
  PD/symmetry, band ordering, dispatch, isolated mode, `pc_band` full vs diag
  equivalence when C = I, causality of `pigat_features` on a synthetic DB.

### 7.1 As implemented (Track I; `app/ml/pigat.py`, `app/ml/uncertainty.py`, `app/astro/pc.py`)

Pinned-down choices and deviations:

- **Dispatch** is `UncertaintyModel.__new__`: with no artifact argument and
  `uncertainty_model == "pigat"` it returns `PigatUncertaintyModel(art)` if
  `artifacts.load_pigat_artifact()` (lru-cached, `None` when the file is
  absent) loads *and validates*; otherwise a v2 instance whose provenance has
  `model_dispatch = {requested, served: "quantile", fallback_reason}`. An
  unknown setting value also serves v2 with a reason. With `"quantile"` the
  object and its provenance are exactly the old ones (no extra key).
  `PigatUncertaintyModel` is **not a subclass** (composition: it holds a v2
  model for the scalar methods), so `isinstance(m, UncertaintyModel)` is False;
  the call sites only use it as a type hint. `quantile_model()` is the
  explicit v2 constructor.
- **Validation (refusal):** serving requires both `conformal` and
  `conformal_isolated`, each with `uncorrected` and `corrected`, each with
  `joint` and `marginal` `_global` entries at 0.5 / 0.683 (the anchor) /
  0.997. An artifact without them is a network, not a calibrated model, and is
  refused (v2 served, reason given). `sigma_floor_km` / `sigma_cap_km` fall
  back to the v2 artifact's values if absent (5.1 says they are copies).
- **Isolated vs graph tables:** `conformal_isolated` is used only when no
  context was built for `T` (`pigat_context` off, nothing in `[T - 10 d, T)`,
  DB unavailable, or any exception while building it -- logged, never fatal).
  A query whose context *was* built but that has zero shell neighbours stays
  on the graph tables: the graph calibration set contains such queries with
  their natural neighbour count. An MLP-arm artifact (`use_graph` false)
  reports mode `mlp_no_graph` and uses `conformal`. Weather is still read
  from the DB in isolated mode (query node features need it) and falls back to
  flagged reference conditions only when the DB itself is unreadable.
- **Provenance per query:** `provenance` is an argument-less property, so the
  per-query facts are carried as `context_mode` (`catalog_graph` /
  `isolated` / `mixed` over the most recent queries) and
  `context.recent_queries` (the last two: screening asks asset then object, so
  an event's stored provenance is `[asset, object]`), each with
  `snapshot_day`, `calibration_table`, `n_neighbours`, `weather_day`,
  `weather_carried_days`, `weather_defaulted`, `isolated_reason`. The band
  dict also carries `model: "pigat"` and `context_mode` (ignored by
  `pc_band`, dropped by the campaign decorator).
- **Band:** exactly the 5.1 formulas; `S` and every `cov_*` are symmetrised
  (`(A + A^T)/2`). The lo <= nominal <= hi ordering is **not enforced** (as in
  v2; `pc_band` takes min/max anyway); the test checks it on heavy-tailed
  synthetic tables, in both vector and Loewner order. *Measured on the
  production artifact (training audit): it does not hold for lo vs nominal.*
  15 of the 24 served (block, set, regime) tables give a wider `lo` than
  `nominal` (joint factor q(0.5)^2/chi2_3(0.5) > q(0.683)^2/chi2_3(0.683), or
  a marginal q(0.5)/0.6745 > q(0.683)), including the default
  `conformal.uncorrected` `_global` (joint 0.945 vs 0.891) and `leo_low`
  (0.976 vs 0.874): the residual core is lighter than Gaussian while the
  tail is heavier. The Pc band is still right (min/max of the three Pc
  values); a consumer must not read `band["lo"]` / `cov_lo` as the narrower
  end. Whether to order the ends is a serving decision, not made here.
- **Scalar methods** (`quantile_rsw_km`, `sigma_rsw_km`, `sigma_band_rsw_km`)
  delegate to v2 and say so in `provenance["scalar_methods"]`; PI-GAT's own
  per-TLE marginal quantile is `quantile_for_tle(tle, at, level)`. The
  `/uncertainty/model` route (scalar-input curves) uses `quantile_model()`
  explicitly and adds `active_model` (the serving model's provenance) and
  `curves_model: "quantile"`. `diagnostics_for_tle(tle, at)` returns mu,
  Sigma, corr, sigma, dT, g_free, tau, snapshot day, mode/reason, neighbour
  NORAD ids, weather and the calibrated band (JSON-serialisable) for the
  phase-3 explorer route.
- **Explorer route** `GET /api/uncertainty/pigat` (`app/api/routes.py`;
  tests `tests/test_pigat_route.py`): `{available, reason, active_model`
  (the setting)`, served_model, fallback_reason, default_model: "quantile",
  enable, provenance, artifact_sha256, report_matches_artifact, report,
  report_reason}`; `report` is `pigat_report.json` (6.2) as stored, never
  recomputed. `?norad=<id>[&age_days=<0..30>]` instantiates
  `PigatUncertaintyModel` explicitly (works with `quantile` active) and
  returns `diagnostics_for_tle` for that object's `tle_current` TLE at now
  (or epoch + age_days), v2's band for the same TLE, `trained_age_days`
  `[0.05, 12]` and `out_of_trained_range`; 503 JSON when the artifact is
  absent / unusable, 404 when there is no current TLE. NaN / inf -> null.
  Frontend: `frontend/src/views/PigatExplorer.tsx` (section of the
  Uncertainty-Model Explorer) and `components/RswEllipse.tsx`.
- **Caching** (module level, shared by every instance; one RLock): the PigatNet
  per artifact; per `(net, db_path, T, context on/off)` the context graph and
  its **L1-L2 embeddings** `h_c` (LRU, at most 32 snapshot days *and* 300k
  context nodes in total -- see the audit note below); per snapshot, each
  query TLE's `h_q` (keyed by TLE text, 50k per day) and the SATCAT type map.
  A repeated query costs only the head. A snapshot built within 2 days after
  its `T` is rebuilt after 6 h (an ingest can still add epochs just before
  `T`); one built later is final; one that failed (DB error, build exception)
  is served isolated and retried after 5 min.
  `pigat.clear_caches()`; `artifacts.reload_artifacts()` calls it.
- **Code changes outside pigat.py** (both behaviour-preserving):
  `PigatNet.encode_context` (encoders + L1 + L2) / `encode_queries`
  (L3 from a cached `h_c`), with `encode` now their composition (golden
  vectors unchanged); `pigat_features.query_nodes(..., types=None)` accepts a
  pre-loaded `{norad: type}` map (reading the 70,122-row objects table cost
  ~52 ms per call). Serving passes L3 only the `h_c` rows the query's edges
  use (re-indexed): the same per-edge arithmetic, tested equal to 1e-13.
- **pc.py:** `covariance_teme` takes `(3,)` (the original expression, bit for
  bit) or `(3,3)` (`M C M^T`, symmetrised). `pc_band` picks `cov_<end>` per
  object when present, and with `mean_rsw_km` uses position `r - M mu`, `M`
  = `rsw_matrix` at the *predicted* state (also used for the covariance
  frame). Bands without those keys pass `r` through untouched, and 400 random
  geometries give dict-equal output to a copy of the old `pc_band`.
  *Finding:* below ~1e-15 the (frozen) Chan series is at its rounding floor --
  a 1-ulp change of the plane covariance moved a 1e-21 Pc by 0.2-4% and one
  1e-109 vs 5e-21 -- so the full-vs-diagonal equivalence is asserted to
  `rel 1e-9, abs 1e-15`.
- **Replay** under PI-GAT: every 2009 query is isolated with defaulted
  weather, and since `replay_tles` is never read, its queries have
  `has_prev = 0` (rates zero) -- out of distribution in those features for a
  real 2009 TLE that had a predecessor. Tested to run end to end.
- **Measured (CPU, untrained full-size smoke artifact + synthetic conformal
  block, copy of `data/ocw.sqlite3`, snapshot 2026-07-24):** cold first query
  8.2 / 10.0 / 9.9 s over three runs (context 7.0-8.5 s for 18,374 nodes /
  145,288 edges + L1-L2 forward 1.1-1.6 s); a new TLE on a cached context
  3.1 ms (75 ms before the type-map cache, 13.9 ms before the L3 row subset);
  a cached TLE at a new time 0.33-0.51 ms; `growth_curve` (60 ages) 15-18 ms;
  isolated first query 60-68 ms (type map), then 1.1-1.3 ms. Serving vs the
  stored training snapshots through the same network: 2026-07-24 (150
  queries), 05-27 (31) and 04-17 (isolated, 150): neighbour counts identical,
  worst relative difference mu 2.4e-15, Sigma 3.0e-13.
- *Audit (adversarial review of Track I) -- fixes and findings:*
  - **Context cache thrashed.** Screening asks for `T` = the epoch day of
    each event's TLEs, and it keeps catalog TLEs up to 30 days old. So one run
    touches many snapshot days in no particular order. A real screening of the
    DB copy under PI-GAT (frozen clock 2026-07-27, 2240 events) built 22
    contexts for 15 distinct days with the 8-day LRU: 261 s of builds, 355 s
    wall against 63 s for v2. The fix bounds the LRU at 32 days and 300k
    context nodes. One full-catalog day measured ~33 MB retained (peak 475 MB
    while building), so 300k nodes is about 0.55 GB at most. After the fix
    the same run made 15 builds (143 s) and took 220 s wall. That is still
    3.5x v2's cost. In a steady state where every day is full-catalog, a run
    pays about 10-20 s per distinct epoch day (up to ~31 days). This is a
    known cost, not fixed here: `screening.py` is frozen, so it cannot group
    events by day.
  - **Expiry was keyed on wall-clock now, not build time.** A context built
    at `T + 0.1 d` and next requested at `T + 2.5 d` was kept for good. Now
    the rule depends on when the context was built (above).
  - **A failed context build was cached for good.** For an old `T`, a
    transient `database is locked` error left that day isolated until
    eviction or restart. Now it is retried after `FAILED_SNAPSHOT_RETRY_S`
    (300 s).
  - **Validation checked only `_global`.** A regime table missing a level
    passed `validate_artifact`, then raised `KeyError` inside screening for
    a TLE in that regime. This was reproduced. Now every non-fallback
    regime entry must have the served levels, with a positive finite
    scalar (joint) or 3-vector (marginal).
  - Verified, no change needed:
    - v2 bands through the new `pc_band` / `covariance_teme` are bit-identical
      to the HEAD copy over 2000 random geometries (1590 with spread) and
      4000 covariances.
    - The mean-shift sign matches the label convention
      `y = M_ref^T (r_pred - r_ref)`. On 6108 real pairs, with `mu = y`,
      `r_pred - M_pred mu` lands on `r_ref` to within 3.3x `|y|/|r|`
      relative (the second-order frame difference).
    - Real-DB causality on 2026-07-17, 05-10 (carried weather), 07-15 and
      07-25: every context epoch is `< T` and within 10 d, every
      predecessor is older, and the weather day is `< T`. Serving
      `ctx_x` / `ctx_ei` / `ctx_ea` / norad / epoch equal the stored npz
      snapshot exactly. `q_x` and neighbour sets also match exactly for 176
      sampled queries.
    - 12-thread parallel serving equals serial serving (0.0 difference).
    - The `/api/uncertainty/model`, `/api/objects/{id}` and `/api/status`
      routes return 200 through TestClient under PI-GAT, and the curves are
      identical to quantile mode.
  - Not fixed (frozen `screening.py`): with the mean correction on, an
    event's `miss_km` comes from the shifted positions, but its stored
    `asset_r_teme` / `rel_r_rsw_km` geometry is unshifted.
  - *Integration run (production artifact A4_s1, CPU, copies of
    `data/ocw.sqlite3`).* No integration bug found and no code changed.
    - **Bands, 60 latest real TLEs** (8 per LEO regime x PAY/DEB, 6 meo PAY,
      6 geo PAY; the DB has no meo/geo DEB), at ages 0.5 / 1 / 3 d, 180
      bands. Every band is finite and every `cov_*` is exactly symmetric and
      PD. `nominal <= hi` holds in vector order 180/180 and in Loewner order
      178/180. `lo <= nominal` holds 18/180 (vector) and 82/180 (Loewner),
      the finding above. v2 itself orders lo <= nominal only 65/180.
      PI-GAT / v2 nominal sigma ratio, median [IQR], for R / S / W:
      - all: 1.19 [0.72, 1.77] / 1.08 [0.55, 2.42] / 1.06 [0.72, 2.15]
      - leo_low: 0.52 / 0.78 / 0.72
      - leo_mid: 1.24 / 1.30 / 1.08
      - leo_high: 1.42 / 1.49 / 1.57
      - meo: 1.04 / 1.63 / 5.09
      - geo: 1.29 / 0.77 / 0.14

      At the hi end PI-GAT is much narrower: all-regime ratio 0.29 / 0.19 /
      0.62. Median `cov_nominal` correlations RS / RW / SW are -0.10 / -0.12
      / 0.02, max |rho| 0.91. DEB RW has median -0.56. All 180 bands are
      `catalog_graph`, 3 of them with 0 neighbours.
    - **Screening, FLOCK 4G-15 only, clock frozen at 2026-07-27 12:00 UTC.**
      Both models give 1,078 identical events (same miss distances).
      - Wall time: PI-GAT cold 53.2 s (4 snapshot builds, 29.5 s), warm
        16.8 s; v2 17.7 s. Warm Pc values are identical to cold.
      - Every PI-GAT band carries `cov_*`, and stored provenance is
        `pigat` / `pigat_conformal` / `catalog_graph` with
        `recent_queries = [asset, object]`.
      - Count with Pc >= 1e-4: 44 under PI-GAT, 1 under v2.
      - Under full uvicorn on :8010, the status, uncertainty/model,
        objects, pipeline/run (screen), conjunctions (list, detail,
        encounter, campaign), campaigns, anomalies, spaceweather, orbits
        and replay/scenarios routes all return 200 with strict JSON (no
        NaN). The log has no errors.
    - **Fixed 2026-12-02 (was: not fixed) -- `pc_2d` near-deterministic
      branch, hit at alert level.** The branch now integrates the disk
      directly (adaptive Gauss-Kronrod, mirrored in fsw); docs/pigat.md 6.12
      has the method, validation and the re-measured effect. The original
      finding follows. When `v = Mahalanobis^2 > 1000` but `u <= 1000`,
      `pc_2d` uses `Phi((R - d) / sigma_r)`, with
      `sigma_r = sqrt(mu_hat^T C_p mu_hat)`. That is a half-plane, valid
      only when the uncertainty is small next to the disk. For a thin,
      tilted plane ellipse (minor sigma 0.3-0.6 km, major 27-46 km), the
      miss is many sigma out along the minor axis but sigma_r is about
      20 km. The branch then returns Pc ~ 0.15 at a 20 km miss, where
      direct log-space integration of the same Gaussian over the disk gives
      1e-218 to 1e-242.
      - All 44 PI-GAT nominal Pc >= 1e-4 events are this artifact (155 of
        1,078 nominal evaluations take the branch). Direct integration has
        0 events >= 1e-4 for either model: max pc_hi is 5.6e-5 PI-GAT,
        2.0e-5 v2.
      - The bug predates PI-GAT and also inflates v2: 1 false nominal alert
        and 26 false band-`pc_hi` alerts on the same run. PI-GAT's
        correlated covariances (diagonal-only from the same sigmas: 16)
        push it into the nominal Pc.
      - Chan's branch agrees with direct integration to 0.5% (log10
        error < 0.0022) wherever Pc > 1e-12.
      - `fsw/fsw-core/src/conjunction.rs` mirrors this branch.
      - Fixing it (e.g. `sigma_eff = d / sqrt(v)`, or integrating directly
        when `v > 1000`) changes `pc_2d` and the flight port, so it is the
        user's decision. Until then, PI-GAT's Pc >= 1e-4 counts are not
        evidence of higher risk.
    - **Isolated mode** works and is flagged: `isolated`,
      `conformal_isolated`, and `isolated_reason` "no catalog TLEs with
      epoch in [T - 10 d, T)".
      - ISS at 2026-04-17 is a real TLE.
      - FLOCK 4G-15 at 2026-09-07 has an edited epoch; its
        `weather_defaulted` is true.
      - Bands are finite and PD; `diagnostics_for_tle` is JSON-clean.
      - An epoch-edited TLE at 2026-07-31 still has context
        (`catalog_graph`, 18,455 nodes) with defaulted weather. Its sigma
        grows with carried / defaulted weather days, but its elements are
        synthetic, so the size is not a measurement.
    - **Campaign planner under PI-GAT** runs (5 FLOCK 4G-15 events, all
      `infeasible`, as under v2). It sees diagonal bands, as designed.
      - Its baseline Pc therefore differs from the screening row: 59167
        gives 3.2e-5 vs 5.6e-5; 52550 gives 1.1e-22 vs 0.149, the artifact
        above.
      - Combined along-track sigma, PI-GAT vs v2: 35.2 vs 52.5 km, 8.0 vs
        21.6 km and 63.1 vs 54.2 km.
    - **Observation (pre-existing):** `conjunctions` is
      `UNIQUE (asset, object, tca)` with INSERT OR IGNORE. A PI-GAT run
      after a v2 run on unchanged TLEs therefore stores almost nothing
      (4 of 1,078 rows on a copy that still held old v2 rows). Switching
      models does not rescore events already stored.

## 8. Trainer call sequence (verified end to end by `training/smoke_pigat.py`)

The Track A loader and the Track B model / loss met on real data with no
interface change needed; the smoke script is the reference for the seams.
Per training step, one snapshot:

1. `ds = graph_data.load_graph_dataset()`; `ra = graph_data.row_arrays(ds)`;
   `masks = graph_data.v2_split_masks(ra["norad"], ra["manv"])` (once).
2. Per snapshot: `sm = graph_data.snapshot_masks(snap, masks)`; encode **only
   that split's queries** (`smoke_pigat.snapshot_tensors(snap, dev,
   query_mask=sm["fit"])` re-indexes `q_ei`). Queries feed nothing, so this is
   exact (checked: max |dh_q| 1e-6 in float32) and halves the L3 / head cost.
   The A6 arm passes `conj=True` (conj edges appended to `q_ei` / `q_ea`; their
   `is_conj` / `is_shell` flags are already set, checked on every snapshot).
   `q_phys` goes to the device as float32; columns are looked up by name.
3. `h_q = model.encode(ctx_x, ctx_ei, ctx_ea, q_x, q_ei, q_ea)` (train mode,
   so neighbour dropout is on); `d = model.distribution(h_q, q_tau)`;
   `nll = physics_loss.gaussian_nll(y, d["mu"], d["chol"]).mean()`;
   `dT, g_free = model.drag_latents(h_q)`;
   `tau_col = physics_loss.sample_collocation(len(h_q), 4, device=dev)`;
   `terms = physics_loss.physics_terms(model.head_fn(h_q), tau_col, phys,
   QUERY_PHYSICS, dT, g_free, lam_kep=..., lam_drag=..., use_j2=True)`;
   `(nll + terms["total"]).backward()`; optimiser step. The GNN runs once; the
   label head and the collocation head share `h_q`.
4. Export with `pigat_model.export_artifact_json(model, model.cfg, {lists},
   extra=...)`; load with `app.ml.pigat_nn.PigatNet(art, NODE_FEATURES,
   EDGE_FEATURES, QUERY_PHYSICS)`.

Memory is not a constraint on the 4 GB card: the worst snapshot (2026-07-24,
18,374 context nodes, 145k + 247k edges with conj) peaks at about 1.5 GB for
a full step with every query encoded, so neither query chunking nor a
no-grad context pass is needed. Because ~70% of rows sit on three snapshots,
a per-snapshot mean NLL would weight a 14-query day like a 15,867-query day;
weight each snapshot's loss by its row count (or accumulate the summed loss
and divide by the number of rows in the epoch).
