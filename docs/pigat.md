# PI-GAT: a physics-informed graph attention network for calibrated TLE position covariance

*Preprint draft, Orbital Collision Watch. Test benchmark run 2026-11-30 (one run, after
every selection was frozen). This report states measured numbers only. Each table has
an HTML comment that names the JSON key path its numbers come from. The design
contract that bound the work is [`docs/pigat-design.md`](pigat-design.md). Where this
report and the contract differ in wording, the contract governs the protocol and the
JSON files govern the numbers.*

---

## Abstract

Two-line element sets (TLEs) are the only free, catalog-wide orbit product, and they
come with no covariance. A probability of collision (Pc) needs one, and the full 3x3
covariance matters, not just its diagonal: Pc integrates a Gaussian projected onto the
encounter plane, so both the scale and the radial/along-track coupling change the
answer. We learn a full RSW covariance per TLE from the error between successive TLEs
of the same object. The model is a graph attention network (edge-conditioned GATv2)
over the catalog: each query TLE is linked to its orbital-shell neighbours seen
strictly before the snapshot day. It has a Cholesky output head and secular
relative-motion physics residuals (Clohessy-Wiltshire with the Schweighart-Sedwick J2
correction, plus a drag forcing driven by a learned exospheric-temperature offset). A
Mondrian split-conformal layer, per orbit regime, calibrates the Mahalanobis radius
and the per-component quantiles. Training costs $0: one 4 GB laptop GPU and an
existing archive of 131,993 TLEs of 18,787 objects over 3.4 months. The baseline is
the repository's calibrated quantile-regression model (v2), used as a diagonal
covariance.

On a pre-registered, object-disjoint test split (12,430 pairs, 3,552 objects), read
once after selection:

- **Coverage.** The production model's joint 95.4% ellipsoid covers 0.9464
  (object-bootstrap 95% CI [0.9375, 0.9538]), slightly below nominal: the CI stops
  just short of 0.954. The arm mean is 0.9469 +- 0.0029 over 3 seeds. v2-diagonal
  covers 0.9531 [0.9459, 0.9600], and the difference, -0.0062 [-0.0147, +0.0019], is
  not significant.
- **Sharpness.** At that coverage, the median log-determinant of the calibrated
  covariance falls by 6.82 [6.42, 7.07]. The per-row median volume ratio is
  0.046 +- 0.002, and 92% of rows get a smaller ellipsoid than v2's. Median 95.4%
  half-widths fall from 1.93 / 35.2 / 0.61 km (R / S / W) to 0.69 / 19.8 / 0.42 km at
  matched marginal coverage. The gain is in LEO. **On GEO PI-GAT is less sharp than
  v2** (about 2.4x the ellipsoid volume, 40% wider along-track) and overcovers.

All test CIs resample objects only. Residuals of different objects on the same
snapshot day are correlated, and about 70% of test rows sit on three days, so those
intervals are too narrow. Day-clustered intervals could not be computed on test
without a second test pass, which the protocol forbids. A post-review check on the
validation split (Section 6.0) shows the gain over v2 survives day clustering. Most
of the ablation readings do not:

- **Most of the gain is per-object conditioning, not the graph.** An MLP with the same
  features already reaches a volume ratio of 0.059.
- **"The graph helps" is not established.** The pre-registered statistic gives -0.29
  against the MLP and -0.28 against the same weights with edges removed. Almost all
  of that comes from two snapshot days. On days with a serving-size catalog
  (>= 10k objects), the edge-free mode is slightly sharper. With day clustering the
  intervals include 0.
- **Learned correlation** (-0.11 against a diagonal head) is the only ablation gap
  in PI-GAT's favour that survives day clustering on validation, and only on a
  row-paired statistic.
- **The physics residuals give no measurable benefit** (+0.021 [-0.034, +0.084] in
  median log det). This is a negative result on validation and on test.
- **Conjunction edges have no reliable effect.** Their seed-to-seed spread is as large
  as the test difference, and on validation the paired statistic has the opposite
  sign.

The model undercovers on snapshot days with fewer than 1,000 catalog objects:
0.910 at the 0.954 level. Integration exposed a Pc shortcut, which predates this
work, that misreported Pc for thin, tilted encounter ellipses. It has since been
replaced by direct integration (Section 6.12). It ships opt-in. The default stays v2.

---

## 1. Introduction

**TLE error.** SGP4 propagates a TLE's mean elements analytically [1, 2]. The error of
a propagated TLE grows with age, unevenly. It is largest along-track, where
mean-motion error accumulates linearly and drag error quadratically. It depends on
altitude, eccentricity,
drag and space weather. Its tail is dominated by unmodelled manoeuvres. Public TLEs
carry no covariance. Any Pc computed from them rests on a modelled uncertainty, and
the quality of that model sets the quality of the Pc.

**Why covariance realism matters for Pc.** In the short-encounter formulation [3],
Pc is the mass of the combined position Gaussian, projected onto the plane normal to
the relative velocity, that falls inside the hard-body disk. When the hard-body
radius R is much smaller than the plane sigmas and the miss distance is small
against them (the usual TLE case: metres of body against kilometres of sigma),
`Pc ~ R^2 / (2 sigma_x sigma_y)`. Overstating sigma therefore *lowers* Pc (the
dilution regime [4]), and understating it overstates confidence. Coverage, meaning
that the stated 95.4% region contains the truth about 95.4% of the time, is the
minimum requirement. Among models that meet it, the sharper one is more useful. The
off-diagonal terms are not cosmetic. Radial and along-track TLE errors are coupled by
orbital dynamics (a radial offset changes the period and so drifts along-track). The
projection onto the encounter plane depends on the ellipsoid's orientation, not only
its axis lengths.

**The baseline this work is measured against (v2).** The repository already ships a
calibrated model. It uses quantile regression on `log|err|` per component and level,
on four inputs (age, perigee altitude, eccentricity, B*). It adds Mondrian split
conformal calibration per orbit regime and maneuver screening of the training pairs.
Its held-out 2-sigma marginal coverage is 0.955 / 0.947 / 0.947 (README). v2 is
marginal: it says nothing about correlation, and its widths depend on four scalars.

**This work.** We ask three questions:

1. Can a per-TLE learned covariance be calibrated as well as v2 and be sharper?
2. Does catalog context help? Context means objects in the same orbital shell, seen
   before the query's snapshot day, through a graph.
3. Do secular relative-motion physics residuals help? This is the "physics-informed"
   part.

Every choice was pre-registered on a validation split before the test split was read
(Section 5). We report the negative results with the same prominence as the positive
ones.

---

## 2. Data

**Archive.** `data/ocw.sqlite3`, table `tle_history`, holds 131,993 TLEs of 18,787
objects with epochs 2026-04-17 .. 2026-07-28. By SATCAT type the objects are PAY
16,149 / DEB 2,636 / R/B 2. Space weather is observed CelesTrak data from 2021-01-01
to 2026-07-26. No new data was collected for this work: Space-Track was not used, and
the budget is $0. *(pigat-design.md section 0, 1.3 audit.)*

**Pairs (labels).** These are exactly the pairs of the v2 dataset
(`training/build_error_dataset.py`, imported, not copied). For successive TLEs of one
object, the older is propagated to the newer one's epoch. The label is
`y = r_pred - r_ref` in the reference TLE's RSW frame (km, signed 3-vector), and
`tau = epoch_ref - epoch_old` is the age. There are 67,909 pairs. The graph builder
asserts the count and compares the whole CSV field by field.

**Maneuver screening.** A pair is kept if its frozen maneuver-detector score is below
the v2 anomaly artifact's threshold. 60,432 pairs are kept. All metrics are therefore
conditional on *no detected maneuver*, as v2's are.

**Splits.** These are v2's object-level split, replicated exactly: `default_rng(42)`
shuffle of the kept NORAD ids, then 60% fit / 20% calibrate / 20% test by object.
Validation is 15% of the fit objects (`default_rng(7)`). The test set is therefore
identical to v2's.

<!-- source: docs/pigat-design.md 1.2, 1.4; data/training/pigat_runs/train.log line 2; eval.json bench.split_info -->

| split | rows | role |
|---|---:|---|
| fit | 30,721 | gradients |
| val | 5,342 | early stopping, every hyperparameter and seed choice |
| cal | 11,939 | conformal tables |
| test | 12,430 (3,552 objects, 97 snapshot days) | read once, Section 6 |

**Uneven snapshot coverage.** Pairs are grouped by the snapshot day of the old TLE
(Section 3). The archive is the product of sparse full-catalog pulls, so rows are very
unevenly spread over the 100 snapshot days. About 70% of all rows sit on three days
(72% of the kept rows, 70% of test rows); those days hold 10,041 / 7,668 / 4,519 of
the 30,721 fit rows. The size of the catalog context also varies by day, from 0 to
18,624 nodes. On test, the rows fall into context-size buckets as follows: empty 92
rows (54 objects, 1 day), < 1k 3,319 (230 objects, 85 days), 1k-10k 5,700 (3,105
objects, **2 days**), >= 10k 3,319 (3,319 objects, 9 days). Training therefore weights
each step by its row count (pigat-design.md section 8). The day imbalance is a
limitation of the evaluation too: snapshot-level clusters are few, and the test CIs
in Section 6 do not account for them (Section 6.0).

<!-- source: eval.json bench.bootstrap.joint_coverage_0954_by_group.by_bucket.<b>.{n,n_objects}; snapshot-day counts and shares recomputed from graph_dataset.npz with gd.v2_split_masks (review finding claims-F5); pigat-design.md 5.1 training notes, 8 -->

---

## 3. Causality and leakage rules

The graph is built per **snapshot day** `T` (00:00 UTC). A pair whose old TLE has
epoch `t0` belongs to `T = floor_day(t0)`, so `T <= t0 < t_ref`. The rules, each
enforced in shared code (`backend/app/ml/pigat_features.py`, imported by both the
trainer and the server):

1. **Context epoch < T.** A context node is each object's latest TLE with epoch in
   `[T - 10 d, T)`. Its rate features use only that TLE's predecessor, which is also
   before `T`. A query node's rates use its own *previous* TLE only.
2. **No query->query and no query->context edges.** A query's own TLE can postdate
   `T`, so queries feed nothing. Edges are context->context (two layers) and
   context->query (one layer). A query never links to its own object.
3. **The centred F10.7 trap.** The database column `f107_c81` is a *centred* 81-day
   mean, so it contains about 40 days of future flux. It is never used. A trailing
   81-day observed mean is computed instead.
4. **The interpolated weather row.** A CelesTrak `INT` row interpolates over a missing
   F10.7 day. In this archive, 2026-05-09 equals mean(05-08, 05-10) exactly, so it
   contains the flux of the day after. Weather for a node is taken at
   `D = floor_day(reference) - 1`, observed rows only. An `INT` row is never used as
   `D`; the latest observed day in `D-3 .. D-1` is carried forward instead. In the
   archive this fires once.
5. **Test objects as context.** A test object may appear as *context* for a fit query
   (its past TLE features only, never its label). This is not label leakage, and we
   state it.
6. **Guards.** The trainer never moves a test row to the device. It derives the test
   objects independently from the CSV and refuses to start if they disagree with the
   graph masks. The evaluator hashes 26 frozen files before reading test and re-checks
   them three times (Section 9).

Two leakage-adjacent limitations remain, and we state them rather than fix them:

- **Causality is by epoch, not publication.** 30.2% of context TLEs were first
  *downloaded* into this archive at or after their `T`.
- **Shared days (the object split is not a time split).** Query weather identifies
  the snapshot day: 99 distinct weather tuples over 100 snapshots. PI-GAT can therefore
  learn day-level error levels from fit objects on the same day, and v2's inputs
  cannot. The audit measured a small same-day effect (R^2 0.013 of val row variance)
  that it could not separate from causal weather signal. A time-blocked split was not
  run. *(pigat-design.md 1.3 audit, 6.1 audit.)*

---

## 4. Method

### 4.1 Graph and features

All features are fixed transforms (no fitted scaler), clipped to fixed ranges and
checked finite. The artifact stores the feature lists, and serving refuses a mismatch.

- **29 node features** (query and context share the space). Orbit shape (perigee,
  apogee-perigee, eccentricity, inclination, mean motion), B* and its sign, ndot, and
  staleness. SATCAT type one-hot. Five element-rate features against the previous TLE
  (mean motion, eccentricity, inclination, and RAAN / argument-of-perigee residuals
  after J2 secular drift), with gap and last-maneuver score. SGP4-measured drag
  acceleration. Weather: F10.7, trailing 81-day F10.7, Ap, Ap change, and
  `rho_ratio_log`. That last one is the log density change at the object's mean
  altitude between day `D` and the mean of `D-3..D`, i.e. the change SGP4's frozen B*
  cannot see.
- **17 edge features.** Differences in perigee, apogee, inclination and RAAN (RAANs
  moved to `T` along each TLE's J2 secular rate), shell / conjunction flags,
  conjunction geometry at the refined TCA (zero on shell edges), and source staleness.
- **Shell edges.** Candidates have |dperigee| <= 30 km and |dinc| <= 5 deg. The
  distance is `sqrt((dperi/30)^2 + (dapo/30)^2 + (dinc/5)^2)`, and the k = 8 nearest
  are kept. All object types are kept as sources: debris is a non-maneuvering density
  probe, and type is a node feature.
- **Conjunction edges (ablation A6 only).** Screening stage 1 + 2 between query and
  context over `[T, T + 2 d]`, refined TCA, up to 8 per query. They cannot be served
  in production, because screening never computes the secondaries' own conjunctions.

### 4.2 Network

d = 64, 4 heads, SiLU wherever smoothness in `tau` matters. 130,603 parameters; the
MLP arm has 17,323.

1. Node encoder `Linear(29, 64) - SiLU - Linear(64, 64)`; edge encoder
   `Linear(17, 32) - SiLU`.
2. **Edge-conditioned GATv2** [5, 6], per head:

   ```
   score_ij = a^T LeakyReLU_0.2( W_s h_j + W_t h_i + W_e e_ij )
   alpha_ij = softmax over j in N(i) + {self}
   m_i      = sum_j alpha_ij ( W_v h_j + W_ev e_ij )
   h_i     <- LN( h_i + W_o [m_i over heads] ) ;  h_i <- LN( h_i + FFN(h_i) )
   ```

   The self-loop has the zero vector in the *encoded* edge space. This makes an
   isolated node well defined. Training drops all of a query's edges with p = 0.15
   (neighbour dropout), so the isolated mode is in distribution.
3. Layers L1, L2 are context->context and L3 is context->query.
4. **Head.** On `z = [h_q, phi(tau)]`, with `phi = [log1p(tau), tau/10, sqrt(tau/10)]`,
   an MLP `67 -> 64 -> 64 -> 9` gives the mean `mu(tau)` (3, km), `log sigma(tau)`
   (3) and 3 correlation parameters.
5. **Covariance by construction.**
   `Sigma = D C D + eps I`, `D = diag(sigma)`, `C = L_c L_c^T`, where `L_c` is lower
   triangular with rows normalised to unit length. C therefore has a unit diagonal and
   is PD, and `eps = (0.01 km)^2`. The correlation parameters are soft-bounded
   (`p = 10 tanh(raw/10)`), so |corr_RS|, |corr_RW| <= 0.995, |corr_SW| <= 0.9975 and
   det C >= 4.9e-5. The exported factor is the closed-form 3x3 Cholesky of `Sigma`
   including `eps I`, and the torch and numpy code use the same formula.
6. **Drag latent** from `h_q` only: `dT = 300 tanh(u)` K (exospheric temperature
   offset) and `g_free = 0.05 v` km/day^2.

### 4.3 Physics residuals

Units are km, days, and `n` in rad/day. The label is an *error* trajectory. Linearised
about the reference orbit and orbit-averaged, it obeys the Clohessy-Wiltshire
equations [7] with the Schweighart-Sedwick J2 correction [8]:

```
c = sqrt(1 + s),   s = (3 J2 R_E^2 / (8 a^2)) (1 + 3 cos 2i)

R'' - 2 n c S' - (5c^2 - 2) n^2 R = f_R
S'' + 2 n c R'                    = f_S
```

**Derivation of the secular coefficients.** Take a constant tangential forcing
`f_S = g` and `f_R = 0`. Integrating the S equation once gives
`S' = -2 n c R + g t + C0`. Substituting into the R equation gives

```
R'' + (2 - c^2) n^2 R = 2 n c (g t + C0)
```

Its secular (particular) solution is `R = 2c (g t + C0) / ((2 - c^2) n)`. Back
substitution gives

```
S'  = -(5c^2 - 2)/(2 - c^2) (g t + C0) = -kappa n R,   kappa = (5c^2 - 2) / (2c)
S'' = -beta g,                                          beta  = (5c^2 - 2) / (2 - c^2)
```

At c = 1 these reduce to the Keplerian values kappa = 3/2 and beta = 3. At real LEO
J2, `kappa - 3/2` ranges from +2.5e-3 to -1.1e-3 and `beta - 3` from +1.2e-2 to
-4.8e-3. Both coefficients are verified by RK4 integration of the full linear system
(`training/tests/test_physics_loss.py`, residual < 3e-9 relative).

The two residuals, evaluated by autograd in `tau` at 4 collocation ages per query
(log-uniform on [0.05, 12] d, no labels needed), are:

```
r_kep  = d mu_S / d tau + kappa n mu_R
r_drag = d^2 mu_S / d tau^2 + beta g_i
g_i    = a_drag_i ( rho(h; T_now + dT_i) / rho(h; T_fit) - 1 ) + g_free_i
```

`a_drag` is the SGP4-measured drag acceleration. `rho` is a torch port of the
repository's density model, parameterised by exospheric temperature so that gradients
reach `dT`, with `h` clipped at 1,500 km. `T_now` and `T_fit` are the temperatures at
day `D` and at the `D-3..D` mean weather. The sign chain runs: density up -> the truth
decelerates more -> the truth moves ahead -> the error along-track goes negative ->
`S'' < 0` for `g > 0`. With `dT = 0` the forcing is the space-weather prior. Each
residual is divided by a stop-gradient scale (`sigma_S/tau + kappa n sigma_R`,
`sigma_S/tau^2`) and Huber-ised. Priors are `(dT/150 K)^2 + (g_free/0.05)^2`. The
physics constrains only the mean. Short-period and eccentricity-phase radial terms
belong in `Sigma`.

**Loss.**
`L = L_lik + lam_kep L_kep + lam_drag L_drag + priors`. `L_lik` is the multivariate
Gaussian NLL, or its Huber-capped Mahalanobis variant (quadratic in the Mahalanobis
distance up to delta, linear beyond). The choice between them is made on validation
(Section 5).

### 4.4 Conformal layer

All of this is on the calibrate split, Mondrian per orbit regime (leo_low, leo_mid,
leo_high, meo, geo, plus a `_global` fallback with v2's sample-count rule), at levels
0.5 / 0.683 / 0.954 / 0.997. The order statistic is v2's
(`np.quantile(s, ceil((n+1) L)/n, method="higher")`), so the two models are
calibrated identically.

- **Joint.** The score is the Mahalanobis radius `d = sqrt(e^T S^-1 e)`, and `q_r(L)`
  is its conformal quantile. The calibrated covariance at level L is
  `S_L = S q_r(L)^2 / chi2_3(L)`, so a Gaussian with `S_L` has its L-ellipsoid on the
  empirical one. Serving uses L = 0.683 for the nominal covariance and 0.5 / 0.997
  for the `lo` / `hi` Pc band ends.
- **Marginal.** The score is `|e_k| / sqrt(S_kk)` per component. Its quantiles give
  the per-component widths, directly comparable with v2's.
- **Corrected vs uncorrected.** *Corrected*: `e = y - mu`, `S = Sigma`. This set is
  used only when the learned mean is applied to positions (`pigat_mean_correction`).
  *Uncorrected*: `e = y`, `S = Sigma + mu mu^T`. This is the default, positions stay
  pure SGP4, and it is the set every headline number uses. The two are never mixed.
- **Isolated tables.** A second complete set of tables is fitted on cal with all
  edges removed. Serving uses it whenever no catalog context exists for the query's
  `T`: an empty database, replay of 2009 events, or old epochs.

On the real cal split (11,939 rows: leo_low 6,323 / leo_mid 3,784 / leo_high 1,270 /
meo 86 / geo 476) only meo falls back to `_global`, and only at 0.997.

### 4.5 Serving

The backend never imports torch. The artifact (`backend/ml_artifacts/pigat_model.json`,
1.5 MB) holds plain JSON weights to 7 significant digits, the conformal tables, and
golden parity vectors. A numpy forward (`backend/app/ml/pigat_nn.py`) reproduces
torch. It is selected by `OCW_UNCERTAINTY_MODEL=pigat` and falls back to v2, with the
reason stated in provenance. Each response carries `calibration: "pigat_conformal"`,
the context mode (`catalog_graph` / `isolated`), and the weather provenance.
`pc_band` uses the full 3x3 covariances. Chan's series is used as before;
`pc_2d`'s out-of-series branch was later replaced (Section 6.12).

---

## 5. Pre-registered protocol

The protocol was written into the design contract (section 6.1) **before** the sweep
and seed runs started. The test split was read once, after every choice below was
frozen.

**Arms.** All are evaluated on identical rows. Neural arms use seeds 0, 1, 2 and are
reported as mean +- std.

<!-- source: docs/pigat-design.md section 6; eval.json bench.arms.<arm>.desc -->

| arm | description |
|---|---|
| A0 | SGP4, mu = 0 (RMSE row only) |
| A1 | v2 quantile + conformal. Marginal: v2's own quantiles. Joint: v2's nominal sigmas as a diagonal Sigma with the same Mondrian joint conformal fitted on cal |
| A2 | MLP + physics (no graph) |
| A3 | GAT, no physics (`lam_kep = lam_drag = 0`) |
| **A4** | **PI-GAT: shell edges + physics. Pre-registered production arm** |
| A5 | PI-GAT with a diagonal head (C = I) |
| A6 | PI-GAT + conjunction edges |
| A7 | A4 evaluated with all edges removed, with its own isolated tables |

**Selection criterion (sweep and seed alike).** Forward cal and val and fit the joint
tables on cal. A candidate is eligible if its val joint coverage of the uncorrected
set at 0.954 lies in [0.934, 0.974]. Among the eligible, the winner has the lowest val
**median log det of the uncorrected 0.954 calibrated covariance**. Ties, or no
eligible candidate, go to the lower val mean NLL. The tie-break was never triggered.

**Sweep.** A4, seed 0, a 2 x 2 x 2 factorial over the learning rate,
`lam_kep = lam_drag`, and the likelihood (plain Gaussian NLL vs Huber-capped
Mahalanobis, delta = 3). Maximum 30 epochs, patience 6. Validation only:

<!-- source: data/training/pigat_runs/summary.json sweep.rows[i].{config,joint_coverage_0954,median_logdet_0954}, sweep.winner -->

| cell | lr | lam | likelihood | val joint cov@0.954 | val median log det@0.954 |
|---|---|---|---|---:|---:|
| c0 | 1e-3 | 0.1 | Gaussian | 0.9530 | 1.057 |
| c1 | 1e-3 | 0.1 | Huber 3 | 0.9581 | 0.740 |
| c2 | 1e-3 | 1.0 | Gaussian | 0.9569 | 1.595 |
| **c3** | **1e-3** | **1.0** | **Huber 3** | **0.9543** | **0.304** |
| c4 | 3e-3 | 0.1 | Gaussian | 0.9504 | 2.025 |
| c5 | 3e-3 | 0.1 | Huber 3 | 0.9508 | 1.319 |
| c6 | 3e-3 | 1.0 | Gaussian | 0.9528 | 2.794 |
| c7 | 3e-3 | 1.0 | Huber 3 | 0.9596 | 0.853 |

In each of the four lr x lam pairs, Huber is sharper than Gaussian. c3's 0.304 did
**not replicate**. It was one nondeterministic GPU run, truncated at 30 epochs with
its best epoch at 29. The same config and seed run to early stop (A4_s0) gives 0.845,
and the A4 arm on val is 0.825 +- 0.035.

**Seeds.** The winning config (lr 1e-3, lam_kep = lam_drag = 1.0, Huber 3) was used
unchanged by every neural arm. Other settings: maximum 80 epochs, patience 10, AdamW
(weight decay 1e-4), 1-epoch warm-up, ReduceLROnPlateau (0.5, patience 4), gradient
clip 5, neighbour dropout 0.15, 4 collocation points, J2 on.

<!-- source: summary.json selection.candidates[i].{joint_coverage_0954,median_logdet_0954}, selection.selected -->

| A4 seed | val joint cov@0.954 | val median log det | selected |
|---|---:|---:|---|
| s0 | 0.9554 | 0.8452 | |
| s1 | 0.9581 | 0.7844 | **yes -> production** |
| s2 | 0.9613 | 0.8460 | |

**Validation arm summary** (for reference; these numbers chose nothing except the A4
seed):

<!-- source: summary.json arms.<arm>.table["uncorrected.joint_coverage.0.954" | "uncorrected.sharpness.0.954.median_logdet" | "nll_median" | "physics.r_kep_abs_median" | "physics.r_drag_abs_median"].{mean,std} -->

| arm | val joint cov@0.954 | val median log det@0.954 | val NLL median | median abs r_kep | median abs r_drag |
|---|---:|---:|---:|---:|---:|
| A2 | 0.9563 +- 0.0014 | 1.145 +- 0.060 | 3.999 +- 0.029 | 0.129 | 0.058 |
| A3 | 0.9579 +- 0.0035 | 0.806 +- 0.027 | 3.277 +- 0.051 | 0.349 | 0.186 |
| A4 | 0.9583 +- 0.0029 | 0.825 +- 0.035 | 3.448 +- 0.080 | 0.170 | 0.075 |
| A5 | 0.9597 +- 0.0028 | 0.973 +- 0.049 | 3.436 +- 0.046 | 0.187 | 0.078 |
| A6 | 0.9581 +- 0.0022 | 0.933 +- 0.159 | 3.553 +- 0.114 | 0.166 | 0.077 |
| A7 | 0.9581 +- 0.0012 | 1.109 +- 0.052 | 3.815 +- 0.054 | - | - |

The physics losses do what they are told to do: they lower their own residuals (A3 vs
A4: |r_kep| 0.349 -> 0.170, |r_drag| 0.186 -> 0.075). They do not improve the
distribution. On val, A3 without physics was already slightly sharper and had a lower
median NLL. The mean val NLL is not reported as a ranking statistic, because it is a
tail statistic: for the A4 seeds, the 10 worst of 5,342 val rows carry 58-74% of the
sum.

Training wall time on the RTX 3050 Ti was 2,445.6 s for the sweep and 8,375.7 s for
the 15 seed runs (337-780 s per run).

---

## 6. Results (test split, one run)

All numbers below come from one run of `training/eval_pigat.py all --split test` on
2026-11-30. Unless stated otherwise they use the **uncorrected** set, which is what
serving uses by default, and no floor / cap. Bootstrap CIs resample **test objects**
with replacement: 2,000 reps, percentile 2.5 / 97.5, 3,552 clusters. An arm's
bootstrap statistic is its seed mean within each replicate, so its CI carries object
sampling only. Seed std is reported separately.

### 6.0 Read the test CIs as too narrow (post-review)

The object bootstrap treats objects as independent and snapshot days as fixed. They
are not: residuals of different objects on the same day are correlated (Table 11's
random same-day pairs: R +0.07, S +0.14, W +0.09, all excluding 0), and about 70% of
test rows sit on three days. So every test CI in this section is narrower than the
data support, and the ablation CIs are the most affected. `eval.json` keeps
aggregates only, so a day-clustered test CI would need a second test forward pass,
which the protocol forbids. These results were therefore found by the review, after
the benchmark, and re-checked on **validation** with
`training/review_checks.py`. That script reads no test row. It compares object,
snapshot-day and two-way (object x day) cluster bootstraps, 1,000 reps, on 5,342 val
rows, 1,598 objects and 63 days. On val, v2 is *in-sample* (its fit split is
fit + val), so the PI-GAT-vs-v2 gaps below are conservative.

<!-- source: data/training/pigat_runs/review_checks.json pigat_vs_v2.*, ablations_pooled_median_logdet_diff.*, ablations_paired_median_logdet_diff.*, by_bucket_pooled_median_logdet_diff.* .{object,snapshot,twoway}.{point,lo,hi} -->

**Table 0.** Validation, 0.954 level: object vs two-way (object x day) clustered 95% CIs.

| statistic | point | object CI | two-way CI | survives day clustering? |
|---|---:|---|---|---|
| A4 / v2 median paired volume ratio | 0.048 | [0.039, 0.060] | [0.023, 0.142] | **yes** |
| A4 - v2 pooled median log det | -6.67 | [-7.33, -5.96] | [-9.26, -3.09] | **yes** |
| fraction of rows smaller than v2 | 0.921 | [0.893, 0.947] | [0.826, 0.958] | **yes** |
| A4 - v2 joint coverage | +0.013 | [+0.002, +0.025] | [-0.003, +0.043] | not distinguishable |
| A4 - A2 pooled median log det (graph vs MLP) | -0.320 | [-0.496, -0.183] | [-2.170, +0.209] | no |
| A4 - A7 pooled median log det (graph vs no edges) | -0.284 | [-0.396, -0.136] | [-1.950, +0.276] | no |
| A4 - A5 pooled median log det (correlation vs diag) | -0.148 | [-0.284, -0.072] | [-0.482, +0.097] | no |
| A4 - A6 pooled median log det (without vs with conj) | -0.108 | [-0.219, -0.022] | [-0.234, +0.269] | no |
| A4 - A2 paired median log det | -0.286 | [-0.385, -0.196] | [-0.465, +0.195] | no |
| A4 - A7 paired median log det | -0.139 | [-0.192, -0.080] | [-0.367, +0.191] | no |
| A4 - A5 paired median log det | -0.236 | [-0.286, -0.195] | [-0.361, -0.063] | **yes** |
| A4 - A6 paired median log det | **+0.061** | [+0.030, +0.092] | [+0.005, +0.144] | yes, A6 *sharper* |

The pooled median log det, the pre-registered statistic, is fragile: on val only 2%
of rows lie within 0.25 of it, and per-bucket medians range from -7.5 to +6.3. The
"paired" rows use the median over rows of the per-row difference of seed-mean log
dets. That statistic is stable under row resampling, and the review recommended it.

What follows for the rest of Section 6:

- **The gain over v2 holds.** It survives day clustering with v2 in-sample. The
  coverage difference from v2 remains not distinguishable.
- **No ablation reading from the pooled statistic survives.** "The graph helps",
  "correlation helps" and "conjunction edges hurt" all rest on object-only CIs.
- **Learned correlation (A4 vs A5) holds on the paired statistic.** It is the only
  gap in A4's favour that does.
- **Conjunction edges flip sign.** On the paired statistic A6 is slightly *sharper*
  than A4 on val, the opposite sign to Table 4. Together with A6's seed spread
  (Section 6.3), this means no direction is established.
- **The graph's gain is two days' worth.** By context bucket on val (pooled
  statistic), A4 - A7 is -1.75 on the 1k-10k bucket (2 days), +0.12 [object CI
  -0.02, +0.21] on >= 10k (8 days) and +0.25 on < 1k (52 days). Test shows the same
  pattern (Section 6.3). With two days, the 1k-10k gap cannot be given a
  day-clustered CI at all.

### 6.1 Headline: coverage and sharpness of the joint ellipsoid

<!-- source: data/training/pigat_runs/eval.txt Table 1; eval.json bench.arms.<arm>.agg["uncorrected.joint_coverage.<L>" | "uncorrected.median_logdet.0.954" | "uncorrected.nll_anchor.median"].{mean,std}; bench.arms.A1.diag_joint.uncorrected; bench.volume_vs_A1.<run>.median_paired_volume_ratio -->

**Table 1.** Joint (ellipsoid) coverage, sharpness and NLL; mean +- std over 3 seeds.

| arm | cov@0.5 | cov@0.683 | cov@0.954 | cov@0.997 | median log det@0.954 | volume ratio vs A1 | NLL@anchor (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 v2-diag | 0.4760 | 0.6694 | 0.9531 | 0.9981 | 7.078 | 1.000 | 5.543 |
| A2 MLP | 0.4894 +- 0.0015 | 0.6753 +- 0.0024 | 0.9479 +- 0.0007 | 0.9968 +- 0.0002 | 0.544 +- 0.054 | 0.059 +- 0.002 | 4.304 +- 0.010 |
| A3 no physics | 0.4969 +- 0.0088 | 0.6750 +- 0.0045 | 0.9469 +- 0.0013 | 0.9960 +- 0.0009 | 0.233 +- 0.061 | 0.047 +- 0.001 | 4.005 +- 0.044 |
| **A4 PI-GAT** | 0.4938 +- 0.0012 | 0.6770 +- 0.0018 | **0.9469 +- 0.0029** | 0.9969 +- 0.0006 | **0.254 +- 0.024** | **0.046 +- 0.002** | 4.032 +- 0.022 |
| A5 diagonal | 0.4979 +- 0.0036 | 0.6805 +- 0.0034 | 0.9477 +- 0.0017 | 0.9969 +- 0.0002 | 0.364 +- 0.036 | 0.062 +- 0.002 | 4.115 +- 0.048 |
| A6 + conj edges | 0.4964 +- 0.0056 | 0.6794 +- 0.0033 | 0.9490 +- 0.0010 | 0.9970 +- 0.0002 | 0.369 +- 0.119 | 0.047 +- 0.006 | 4.066 +- 0.045 |
| A7 isolated | 0.4870 +- 0.0020 | 0.6757 +- 0.0007 | 0.9470 +- 0.0004 | 0.9969 +- 0.0003 | 0.537 +- 0.060 | 0.058 +- 0.001 | 4.269 +- 0.035 |
| A4_s1 (production) | 0.4950 | 0.6787 | 0.9464 | 0.9976 | 0.228 | 0.044 | 4.035 |

The volume ratio is the per-row median of `exp((logdet_arm - logdet_A1)/2)`, the ratio
of 0.954-ellipsoid volumes on the same row. The log det is that of the *calibrated*
covariance, `logdet(S) + 3 log(q^2 / chi2_3(L))`, in km^6.

<!-- source: eval.json bench.bootstrap.per_arm.{A1,A4,A4_s1}.{joint_coverage_0954,median_logdet_0954}.{point,lo,hi}; bench.production_served_floor_cap; val levels: summary.json arms.<arm>.table -->

Object-bootstrap CIs at 0.954:

- **Joint coverage.** A4 0.9469 [0.9386, 0.9538], A4_s1 0.9464 [0.9375, 0.9538],
  A1 0.9531 [0.9459, 0.9600]. The upper CI bounds of A4 and A4_s1 sit just under
  0.954, by 0.0002. Every neural arm's *point estimate* is below nominal on test
  (0.9469-0.9490). The object CIs of A2, A3, A4, A7 and A4_s1 exclude 0.954; those of
  A5 (0.9477 [0.9395, 0.9547]) and A6 (0.9490 [0.9414, 0.9552]) do not. Day-clustered
  intervals would be wider (Section 6.0), so none of these is a detected shortfall.
  On val the same arms were at 0.956-0.960. On test, A1 lands on nominal. We do not
  have an explanation we can test with this data. The shared-day limitation
  (Section 3) is one candidate.
- **Median log det (the per-arm statistic, not the paired difference).** It is
  imprecise: A4 0.254 [-0.541, 0.996], against a seed std of 0.024. The across-object
  median moves with the resample, because the pooled distribution is broad and flat
  around it. The paired differences in Section 6.3 are more precise. Their object-only
  CIs are still too narrow (Section 6.0).
- **Floor / cap.** Serving applies v2's sigma floor and cap. With them applied, the
  production joint coverage at 0.954 is 0.9467, with 864 rows clipped.
- **Val vs test level.** The absolute log det level differs between splits: A4 is
  0.825 on val and 0.254 on test. Only within-split comparisons on identical rows are
  meaningful.

### 6.2 Marginal coverage and widths at matched coverage

<!-- source: eval.txt Tables 2 and 3; eval.json bench.arms.A1.native_marginal.{marginal_coverage,median_quantile_km}; bench.arms.A1.diag_joint.uncorrected.{marginal_coverage,median_halfwidth_km}; bench.arms.<arm>.agg["uncorrected.marginal_coverage.<L>.<C>" | "uncorrected.median_halfwidth_km.0.954.<C>"].mean -->

**Table 2.** Per-component marginal coverage, R / S / W (seed means for neural arms).

| arm | @0.5 | @0.683 | @0.954 | @0.997 |
|---|---|---|---|---|
| A1 v2 (own quantiles) | 0.501 / 0.480 / 0.466 | 0.687 / 0.665 / 0.657 | 0.955 / 0.947 / 0.947 | 0.997 / 0.997 / 0.997 |
| A1 diag + marginal conformal | 0.496 / 0.477 / 0.466 | 0.687 / 0.665 / 0.657 | 0.958 / 0.957 / 0.945 | 0.998 / 0.998 / 0.996 |
| A2 | 0.510 / 0.503 / 0.493 | 0.688 / 0.676 / 0.673 | 0.952 / 0.952 / 0.948 | 0.997 / 0.996 / 0.996 |
| A3 | 0.515 / 0.506 / 0.500 | 0.692 / 0.680 / 0.677 | 0.951 / 0.948 / 0.948 | 0.997 / 0.996 / 0.996 |
| **A4** | 0.521 / 0.505 / 0.496 | 0.691 / 0.677 / 0.677 | **0.954 / 0.949 / 0.947** | 0.997 / 0.996 / 0.996 |
| A5 | 0.517 / 0.501 / 0.500 | 0.689 / 0.680 / 0.681 | 0.955 / 0.949 / 0.946 | 0.997 / 0.996 / 0.996 |
| A6 | 0.520 / 0.502 / 0.495 | 0.696 / 0.679 / 0.672 | 0.955 / 0.951 / 0.950 | 0.997 / 0.997 / 0.996 |
| A7 | 0.509 / 0.501 / 0.492 | 0.692 / 0.673 / 0.672 | 0.953 / 0.951 / 0.948 | 0.997 / 0.997 / 0.996 |

**Table 3.** Median 0.954 half-width (km) at that coverage.

| arm | R | S | W |
|---|---:|---:|---:|
| A1 v2, native 0.954 quantile | 1.932 | 35.240 | 0.612 |
| A1 diag + marginal conformal | 2.118 | 49.236 | 0.608 |
| A2 | 0.680 | 21.767 | 0.434 |
| A3 | 0.669 | 19.828 | 0.417 |
| **A4** | **0.693** | **19.806** | **0.416** |
| A5 | 0.680 | 19.241 | 0.407 |
| A6 | 0.705 | 20.491 | 0.419 |
| A7 | 0.690 | 21.233 | 0.453 |

The marginal coverage is near equal: A4 0.954 / 0.949 / 0.947 against v2's
0.955 / 0.947 / 0.947. At that coverage, PI-GAT's median 95.4% interval is about 36%
of v2's width radially, 56% along-track and 68% cross-track. This is the most directly
comparable number in the report, because it uses v2's own served quantiles and needs
no joint construction for v2. At the 0.5 level, PI-GAT's marginal intervals are
slightly wide (R 0.521).

### 6.3 Ablations: paired object-bootstrap differences (object-clustered only)

<!-- source: eval.txt Table 8; eval.json bench.bootstrap.differences.<pair>.{joint_coverage_0954,median_logdet_0954}.{point,lo,hi,frac_gt_0}; seed values: bench.per_seed.<run>.uncorrected.median_logdet["0.954"], bench.volume_vs_A1.<run>; bucket differences: bench.per_seed.<run>.uncorrected.by_bucket.<b>.median_logdet_0954 (seed means); A2 epochs: summary.json and the (uncommitted) run JSONs, training.{epochs_run,early_stop_epoch,best_epoch} -->

**Table 4.** Paired differences at 0.954, with 95% CI (arm = mean over seeds).

| comparison | joint coverage diff | median log det diff | P(boot > 0) | reading |
|---|---|---|---:|---|
| A4 - A1 (PI-GAT vs v2-diag) | -0.0062 [-0.0147, +0.0019] | **-6.824 [-7.074, -6.421]** | 0.000 | much sharper, coverage not distinguishable |
| A4_s1 - A1 (production) | -0.0067 [-0.0154, +0.0016] | -6.851 [-7.115, -6.442] | 0.000 | same |
| A4 - A2 (graph vs MLP) | -0.0010 [-0.0055, +0.0033] | -0.290 [-0.428, -0.209] | 0.000 | object CI excludes 0; two days' worth, not robust to day clustering |
| A4 - A7 (graph vs isolated) | -0.0001 [-0.0045, +0.0041] | -0.283 [-0.378, -0.194] | 0.000 | same; and A7 is not an independent check (see below) |
| A4 - A5 (learned correlation vs diag) | -0.0008 [-0.0034, +0.0016] | -0.110 [-0.227, -0.041] | 0.001 | object CI excludes 0; holds on val with day clustering, paired statistic only |
| A4 - A6 (without vs with conj edges) | -0.0022 [-0.0047, +0.0001] | -0.115 [-0.188, -0.062] | 0.000 | **not distinguishable** once seed variance is counted (A6 seed std 0.119) |
| A4 - A3 (physics vs none) | -0.0001 [-0.0021, +0.0019] | +0.021 [-0.034, +0.084] | 0.783 | **no effect (negative result)** |

The size of each effect matters. Against v2-diagonal, the difference is 6.8 in median
log det. On these object-only CIs the graph would be worth 0.29 of that and
correlation 0.11. The MLP (A2), with the same 29 features and no neighbours, already
has a volume ratio of 0.059 against A4's 0.046. Most of the gain over v2 therefore
comes from per-object conditioning: 29 features instead of 4, a learned
heteroscedastic scale, and a joint rather than a marginal construction. It does not
come from the catalog graph.

Four qualifications, all from the review:

- **Seed variance.** The CIs above carry object sampling only. For A4 vs A6 the seed
  spread is as large as the effect. A4's seeds give 0.263 / 0.228 / 0.273 and A6's
  give 0.480 / 0.243 / 0.384, so A6_s1 is sharper than two of A4's seeds. On the
  volume-ratio statistic, A6_s1 (0.0437) and A6_s2 (0.0440) are sharper than A4's
  mean (0.0458). By contrast, A4 vs A2, A5 and A7 hold across seeds: the seeds of the
  two arms do not overlap.
- **Where the graph's gain comes from.** By context bucket (test, seed means), A4 - A7
  is -1.75 on 1k-10k (5,700 rows, **2 snapshot days**), +0.17 on >= 10k (3,319 rows,
  9 days), +0.03 on < 1k (85 days) and +0.24 on empty. A4 - A2 is -1.87 / -0.14 /
  -0.19 on the first three. The pooled gain is therefore almost entirely two days.
  On days with a serving-size catalog (>= 10k, like the 18,623-node context of the
  FLOCK run in Section 6.10), the same weights *without* edges are slightly sharper.
  Validation shows the same pattern (Section 6.0).
- **The two graph ablations are not independent.** A7 is A4's own weights evaluated
  with edges removed, a mode seen in only about 15% of training steps (neighbour
  dropout). The MLP baseline A2 ran to the 80-epoch cap without early stopping in 2
  of 3 seeds (A2_s0 best epoch 79, A2_s2 76). Every A3-A6 run stopped early (best
  epochs 35-57). Both baselines may therefore be tilted toward the graph. The size of
  that bias is unknown: the one converged A2 seed (A2_s1) is the least sharp.
- **Day clustering.** On val, none of these pooled-statistic gaps survives a
  snapshot-day or two-way bootstrap (Section 6.0, Table 0).

### 6.4 Reliability

<!-- source: eval.txt Table 10; eval.json bench.reliability.{grid, v2.marginal_native, v2.diag_joint, pigat.A4_s1.{marginal,joint,joint_raw}} (subset of the 24-point grid) -->

**Table 5.** Empirical vs nominal coverage on test: v2 (marginal, native) and
production A4_s1. "raw" is the network's own Gaussian with no conformal layer. The
full 24-point grid is in `eval.txt` Table 10.

| nominal | v2 R | v2 S | v2 W | v2-diag joint | A4 R | A4 S | A4 W | A4 joint | A4 joint raw |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0500 | 0.0498 | 0.0456 | 0.0481 | 0.0403 | 0.0532 | 0.0523 | 0.0470 | 0.0548 | 0.0598 |
| 0.2143 | 0.2095 | 0.1991 | 0.1993 | 0.1961 | 0.2315 | 0.2248 | 0.2080 | 0.2185 | 0.2048 |
| 0.5020 | 0.5026 | 0.4821 | 0.4677 | 0.4790 | 0.5178 | 0.5056 | 0.4963 | 0.4962 | 0.5248 |
| 0.6663 | 0.6696 | 0.6502 | 0.6381 | 0.6526 | 0.6728 | 0.6636 | 0.6599 | 0.6632 | 0.7107 |
| 0.8307 | 0.8289 | 0.8233 | 0.8187 | 0.8218 | 0.8326 | 0.8217 | 0.8192 | 0.8198 | 0.8303 |
| 0.9128 | 0.9164 | 0.9081 | 0.9018 | 0.9080 | 0.9110 | 0.9056 | 0.9057 | 0.8983 | 0.8780 |
| 0.9539 | 0.9553 | 0.9475 | 0.9473 | 0.9530 | 0.9532 | 0.9476 | 0.9462 | 0.9461 | 0.9063 |
| 0.9950 | 0.9957 | 0.9941 | 0.9946 | 0.9962 | 0.9957 | 0.9912 | 0.9919 | 0.9949 | 0.9474 |

The raw network Gaussian is too wide in the body (0.711 at nominal 0.666) and too
narrow in the tail (0.906 at 0.954, 0.947 at 0.995). The residuals are heavy-tailed,
so no single Gaussian fits every level. **The conformal layer is required, not
optional.** It also explains a serving oddity found in integration. The residual
core is lighter than Gaussian while the tail is heavier, so the `lo` (0.5) end is not
always narrower than `nominal` (0.683). In 6 of 24 served tables, the `lo` *joint*
covariance is wider than nominal: the uncorrected `leo_low`, `leo_high` and `_global`
tables, in both the graph and isolated sets, which are the default serving tables.
In 15 of 24, the marginal `lo` sigma exceeds nominal on at least one component. The
Pc band takes the min / max of the three Pc values, so it remains correct. A consumer
must not read `cov_lo` as the narrower end (pigat-design.md 7.1).

### 6.5 By regime and by object type (the debris control group)

<!-- source: eval.txt Tables 6 and 7; eval.json bench.bootstrap.joint_coverage_0954_by_group.{by_regime,by_type}.<g>.{n,n_objects,A4_s1,A4,A7_s1,A1}.{point,lo,hi}; bench.arms.A1.native_marginal.by_type; bench.arms.A4.agg["uncorrected.by_type.<T>.marginal_coverage.0.954.<C>"] -->

**Table 6.** Joint coverage at 0.954, with object-bootstrap 95% CI.

| group | rows | objects | A4_s1 (production) | A4 (seed mean) | A7_s1 (isolated) | A1 v2-diag |
|---|---:|---:|---|---|---|---|
| leo_low | 6,456 | 1,956 | 0.947 [0.939, 0.955] | 0.949 [0.942, 0.957] | 0.947 [0.940, 0.954] | 0.956 [0.948, 0.964] |
| leo_mid | 4,146 | 1,076 | 0.940 [0.919, 0.957] | 0.940 [0.919, 0.956] | 0.946 [0.932, 0.960] | 0.945 [0.931, 0.960] |
| leo_high | 1,390 | 381 | 0.950 [0.934, 0.964] | 0.944 [0.928, 0.959] | 0.940 [0.916, 0.962] | 0.955 [0.939, 0.970] |
| meo | 36 | 17 | 1.000 | 1.000 | 1.000 | 0.889 [0.661, 1.000] |
| geo | 402 | 127 | 0.980 [0.966, 0.992] | 0.984 [0.971, 0.994] | 0.973 [0.953, 0.988] | 0.975 [0.956, 0.989] |
| PAY | 11,053 | 3,082 | 0.945 [0.935, 0.953] | 0.945 [0.936, 0.953] | 0.945 [0.937, 0.952] | 0.950 [0.942, 0.957] |
| DEB | 1,373 | 469 | 0.958 [0.944, 0.971] | 0.960 [0.948, 0.973] | 0.966 [0.955, 0.977] | 0.978 [0.967, 0.988] |

**Table 7.** Marginal coverage at 0.954, R / S / W, by type.

| type | rows | v2 (own quantiles) | A4 (seed mean) |
|---|---:|---|---|
| PAY | 11,053 | 0.950 / 0.941 / 0.942 | 0.952 / 0.947 / 0.946 |
| DEB | 1,373 | **0.996 / 0.996 / 0.989** | **0.969 / 0.966 / 0.958** |

Debris cannot maneuver, so it is the control group for the maneuver-driven tail. v2's
widths are driven by four orbital scalars and cannot see object type, and on debris
they are far too wide (0.996 at nominal 0.954). PI-GAT sees type as a feature and is
much closer to nominal on debris, while slightly undercovering payloads (joint
0.945). MEO has 36 test rows from 17 objects; its 1.000 says nothing.

<!-- source: eval.json bench.arms.A4.agg["uncorrected.by_regime.<r>.median_logdet_0954" | "uncorrected.by_regime.<r>.median_halfwidth_0954_km.<C>"].{mean,std}; bench.arms.A1.diag_joint.uncorrected.by_regime.<r>.median_logdet_0954; bench.arms.A1.native_marginal.by_regime.<r>.median_quantile_0954_km; bench.volume_vs_A1.A4_s1.frac_rows_smaller_than_A1 -->

**Table 6b.** Sharpness by regime at 0.954: median log det (A4 seed mean +- std, and v2
as a diagonal), and median half-widths R / S / W in km (A4 seed mean, and v2's own
quantiles).

| regime | rows | A4 log det | v2-diag log det | A4 half-width | v2 own-quantile half-width |
|---|---:|---:|---:|---|---|
| leo_low | 6,456 | 3.78 +- 0.13 | 8.28 | 1.23 / 61.8 / 0.60 | 3.47 / 95.9 / 0.66 |
| leo_mid | 4,146 | -3.84 +- 0.10 | 0.12 | 0.30 / 8.2 / 0.26 | 0.56 / 20.3 / 0.37 |
| leo_high | 1,390 | -9.64 +- 0.20 | -4.71 | 0.23 / 2.0 / 0.17 | 0.26 / 2.3 / 0.22 |
| meo | 36 | 0.12 +- 0.45 | 55.16 | 0.90 / 9.1 / 0.34 | 2.53 / 21.1 / 0.23 |
| **geo** | 402 | **11.39 +- 0.58** | **9.67** | **2.86 / 31.0 / 7.74** | **2.89 / 22.2 / 7.15** |

**GEO is a negative result.** There PI-GAT is *less* sharp than v2: its median log det
is 1.7 higher, about 2.4x the ellipsoid volume, and its along-track half-width is 40%
wider. It is also further above nominal (joint 0.984 +- 0.004 against v2's 0.975).
So on GEO it is wider without being better calibrated. Overall, 8% of test rows get
a larger PI-GAT ellipsoid than v2's (`frac_rows_smaller_than_A1` = 0.919 for
production). The sharpness claims in this report are therefore claims about the LEO
regimes, which hold 97% of test rows. MEO is too thin to read.

### 6.6 Coverage by catalog context size: the main weakness

<!-- source: eval.txt Table 6 (bucket rows); eval.json bench.bootstrap.joint_coverage_0954_by_group.by_bucket.<b>; backend/ml_artifacts/pigat_report.json coverage_by_group.by_bucket.<b>.{pigat_marginal_0954,v2_marginal_0954,pigat_median_logdet_0954}; val figure: pigat-design.md 6.1 audit -->

**Table 8.** Joint coverage at 0.954 by the number of context nodes on the query's
snapshot day.

| context | rows | objects | A4_s1 | A4 (seed mean) | A7_s1 (isolated) | A1 v2-diag | A4_s1 median log det |
|---|---:|---:|---|---|---|---|---:|
| empty | 92 | 54 | 0.924 [0.853, 0.978] | 0.938 [0.876, 0.985] | 0.924 [0.853, 0.978] | 0.957 [0.898, 1.000] | -7.98 |
| **< 1k** | 3,319 | 230 | **0.910 [0.881, 0.935]** | 0.911 [0.884, 0.933] | 0.911 [0.891, 0.930] | 0.943 [0.921, 0.963] | -7.54 |
| 1k-10k | 5,700 | 3,105 | 0.962 [0.956, 0.967] | 0.961 [0.956, 0.966] | 0.966 [0.960, 0.971] | 0.963 [0.957, 0.968] | 6.33 |
| >= 10k | 3,319 | 3,319 | 0.957 [0.950, 0.963] | 0.958 [0.952, 0.964] | 0.951 [0.944, 0.959] | 0.947 [0.938, 0.954] | 0.39 |

On days with fewer than 1,000 catalog objects, PI-GAT's 95.4% ellipsoid covers 0.910.
The CI excludes 0.954, and the shortfall is worst along-track (marginal S 0.907). On
val the same bucket was 0.933 [0.900, 0.960], which the 6.1 audit could not separate
from nominal. Test confirms the concern. The isolated evaluation (A7) undercovers
there just as much, so the graph is not the cause. The model is very sharp on those
days (median log det -7.5) and too confident. v2-diagonal also sits below nominal in
that bucket (0.943), but its CI includes 0.954. The 1k-10k bucket overcovers (0.962).
The conformal layer is Mondrian by regime only, so it cannot correct a miscalibration
that is conditional on context size. A Mondrian partition by context bucket is the
obvious next step and was not done.

### 6.7 Learned correlation and the drag latent

<!-- source: eval.txt Table 9; eval.json bench.arms.A4.agg["correlation_median.<regime>.<RS|RW|SW>", "dT_K.<T>.<p>"]; bench.per_seed.<run>.dT_abs_max_K -->

**Table 9.** Median learned correlation by regime (A4, seed mean +- std) and the dT
distribution by type.

| regime | RS | RW | SW | 90th pct of abs RS |
|---|---|---|---|---|
| _global | -0.178 +- 0.012 | 0.045 +- 0.027 | 0.046 +- 0.008 | 0.920 |
| leo_low | -0.274 +- 0.012 | 0.201 +- 0.035 | 0.086 +- 0.019 | 0.967 |
| leo_mid | -0.108 +- 0.022 | -0.186 +- 0.031 | 0.016 +- 0.007 | 0.578 |
| leo_high | -0.065 +- 0.007 | -0.026 +- 0.112 | -0.014 +- 0.018 | 0.383 |
| meo | -0.090 +- 0.121 | -0.237 +- 0.018 | -0.032 +- 0.054 | 0.371 |
| geo | -0.334 +- 0.007 | 0.119 +- 0.020 | -0.005 +- 0.018 | 0.553 |

| dT (K) | p10 | p50 | p90 |
|---|---|---|---|
| PAY | -21.1 +- 2.0 | -1.2 +- 0.8 | 10.3 +- 1.3 |
| DEB | -35.6 +- 1.6 | -0.2 +- 0.8 | 17.9 +- 1.9 |

The radial/along-track correlation is negative in every regime and strongest in low
LEO, where 10% of rows have |RS| above 0.967. The sign is consistent with the
Keplerian coupling, in which a persistent radial offset accumulates along-track error
of the opposite sign (`S' = -kappa n R`). The physics audit nevertheless found that
this coupling does not fit the labels' means (pigat-design.md 6.1), so we do not claim
it as the cause. The dT latent is used only when physics is on. Its largest |dT|
on test is 91-110 K for the A4 seeds and 7-10 K for A3, where only the prior acts on
it. Debris gets a wider dT spread than payloads. The physics audit's further reading,
that dT mostly cancels the forcing, was made on val and is not re-measured here.

### 6.8 Mean correction and NLL

<!-- source: eval.txt Tables 4 and 5; eval.json bench.arms.A0.{rmse_km,medabs_km}; bench.arms.<arm>.agg["mean_correction.rmse_corrected_km.<C>"]; bench.arms.<arm>.agg["uncorrected.nll_anchor.{mean,median,trimmed_mean_1pct}"], ["nll_raw.median"] -->

**Table 10.** Mean-correction RMSE in km (R / S / W). The learned mean is *off* by
default.

| | RMSE R / S / W | median abs residual R / S / W |
|---|---|---|
| A0 SGP4 (mu = 0) | 12.699 / 181.321 / 1.883 | 0.214 / 5.251 / 0.161 |
| A3 | 12.441 +- 0.044 / 162.7 +- 5.9 / 1.743 +- 0.011 | 0.110 / 3.498 / 0.074 |
| A4 | 12.535 +- 0.024 / 166.1 +- 1.0 / 1.756 +- 0.004 | 0.150 / 3.512 / 0.076 |
| A5 | 12.383 +- 0.006 / 164.5 +- 0.6 / 1.746 +- 0.018 | 0.137 / 3.507 / 0.070 |

The RMSE is dominated by a heavy tail: 181 km RMSE against a 5.3 km median
along-track. The learned mean barely moves it (-8% along-track for A4) but cuts the
median absolute along-track error by a third (5.25 -> 3.51 km). With the correction
on (the *corrected* set), A4's joint coverage at 0.954 is 0.948 +- 0.003 and its
median log det is -0.650 +- 0.038, sharper than the uncorrected 0.254. We do not
enable the correction by default. It changes positions, not just uncertainty, and
the frozen screening code finds candidates and refines TCA with unshifted SGP4
positions. An event whose corrected miss is inside the screening threshold but whose
SGP4 miss is outside is therefore never found. Two post-review fixes make the
opt-in path coherent where it can be. First, `pc_band` reports `miss_km` as the SGP4
miss, matching the stored geometry, and the corrected miss separately as
`miss_corrected_km` (before, the stored `miss_km` disagreed with the event's own
geometry by up to about 47 km). Second, the shift is applied in the RSW frame of
the corrected state, the frame the labels were built in, not of the predicted
state. The old approximation left a radial error of up to 2.1 km for along-track
means near 100 km.

The median NLL at the anchor covariance is 4.032 +- 0.022 for A4 against v2-diag's
5.543. Mean NLLs are not ranked, because a few rows dominate them: for A1 the mean is
8.6e45, and for A4 it is 22.5 +- 5.5.

### 6.9 Cross-object residual correlation (a proposal claim)

The proposal motivating the graph claimed that the errors of nearby objects are
correlated. We test it directly on residuals normalised by A4_s1's uncorrected sd,
using pairs of rows from different objects in the same snapshot:

- **co-shell:** one object is a shell-kNN neighbour of the other's query.
- **conjunction:** the same, through a conjunction edge.
- **random:** random same-snapshot pairs, either any regime or the same regime.

The statistic is the rank (uniform-score) correlation of the symmetrised pair sample,
with a snapshot-day bootstrap (1,000 reps). Only 44 test snapshot days contain
co-shell pairs, and one day (snapshot 98) holds 31% of the test co-shell pairs and
54% of the conjunction pairs. The same object pairs also recur across days (11,576
co-shell pairs come from 4,859 distinct object pairs). These percentile CIs are
therefore unreliable as well as wide, and several point estimates sit at a CI edge.

<!-- source: eval.txt Table 11 (test, all); eval.json bench.cross_correlation.test.stats.pigat_uncorrected_sd.<C>.<kind>.{n,rank,pearson}.{point,lo,hi}; ...co_shell_minus_random_same_snapshot_regime_rank; bench.cross_correlation.test.bootstrap; pair concentration recomputed from graph_dataset.npz metadata (review finding method-F3) -->

**Table 11.** Test split, all pairs.

| component | co-shell rank (n 11,576) | conjunction rank (n 6,233) | random same-regime rank (n 57,880) | co-shell minus random same-regime | co-shell Pearson |
|---|---|---|---|---|---|
| R | +0.338 [0.127, 0.413] | +0.026 [-0.011, 0.045] | +0.067 [0.008, 0.081] | **+0.270 [0.115, 0.336]** | +0.094 [0.052, 0.203] |
| S | +0.309 [0.039, 0.395] | +0.196 [-0.008, 0.216] | +0.143 [0.031, 0.179] | **+0.166 [0.001, 0.276]** | +0.067 [-0.057, 0.147] |
| W | +0.358 [0.124, 0.444] | +0.139 [-0.062, 0.162] | +0.090 [0.016, 0.111] | **+0.268 [0.097, 0.337]** | +0.276 [0.101, 0.363] |

Residuals of co-shell neighbours are positively rank-correlated beyond what same-day,
same-regime pairs share: +0.27 in R and W and +0.17 in S, where the S lower bound sits
just above 0. The cal split and test+cal give similar co-shell excesses (R +0.26,
S +0.17-0.18, W +0.26-0.27), but on cal alone the S interval includes 0
(`eval.txt` Table 11). In R and S the Pearson correlation is much smaller, so the
dependence lives in the body of the distribution, not in the large errors. W is the
exception, with Pearson +0.28.

**This is mostly not same-time correlation.** Table 11 pairs rows of the same
snapshot, but that alone does not show the errors happen *together*. The review's
control (post-benchmark, on cal, `training/review_checks.py`) keeps each pair's first
row and swaps the partner's residual for that partner object's own residual from a
snapshot at least 3 days away:

<!-- source: data/training/pigat_runs/review_checks.json cal_time_control.<kind>.<C>.{same_snapshot,partner_other_snapshot}, .n_pairs, .n_swapped -->

**Table 11b.** Cal split, A4_s1, rank correlation: same snapshot vs partner from a
snapshot >= 3 days away.

| pairs | n (swapped) | R same / other | S same / other | W same / other |
|---|---:|---|---|---|
| co-shell | 9,370 (9,128) | +0.316 / +0.295 | +0.330 / +0.155 | +0.374 / +0.362 |
| random same-regime | 46,850 (45,565) | +0.054 / +0.048 | +0.150 / +0.070 | +0.115 / +0.123 |
| conjunction | 6,262 (5,973) | +0.005 / +0.014 | +0.209 / +0.063 | +0.089 / +0.122 |

In R and W the co-shell correlation survives the swap almost unchanged. It is
similarity between similar orbits, which behave alike on any day, not errors that
co-occur. Only along-track (S) has a same-time component, and that is largely a
day-wide effect: random same-regime pairs lose about half their S correlation in the
swap too. The proposal's claim, that the errors of nearby objects are correlated *at
the same time*, is therefore not confirmed in that form. What is confirmed is
static similarity in R and W, plus a same-day along-track component that is mostly
shared by all objects of a regime.

**Conjunction (crossing) pairs.** Their correlation is not distinguishable from 0 on
test alone: R +0.03, S +0.20, W +0.14, all with CIs that include 0. In S it is
positive on cal (+0.21 [0.05, 0.22]) and on test+cal (+0.199 [0.017, 0.208]), and W
is positive on cal (+0.09 [0.03, 0.12]). No conjunction-minus-random difference was
computed, so "comparable to random" is untested. The S correlation also drops from
+0.21 to +0.06 in the swap, so most of it is the same day-wide effect. The model does
not use cross-object covariance in Pc. Each object's covariance is predicted
separately.

### 6.10 Downstream: FLOCK 4G-15 vs STARLINK (the planner's refusal case)

This is the repository's worked differential-drag example. It uses the real event
FLOCK 4G-15 (62678) vs STARLINK (57077) with TCA 2026-07-29 16:16:39 UTC, and planning
is pinned to 2026-07-27 12:00 UTC. Under v2 the planner refuses: a 39.37 km best
displacement is smaller than the 63.4 km combined along-track sigma. The campaign
code ran unmodified, in three conditions: (a) an empty scratch database, which is the
backend test's condition; (b) a scratch copy of `data/ocw.sqlite3`, with catalog
context and real weather; (c) the same copy with context off.

<!-- source: eval.txt FLOCK block; eval.json downstream.flock.runs.<run>.sigmas.{context_mode, bands.nominal.{sigma_asset_km, sigma_object_km, combined_alongtrack_marginal_km, combined_alongtrack_joint_cov_km, combined_projected_on_asset_alongtrack_km}, event.pc}; downstream.flock.runs.<run>.planner.{status, detail.sigma_alongtrack_combined_km, sigma_alongtrack_combined_km, pc_before, pc_after, displacement_km} -->

**Table 12.** Nominal sigmas at the refined TCA and planner outcome.

| run | context | sigma_S asset / object (km) | combined along-track: marginal / joint-cov S / projected (km) | screening Pc | planner | planner combined sigma (km) |
|---|---|---|---|---|---|---|
| (a) v2 | - | 53.52 / 31.20 | 61.95 / - / 53.53 | 7.22e-07 | infeasible | 63.40 |
| (a) PI-GAT | isolated | 63.14 / 28.13 | 69.12 / 50.87 / 46.47 | 1.82e-06 | infeasible | 70.42 |
| (b) v2 | - | 53.52 / 31.20 | 61.95 / - / 53.53 | 7.22e-07 | infeasible | 63.52 |
| **(b) PI-GAT** | **catalog_graph** | **18.77 / 20.56** | **27.84 / 20.94 / 14.13** | 6.83e-06 | **certified** | **31.17** |
| (c) PI-GAT | isolated (context off) | 41.97 / 16.49 | 45.09 / 33.19 / 30.90 | 4.10e-06 | infeasible | 47.22 |

With catalog context, PI-GAT's combined along-track sigma is less than half of v2's,
and the planner certifies the plan. It displaces the asset +39.44 km
(1-sigma 14.02 km), against a combined sigma of 31.17 km. At the time of this run the
planner saw diagonal bands (since fixed; see below), and its sigma includes the campaign's own prediction error. Its
baseline Pc rises from 7.22e-07 (v2) to 3.77e-06, because a smaller covariance at a
1.23 km miss gives a higher Pc, and the plan lowers it to 1.42e-06. Without context
(a, c), PI-GAT refuses as v2 does. The "screening Pc" column is the screening
chain's nominal Pc at the refined TCA. For PI-GAT it uses the full 3x3 covariances,
which is why it differs from the planner's diagonal baseline (6.83e-06 vs
3.77e-06).

This is one event, and it has no ground truth. Whether the certification is right
depends on whether PI-GAT's calibration holds for these two 3-day-old payload TLEs.
That cannot be checked for one pair. In aggregate, payload coverage at 0.954 is
0.945 [0.935, 0.953] (Table 6), slightly under nominal.

**Both objects are in-sample.** FLOCK 4G-15 (62678) is a *fit* object, and the
demo's asset TLE (epoch 26207.48166227) is the reference (label) TLE of two of its
fit rows. STARLINK 57077 is a *val* object, part of the data used for selection. v2
also trained on both (its fit split is fit + val), so the comparison is symmetric.
But neither model's certify or refuse decision here is out-of-sample. An
out-of-sample downstream check would need an event between test-split objects.

**The planner now uses PI-GAT's full covariance (2026-12-02).** Table 12 is the
frozen benchmark record. At that time the planner's wrapper rebuilt each band from
the marginal sigmas. That dropped `cov_*`, so its Pc was diagonal, and it also
dropped `mean_rsw_km`, so with the mean correction on, its sigmas came from the
*corrected* conformal set without the shift that set assumes. The wrapper now passes
the whole band through. It adds the campaign's displacement variance to the asset's
along-track (S-S) entry, exactly as it already inflated the marginal sigma, and
leaves every correlation term as the model gave it. A v2 band has neither key, so v2
planning is unchanged. Re-measured on the same frozen-clock screening as Section 6.12
(2,240 PI-GAT events):

<!-- source: data/training/pigat_runs/pc_fix_checks.json planner_consistency.*, planner_old_wrapper.{flock,plans}, planner_new_wrapper.{flock,plans} -->

- **Planner Pc vs screening Pc for the same event.** Before, over the 434 events with
  screening Pc > 1e-12, the planner's baseline differed from screening's by a median
  factor of 1.37 (5-95%: 0.26x to 1,957x; worst 1.1e5x). 63% were off by more than
  2x and 28% by more than 10x. Now the baseline is bit-identical to screening on all
  2,240 events (Pc, both band ends, miss).
- **The README case (b)** still certifies. Its baseline is now the screening Pc,
  6.83e-06 (was 3.77e-06), and the plan lowers it to 1.38e-06 (pessimistic 4.87e-06;
  before, 1.42e-06 / 3.09e-06). Cases (a) and (c) still refuse, on the
  combined-sigma test, which uses marginal sigmas and is unchanged.
- **The 15 closest FLOCK 4G-15 events of the screening.** The old wrapper certified
  two plans; the new one certifies one. The difference is the event against 59336
  (miss 1.68 km). The old wrapper certified a schedule whose worst-case Pc was
  2.6e-07. That is 18x the event's actual Pc (1.44e-08), but it looked like a
  reduction against the diagonal baseline of 3.5e-07, which was 24x too high. Under
  the full covariance every schedule for that event raises Pc, and the planner
  refuses (`pc_increased`). The other certified event (58095) still certifies: Pc
  1.21e-05 to 6.6e-07, pessimistic 6.2e-06.
- **Mean correction.** With `OCW_PIGAT_MEAN_CORRECTION=true` the planner now applies
  the same shift as screening, so campaign Pc is consistent with the corrected
  tables. The correction stays off by default for the screening reasons in
  Section 6.8.
The backend test `test_end_to_end_plan_against_a_real_screened_event` runs under the
default v2 on an empty database, so it still skips (at `test_campaign.py:409`) with
v2's refusal reason. Under PI-GAT in the same condition it would refuse too, because
there is no context. The test therefore cannot reach its certified-path assertions
with this event under either model.

### 6.11 Downstream: Iridium 33 / Cosmos 2251 replay

<!-- source: eval.txt Iridium block; eval.json downstream.replay.{quantile,pigat}.{n_points,peak_pc,peak_at,peak_miss_km,context_modes,weather_defaulted_all}; downstream.replay.paired.{pc_ratio_pigat_over_v2,combined_alongtrack_sigma_ratio}; downstream.replay.stored_replay_points -->

The 2009 replay was re-run in memory on a database copy. No replay table was written.

| | points | peak Pc | at | miss at peak | context | weather |
|---|---:|---:|---|---:|---|---|
| v2 | 103 | 5.07e-04 | 2009-02-09 18:49:39 | 1.119 km | - | observed |
| PI-GAT | 103 | 3.36e-04 | 2009-02-09 18:49:39 | 1.119 km | isolated | **defaulted** |

Both models put the peak at the last update and cross the 1e-4 alert gate there.
PI-GAT's per-point Pc is lower: the median ratio is 0.094 (p10 0.068, p90 0.328). Its
combined along-track sigma is wider, with a median ratio of 1.70 (p10 0.84,
p90 2.49). **This comparison is out of distribution for PI-GAT and is flagged as
such.** There is no 2009 catalog (so it runs isolated) and no 2009 space weather in
the database (so weather is defaulted). Because `replay_tles` is never read for
features, every query also has `has_prev = 0`. A real 2009 TLE would have had a
predecessor. The stored `replay_points` were computed with an older v2 (trained
2026-07-16) and differ from the current v2 by up to a relative Pc factor of 6.1. They
were left untouched.

### 6.12 Integration finding: a Pc branch that PI-GAT exposed (fixed 2026-12-02)

This branch is outside PI-GAT, but it changed how PI-GAT's Pc had to be read.
`pc_2d` had a near-deterministic shortcut, used when the Mahalanobis-squared miss
`v > 1000` or `u = R^2/(sigma_x sigma_y) > 1000`. It returned
`Phi((R - d)/sigma_r)`, where `sigma_r` is the plane sigma along the miss direction.
That is the mass of the whole half-plane beyond the disk's nearest edge, which
approximates the disk's mass only when the disk is large against the covariance. For
a thin, tilted encounter ellipse, the miss can be many sigma out along the minor
axis while `sigma_r` is about 20 km. The branch then returned Pc ~ 0.15 at a 20 km
miss, where the integral of the same Gaussian over the disk is about 1e-220.

**The fix.** Outside the series' range, `pc_2d` now integrates the disk directly,
in both `backend/app/astro/pc.py` and its flight mirror
`fsw/fsw-core/src/conjunction.rs`. In the principal frame, the minor-axis chord
integral is closed-form (normal-CDF differences, written without cancellation in
either tail) and the major-axis integral uses `a = ma + R sin t`. The domain is cut
to where the integrand can exceed `exp(-38^2/2)`, and the integration is globally
adaptive Gauss-Kronrod 7/15 over at most 64 panels. Every bound is fixed, so the same
code runs onboard. It was validated against an independent brute-force polar
integral on 35 geometries (isotropic cases against the exact Rice integral, needles,
far tails, disks larger than the covariance), all within 1e-3 in log Pc, and against
a refined strip integral to 13 digits on the one geometry the brute force could not
resolve. Chan's series is kept where it applies: on real events it agrees with the
exact integral to within 0.4% wherever Pc > 1e-8, even at the 35-74 aspect ratios
of PI-GAT's encounter ellipses.

**A second, smaller defect found while verifying.** Chan's tail recurrence
`P[X > k] = P[X > k-1] - pmf(k)` cancels when `u` is small. With large `v` the
Poisson weights amplified the residue into a fake Pc: up to 5e-20 where the truth was
below 1e-60, and up to 1e9x too high between 1e-30 and 1e-12. That is never near an
alert, but it meant small reported Pc values were noise. The tail is now summed
directly while it is small (both implementations). The flight parity cases moved in
the 16th digit. Phase 4 is unchanged: formulation parity 2.25e-13, f32 cost 3.0e-4.

<!-- source: data/training/pigat_runs/pc_fix_checks.json screening.<model>.{events,old_*,new_*,max_*} -->

**Effect on a full screening.** A frozen-clock screening (2026-07-27 12:00 UTC, all 10
watchlist assets, a fresh table so that every event is recomputed) gave 2,240 events
under each model:

| model | events taking the branch (nominal) | old shortcut: nominal Pc >= 1e-4 | old: any band end >= 1e-4 | fixed: any band end >= 1e-4 | largest fixed Pc (any end) |
|---|---:|---:|---:|---:|---:|
| v2 | 303 | 6 | 64 | **0** | 2.0e-5 |
| PI-GAT | 669 | 117 | 123 | **0** | 5.6e-5 |

Every Pc >= 1e-4 under either model was the artifact, at misses of 8 km and more.
PI-GAT's correlated, thinner ellipses sent more than twice as many events into the
branch, which is why it suffered most. The earlier integration run (pigat-design.md
7.1: 1,078 events, 44 PI-GAT and 1 + 26 v2 artifacts) used a smaller asset set, and
its output was not saved. The numbers above replace it and are persisted.

### 6.13 Checks

<!-- source: eval.txt "Checks" and "v2 reproduction" lines; eval.json bench.checks, bench.serving_parity, bench.arms.A1.reproduction, hash_guard.checks -->

- **Frozen-file hash guard.** 26 files (production artifact, all run JSONs,
  summary.json, the v2 artifact) were unchanged at all three checks.
- **Golden-vector parity.** The worst relative error across 15 loaded models was 0.0.
  Each model's cal forward reproduced its stored conformal tables to a worst relative
  4.6e-5.
- **Serving parity (numpy vs torch, production, test).** Max |dmu|/sd 1.7e-5, max
  relative Sigma diagonal 5.7e-6, and 0 rows whose 0.954 coverage decision differs.
  Median log det 0.2276527 (numpy) vs 0.2276532 (torch).
- **v2 reproduction.** v2's own stored test metrics were recomputed, with worst
  |diff| 0.0 (refit) and 4.4e-5 (served, rounded coefficients).
- **Resources.** Peak GPU memory was 552.7 MB on cuda:0, and the benchmark stage took
  183.7 s.

---

## 7. Discussion

**What worked.**

- **Sharpness at the same coverage.** A per-TLE full covariance, calibrated by a
  joint Mahalanobis conformal layer, gives intervals much sharper than v2's at matched
  coverage. Coverage is statistically indistinguishable from v2's: joint, -0.006
  [-0.015, +0.002]; marginal, 0.954 / 0.949 / 0.947 against v2's
  0.955 / 0.947 / 0.947. This is the one result that survives the post-review day
  clustering check (Section 6.0). It holds in LEO; on GEO PI-GAT is wider than v2
  (Table 6b), and 8% of rows overall get a larger ellipsoid.
- **Narrower along-track widths.** The along-track 95.4% median half-width falls from
  35.2 to 19.8 km. Along-track is the axis that limits the drag planner, and on the
  repository's own worked example the planner moves from refusal to certification
  with catalog context.
- **Debris calibration.** The model also fixes v2's overcoverage on debris, because
  object type and element rates are inputs.

**What the graph is worth: not established.** Relative to an MLP on the same features
(-0.29) and to the same weights without edges (-0.28), the pooled object-bootstrap
CIs exclude 0. But the two ablations are not independent corroboration (A7 is A4's
own weights, and the MLP hit its epoch cap in 2 of 3 seeds). Almost all of the gap
comes from the two snapshot days of the 1k-10k bucket. On days with a full catalog
as context, which is what live serving looks like, the edge-free mode is slightly
sharper. And with day clustering on val the intervals include 0 (Section 6.0). Even
taken at face value, the graph would account for about 4% of the 6.8 improvement
over v2. The co-shell residual correlation (Section 6.9) was meant to supply a
mechanism. It turns out to be mostly static similarity of similar orbits, not
simultaneous error, so it offers a weaker one. Conjunction pairs show no correlation
distinguishable from 0 on test. Adding conjunction edges had no reliable effect: the
seed spread matches the test difference, and on val the paired statistic has the
opposite sign.

**What did not work.**

- **Physics residuals: a negative result, stated plainly.** The secular CW /
  Schweighart-Sedwick residuals and the drag forcing reduce their own residuals by
  half or more. They do not improve coverage, sharpness (+0.021 [-0.034, +0.084] in
  median log det) or the median NLL, on val or on test. On the mean correction the
  no-physics arm is slightly *better* radially (RMSE 12.44 +- 0.04 vs 12.54 +- 0.02 km
  on test; 11.94 vs 12.03 km on val). The production model was still
  pre-registered as A4, and it keeps the physics terms, because swapping to A3 after seeing these results would be a post-hoc
  selection. The likely reasons, which we have not tested: the labels are dominated
  by short-period and fit-noise terms that the secular equations deliberately exclude;
  the TLE "truth" carries its own error; and the learned dT can absorb the forcing.
  Physics constraints on the *mean* of an error whose median is 5 km along-track and
  whose RMSE is 181 km have little to bite on.
- **Small-catalog days.** On snapshot days with fewer than 1,000 catalog objects, the
  model undercovers (0.910). This is a conditional-coverage failure, and the
  regime-only Mondrian partition cannot see it.
- **Test is slightly under nominal everywhere, as a point estimate.** Every neural arm
  covers 0.947-0.949 at 0.954 on test, against 0.956-0.960 on val. For A4 the
  object-bootstrap CI, [0.9386, 0.9538], stops 0.0002 short of 0.954. Object-only
  CIs are too narrow (Section 6.0), so the shortfall (about 0.7 points) is not shown
  to be real.
- **GEO.** PI-GAT is less sharp than v2 there (about 2.4x the volume) and overcovers
  more (Table 6b).

**Neutral results.**

- **Learned correlation.** It helps sharpness modestly (-0.11 in median log det
  against a diagonal head) at the same coverage. On val it is the only ablation gap
  in A4's favour that survives day clustering, on the row-paired statistic
  (-0.24 [-0.36, -0.06]).
- **The mean correction.** It halves the median cross-track residual and cuts the
  median along-track residual by a third, but barely moves the RMSE. It stays off by
  default.

---

## 8. Limitations

- **No new data.** Everything is trained on one 3.4-month archive (2026-04-17 ..
  2026-07-28) assembled for $0 from CelesTrak. Space-Track was not used. Many objects
  contribute only a few pairs (about 3.5 per test object: 12,430 rows / 3,552
  objects), and rows within an object are correlated. The conformal guarantee is
  best read as marginal over objects.
- **Uneven snapshot days.** About 70% of rows sit on three snapshot days, and only 44
  test days contain co-shell pairs. Snapshot-level conclusions (Section 6.9) rest on
  few clusters.
- **Test CIs are object-clustered only.** Residuals are correlated within a day, so
  every test CI is too narrow, and the ablation CIs most of all. A day-clustered test
  CI would need a second test pass. The val re-check (Section 6.0) is the substitute,
  with v2 in-sample there. Nothing on test was re-checked with day clustering.
- **Shared days, not a time split.** Fit, cal and test objects share snapshot days,
  and weather identifies the day. PI-GAT can learn day-level error levels that v2's
  inputs cannot see, which favours PI-GAT in the comparison by an amount we did not
  measure. A time-blocked split is the decisive check and was not run.
- **Conditional on no detected maneuver**, exactly as v2.
- **Conditional coverage.** It is calibrated per regime only. It undercovers on small
  catalog days (0.910 at 0.954 on test, 85 days). As point estimates it overcovers on
  1k-10k days (0.962, 2 days) and on GEO (0.984). MEO (36 test rows) and GEO
  (402 rows) are thinly sampled.
- **GEO is worse than v2** in sharpness (about 2.4x the ellipsoid volume, 40% wider
  along-track), as well as overcovering more.
- **JSON + numpy, not ONNX.** This was a deliberate choice: the runtime has no ML
  dependency beyond numpy. The cost is a hand-written forward pass, guarded by golden
  vectors and the parity checks.
- **The campaign's combined-sigma test is still marginal.** Since 2026-12-02 the
  planner scores Pc with PI-GAT's full covariance and mean, identical to screening
  (Section 6.10). Its certification test 2 ("displacement exceeds the combined
  along-track sigma") still uses the marginal S sigmas, the conservative choice. A
  projected, correlation-aware sigma would be smaller and would certify more plans.
- **The FLOCK demonstration is in-sample** for both models (Section 6.10).
- **Conjunction edges are ablation-only.** They cannot be served, since screening
  never computes secondaries' own conjunctions, and they had no reliable effect.
- **Replay runs out of distribution.** It is isolated, with default weather and no
  previous-TLE rates. The 2009 comparison is illustrative, not evidence.
- **Screening cost.** A cold catalog context costs about 8 s per snapshot day
  (18.6k nodes). A real full screening took about 3.5x v2's wall time (220 s vs 63 s)
  after the cache fix, because events span many epoch days and the frozen
  `screening.py` cannot group them.
- **Pc near the series' limits.** The near-deterministic shortcut that inflated Pc on
  thin, tilted ellipses was replaced by direct integration (Section 6.12). Chan's
  series remains an equal-area approximation for anisotropic covariance. On real
  events it is within 0.4% wherever Pc > 1e-8, but it is not exact.
- **`lo` wider than `nominal`** in 6 of 24 served tables as a joint covariance,
  including the default serving tables, and in 15 of 24 on at least one marginal
  sigma (Section 6.4). The band ends are not ordered.
- **Opt-in.** The default model remains v2 (`quantile`). Making PI-GAT the default is
  an owner decision and was not made here.

### Deviations from the original proposal

The design contract records each of these. They are listed here so that no reader
mistakes the shipped system for the proposal:

<!-- source: docs/pigat-design.md sections 0, 2 (conjunction edges), 3 (params, Cholesky), 4 (L_J2, beta), 6.1 (sweep winner); training/physics_loss.py ss_coefficients / secular_coefficients; summary.json final_hp.huber_delta -->

| proposal | as built | why |
|---|---|---|
| ONNX export / onnxruntime | JSON weights + numpy forward | keeps the runtime free of any non-numpy ML dependency |
| 300k-800k parameters | 130,603 (d = 64, 4 heads, 3 layers) | about 60k pairs would overfit a larger model |
| separate `L_J2` penalty | J2 enters as the Schweighart-Sedwick `c != 1` in both secular coefficients (`kappa(c)`, `beta(c)`); `use_j2` is the switch | one consistent linearisation; verified in `training/physics_loss.py` |
| `S'' = -3 g` drag residual | `S'' = -beta(c) g`, `beta = (5c^2 - 2)/(2 - c^2)` | the exact secular solution; 3 only at c = 1 |
| conjunction edges in the model | ablation arm A6 only | not servable; no reliable effect (seed spread as large as the test difference) |
| exported Cholesky `D L_c` | closed-form Cholesky of `Sigma` including `eps I` | `D L_c` does not factor the matrix the NLL uses |
| plain Gaussian NLL | Huber-capped Mahalanobis NLL (delta 3) | chosen on val by the pre-registered sweep |
| graph and MLP via torch_geometric | about 40 lines of scatter ops | no extra dependency |

---

## 9. Reproducibility

**Environment.** Python from `backend/.venv`, torch 2.14.1+cu126, an NVIDIA RTX 3050 Ti
Laptop GPU (4 GB), Windows. Training-only dependencies are in
`training/requirements-pigat.txt`. The backend never imports torch.

**Run order** (from the repository root):

```bash
backend/.venv/Scripts/python.exe -m pip install -r training/requirements-pigat.txt

# 0. inputs (already present; v2's, frozen): data/training/error_dataset.csv
#    (67,909 pairs) and backend/ml_artifacts/{uncertainty,anomaly}_model.json

# 1. graph dataset -> data/training/graph_dataset.npz (asserts the CSV's 67,909 rows)
backend/.venv/Scripts/python.exe training/build_graph_dataset.py --device cuda

# 2. optional end-to-end smoke test of the trainer seams
backend/.venv/Scripts/python.exe training/smoke_pigat.py --device cuda:0

# 3. sweep -> seeds -> select (validation only; writes data/training/pigat_runs/*.json,
#    summary.json and backend/ml_artifacts/pigat_model.json). Exits if CUDA is absent.
backend/.venv/Scripts/python.exe training/train_pigat.py all --device cuda:0

# 4. dry run of the evaluator on val (reads no test row, writes only to --out-dir)
backend/.venv/Scripts/python.exe training/eval_pigat.py all --split val --reps 300 \
    --out-dir <scratch>/eval/dry --scratch <scratch>/eval/db

# 5. the test benchmark: run ONCE, after everything above is frozen
backend/.venv/Scripts/python.exe training/eval_pigat.py all --split test --scratch <scratch>/eval/db

# 6. post-review checks on val / cal (reads no test row; writes
#    data/training/pigat_runs/review_checks.json; Section 6.0, Table 11b)
backend/.venv/Scripts/python.exe training/review_checks.py --device cuda:0

# 7. tests
cd backend  && .venv/Scripts/python.exe -m pytest tests -q
cd training && ../backend/.venv/Scripts/python.exe -m pytest tests -q
```

`--scratch` is where the evaluator copies `data/ocw.sqlite3` for the downstream runs.
The live database and the replay tables are never written. On 2026-11-30, after the
benchmark, the backend suite gave 164 passed, 1 skipped (the campaign end-to-end test,
Section 6.10), and the training suite gave 44 passed. After the review fixes
(2026-12-02) the backend suite gives 183 passed, 1 skipped, and the training suite,
which CI now runs on a CPU torch wheel, gives 44 passed.

**Determinism.** CUDA `index_add` / `scatter_reduce` use atomics, so a rerun of a seed
is close but not bit-identical. That is why the sweep cell c3 did not replicate
(Section 5). Two seed runs were resumed from checkpoint (A5_s0 after epoch 48, A6_s2
after epoch 47). Their caches were independently checked to hold 0 test rows.

**What is committed and what is not.** Committed:

- `backend/ml_artifacts/pigat_model.json`
- `backend/ml_artifacts/pigat_report.json`, the compact explorer payload
- the records that cannot be regenerated, in `data/training/pigat_runs/`:
  - the selection record (`summary.json`, `train.log`)
  - the one-shot test record (`eval.json`, `eval.txt`, `eval.log`)
  - the post-review checks (`review_checks.json`) and the Pc-fix / planner checks
  (`pc_fix_checks.json`, Sections 6.10 and 6.12)

The test record must not be regenerated, because doing so would read the test split
a second time. Reruns of training are close but not bit-identical (see Determinism).
`.gitattributes` stores these files and the PI-GAT artifacts byte-for-byte, so the
hashes below hold on any checkout.

Not committed, and regenerable only approximately:

- `data/training/graph_dataset.npz` (93 MB; rebuilt exactly by step 1)
- the 23 per-run weight files (`A*_s*.json`, `sweep_c*.json`; about 1.5 MB each,
  32 MB in all). Their sha256 values are recorded in the committed `eval.json`
  (`hash_guard.sha256`) and in `pigat_report.json` (`provenance.run_sha256`).

**Hashes** (sha256). The first two are as recorded by the evaluator's hash guard
before the test run, and the files matched after it. `pigat_report.json` is the file
as written by the evaluator.

<!-- source: eval.json hash_guard.sha256; pigat_report.json provenance.{production_sha256,v2_sha256,run_sha256} -->

| file | sha256 |
|---|---|
| `backend/ml_artifacts/pigat_model.json` (A4_s1) | `9e2f9cd74d92fbdfec123a4ea56e2b6a223687b79ee8b4955b6f515ad5fbd167` |
| `backend/ml_artifacts/uncertainty_model.json` (v2) | `466b3890582fb07fd7fdc7c79eea74561932586321b50fb387410332b6a4e971` |
| `data/training/pigat_runs/summary.json` | `2e95c303d03fc67b45b8fa9acdfb7c79b8c080a653c1d6b01f70e263c21b6b71` |
| `data/training/pigat_runs/A4_s1.json` (not committed; its weights are the artifact above) | `0d86c8ea5379e15bd9c7cdf71fff4893f50f4247bdf6fe442b4211e78a130b72` |
| `backend/ml_artifacts/pigat_report.json` | `76d65aa3658f1dcc82ef903b2d77d56e7e08f1361a2aa1a0cf16e2ff6b0c1027` |

The hashes of all 23 run files are in `pigat_report.json` under `provenance.run_sha256`.

**Using the model.** Set `OCW_UNCERTAINTY_MODEL=pigat`. Optionally set
`OCW_PIGAT_CONTEXT=false` (isolated tables only) and `OCW_PIGAT_MEAN_CORRECTION=true`
(shift positions by the learned mean and use the corrected tables). A missing or
invalid artifact serves v2, with the reason in provenance.

---

## References

1. F. R. Hoots and R. L. Roehrich, *Spacetrack Report No. 3: Models for Propagation of
   NORAD Element Sets*, 1980.
2. D. A. Vallado, P. Crawford, R. Hujsak and T. S. Kelso, "Revisiting Spacetrack
   Report #3", AIAA 2006-6753, 2006.
3. F. K. Chan, *Spacecraft Collision Probability*, The Aerospace Press, 2008.
4. K. T. Alfriend, M. R. Akella, J. Frisbee, J. L. Foster, D.-J. Lee and M. Wilkins,
   "Probability of collision error analysis", *Space Debris* 1, 1999.
5. P. Velickovic, G. Cucurull, A. Casanova, A. Romero, P. Lio and Y. Bengio, "Graph
   Attention Networks", ICLR 2018.
6. S. Brody, U. Alon and E. Yahav, "How Attentive are Graph Attention Networks?",
   ICLR 2022.
7. W. H. Clohessy and R. S. Wiltshire, "Terminal guidance system for satellite
   rendezvous", *J. Aerospace Sciences* 27(9), 1960.
8. S. A. Schweighart and R. J. Sedwick, "High-fidelity linearized J2 model for
   satellite formation flight", *J. Guidance, Control, and Dynamics* 25(6), 2002.
9. M. Raissi, P. Perdikaris and G. E. Karniadakis, "Physics-informed neural networks",
   *J. Computational Physics* 378, 2019.
10. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*,
    Springer, 2005.
11. J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman,
    "Distribution-free predictive inference for regression", *JASA* 113, 2018.
