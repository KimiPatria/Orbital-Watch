# Learned drag-campaign policy: is it worth building?

## Protocol (written before the study ran)

**Proposal.** A learned policy (reinforcement learning, or a network imitating a dense
search) proposes drag schedules, and the existing planner certifies them. It must beat
the planner's exhaustive grid (up to 4 equal segments, 3 drag levels: at most 81
schedules per start) on speed or on quality.

**Speed.** The grid takes about a second per start time, so speed is not a case.

**Quality.** The planner models a campaign as an along-track shift of the asset's SGP4
orbit, and its uncertainty as a fixed fraction of that shift (plus a small term for
the altitude the campaign loses). So a schedule should affect the outcome only through
the displacement it delivers at closest approach. If that holds, choosing a schedule
is a one-dimensional search, and a fine scan of it is the optimum. A learned policy
could at best match that scan.

**Study** (`training/drag_study.py`). 300 synthetic flagged encounters (miss under 1
km) for the two steerable assets. Lead time 1-7 days, crossing angle 15-165 degrees,
both TLEs 0.1-1.5 days old when planning starts. Every grid schedule is scored by the
planner's own code, next to a 161-point scan of displacement (one held area from now
until closest approach).

**Decisions.**
1. *One-dimensional?* For each grid schedule, compare its worst-case Pc and verdict
   with the scan's at the same displacement. If 95% agree within 0.1 in log10 Pc, it
   is one-dimensional, and no learned policy is built.
2. *Does the grid leave anything?* Compare certification rates and best worst-case Pc,
   grid against scan. If the scan certifies more events, the grid is replaced by the
   scan. That is a deterministic, explainable search, which is what the planner's
   design asks for.

## Result (2026-12-06)

300 flagged encounters, 24,092 grid schedules (`data/training/drag_runs/study.json`,
`study.log`; summary from `training/drag_study_report.py`).

1. **Choosing a schedule is a one-dimensional problem.** Every grid schedule's worst-case
   Pc matched the scan's at the same displacement to within 0.001 in log10 (all 24,092,
   counting only those with Pc above 1e-30). No verdict differed.
2. **The grid leaves nothing on the table.** It certified exactly the encounters the fine
   scan certified: 156 of 300 (FLOCK 4G-15: 43 of 159; FLOCK 4H-22: 113 of 141). Where
   both certified, their best worst-case Pc was the same.
3. **Every refusal was physics, not search.** All 144 encounters that no schedule could
   certify failed the same test: the most displacement the vehicle could deliver was
   smaller than the pair's along-track position uncertainty.

**Decision: no learned policy is built, and the grid stays.** A policy could at best match
a search that already finds the optimum, in about a second. What limits these campaigns
is how well the two orbits are known. Sharper position uncertainty or fresher tracking
would certify more of them; no planner can.

Scope: synthetic encounters, default space weather, planning started at the TLE epoch.
The planner's later start times (the decision deadline) repeat the same one-dimensional
search at each start, so the conclusion carries over. That was not run separately.

## Follow-up: does PI-GAT's uncertainty certify more? (protocol, written before the run)

**Question.** Every refusal above was the position-uncertainty test. On the two assets,
PI-GAT's along-track sigma is about 5x smaller than v2's for FLOCK 4G-15 (3.9 against
24.8 km at a 2-day TLE age) and about the same for FLOCK 4H-22. Does serving the planner
PI-GAT certify more of the same encounters?

**Trust condition, checked before running.** A sharper model is only worth more
certifications if its sigmas still cover. PI-GAT's frozen test report
(`ml_artifacts/pigat_report.json`) gives joint 95.4% coverage of 94.7% (CI 93.9 to
95.5) in low LEO, where 4G-15 flies, and 94.0% (91.9 to 95.7) in mid LEO, where 4H-22
flies. Along-track coverage at the 68.3% level, which is what this test uses, is 66 to
70% pooled. That is close enough to use.

**Why the synthetic secondary cannot be used as is.** The secondary is a constructed
TLE (NORAD 99001) with no tracking history. PI-GAT reads each object's own history and
its catalog neighbours, so 99001 is outside what it was trained on: in a first look at 3
encounters its along-track sigma for 99001 ranged from 0.2x to 3x v2's, with no pattern.
The comparison would measure that artefact, not the asset.

**Design.** The same 300 encounters (geometry, ages and lead time from `study.json`).
Each one's secondary keeps its constructed orbit, but its uncertainty is that of a real
*proxy*: a catalog object whose orbit crosses the asset's altitude (perigee at most, and
apogee at least, the asset's mean altitude, within 25 km), drawn at random with a seed
fixed per encounter. Its latest TLE from up to 2 days before the asset's epoch is used,
at the same age the scenario gives the secondary. The proxy and its age are identical
under both models, so the comparison is paired. Both models are rerun this way (v2 with
proxies too). Run: `drag_study.py --replay study.json --proxy --model {quantile,pigat}`.

**Decision.** Primary: encounters the planner's grid certifies, v2 against PI-GAT, by
an exact McNemar test on the discordant pairs. If PI-GAT certifies more with p < 0.05,
switching campaign planning to PI-GAT is recommended (a setting; the user decides).
Otherwise it is not. Reported, but not part of the decision: results per asset, the
failing test where they disagree, and for each plan only PI-GAT certifies, the v2
worst-case Pc of that same schedule.

### Result (2026-12-07)

`training/drag_study_compare.py study_quantile_proxy.json study_pigat_proxy.json`
(`compare_proxy.log`). All 300 PI-GAT queries ran with the full catalog graph.

| | v2 certifies | PI-GAT certifies | only v2 | only PI-GAT |
|---|---|---|---|---|
| All 300 | 81 | **165** | 8 | 92 |
| FLOCK 4G-15 (159) | 26 | 85 | 0 | 59 |
| FLOCK 4H-22 (141) | 55 | 80 | 8 | 33 |

Exact McNemar p = 3e-19. **PI-GAT certifies about twice as many encounters.**

Median along-track 1-sigma at closest approach:

| | asset, v2 | asset, PI-GAT | proxy secondary, v2 | proxy secondary, PI-GAT |
|---|---|---|---|---|
| FLOCK 4G-15 | 114 km | 24 km | 99 km | 72 km |
| FLOCK 4H-22 | 21 km | 23 km | 81 km | 51 km |

- **Where the gain comes from.** On 4G-15, almost all of it is the asset's own
  uncertainty, about 5x sharper. On 4H-22 the asset is the same under both models, and
  the gain is the real secondaries, which PI-GAT puts about 35% tighter.
- **Every disagreement is the position-uncertainty test**, in both directions (92 and 8).
- **The extra plans are not riskier by v2's own reckoning.** Each of the 92 schedules
  only PI-GAT certifies was also scored by v2. Its worst-case Pc there has a median of
  8e-8, and none reaches the 1e-4 gate. v2 refuses them only because it believes the
  pair's positions are too uncertain for the displacement to count, not because its Pc
  is high.
- **The synthetic secondary misled.** With real secondaries, v2 certifies 81 encounters,
  not the 156 above. A fabricated TLE with no tracking history looks better known to v2
  than real objects do. Phase 3's answer stands (the outcome is one-dimensional, and the
  grid is optimal), but its certification rate was optimistic.

**Decision: switching campaign planning to PI-GAT is recommended.** It is not made here:
`settings.uncertainty_model` switches screening as well as the planner, so the
switch is the user's call, and a planner-only setting would be a code change.

Caveats:
- PI-GAT's test split shares snapshot days between fit and test objects, so it can
  learn day-level error levels (its report's first limitation). Its coverage at
  the 68.3% along-track level is pooled over all regimes, not per regime.
- A proxy's uncertainty is a real object's, but its geometry is not. The secondaries
  are drawn uniformly from objects that cross the asset's altitude, which is not
  weighted by how often each one actually comes close.
