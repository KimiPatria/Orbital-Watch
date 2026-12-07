# Collision-risk forecasting

## Protocol (written before any model was trained)

**Question.** Given the warnings about one encounter so far, what will its final
collision probability be, and how likely is it to end above 1e-6?

**Data.**
- *ESA* (`training/fetch_cdm_dataset.py`): ESA's Collision Avoidance Challenge,
  2015-2019 (Uriot et al., CC BY 4.0). Following the competition: an event's target
  is the risk in its last message, which must be within 1 day of closest approach.
  Inputs are the messages at least 2 days before it. Usable training events: 8,293,
  of which 66 end high-risk (log10 Pc >= -6). The official test set (2,167 events, 150
  high-risk) is scored once, at the end.
- *This system* (`training/build_ocw_histories.py`): every pass this system screened,
  re-screened with each TLE pair in force in the week before it. Test events: the 883
  whose last update is within 1 day of closest approach and which have an update at
  least 2 days before it. TLE errors put the scale far from ESA's (sigma about 55 km
  against tens of metres), so this is a transfer test, not a benchmark.

**Feature sets.**
- *Full*: every ESA message field.
- *Portable*: only quantities this system also has, and only scale-free ones: risk,
  its spread across the covariance band, Mahalanobis distance, miss distance, relative
  speed, direction of the miss, shape of the chaser's uncertainty, object type, time
  to closest approach, and changes since the previous message
  (`backend/app/ml/risk_features.py`).

**Models.** Naive (the latest risk, which the competition found hard to beat: 12 of
97 teams did). Gradient boosting on the latest message plus its changes. A causal
transformer over the whole message sequence, with and without pretraining to predict
the next message's risk on all 162,634 training messages. Each predicts the chance of
ending high-risk, and the 10/50/90% quantiles of the final risk.

**Scores.** ESA's official L = MSE_HR / F2 (lower is better; naive 0.694 on the test
set): squared error on events that end high-risk, over F2 for calling them high-risk,
with predictions below -6 clipped to -6.001. Also average precision and Brier score for
the high-risk probability, and coverage of the 10-90% interval.

**Choice.** 5-fold cross-validation over ESA's training events, L pooled over the
out-of-fold predictions. Two choices are made: the lowest L of any model (the ESA
benchmark entry), and the lowest L among portable-feature models (the one this system
can run). Each one's probability threshold for calling an event high-risk is set on the
same out-of-fold predictions. Pretraining never sees a held-out event's messages from
the last 2 days, since those contain its target.

**For this system's events,** the portable choice is run as trained on ESA. It is shown
in the app only if it ranks the 883 events by chance of ending high-risk at least as
well as their latest risk does (average precision, bootstrap over pairs of objects).

## Development results and choice (before the test set was read)

**The pre-registered decision rule failed, and was changed.** For ESA's metric each
model must give one number per event. The rule above used the forecast median for an
event called high-risk. But 63% of events end at the -30 floor, so the median sat there
even for events that ended high-risk: every model got the same squared error (1.298)
and lost badly to naive. The probability threshold grid also stopped at 0.02, above
where the best thresholds lie (high-risk endings are 0.8% of training events).

The new rule, chosen on the same out-of-fold predictions: an event is called high-risk
when the model's probability passes its threshold *or* its latest risk is already at
or above -6. It is then given its latest risk (at least -6), and otherwise -6.001. The
threshold grid now starts at 1e-4. Seven rules were compared this way, so the
development scores below are somewhat flattered.

5-fold cross-validation, 8,293 events, 66 ending high-risk (`data/training/risk_runs/cv.json`):

| model | L (lower is better) | AP of P(high) | Brier |
|---|---|---|---|
| naive (latest risk) | 0.804 | 0.125 | 0.0338 |
| transformer | 0.804 | 0.165 | 0.0074 |
| transformer, pretrained on next-warning forecasting | 0.804 | 0.144 | 0.0077 |
| gradient boosting, portable inputs | 0.778 | 0.260 | 0.0070 |
| gradient boosting + transformer, portable | 0.784 | 0.254 | 0.0070 |
| **gradient boosting, all ESA fields** | **0.769** | **0.304** | 0.0070 |

- **The transformers learned less than gradient boosting,** and pretraining did not help them.
  Neither adds any high-risk call that the latest risk does not already make.
- **No model is clearly better than naive on ESA's metric.** Against naive, L changes by
  -0.032 [-0.108, +0.010] (all fields) and -0.020 [-0.103, +0.031] (portable).
- **Gradient boosting ranks events by their chance of ending high-risk far better than
  the latest risk does:** AP +0.123 [+0.036, +0.222] with all fields, and
  +0.073 [-0.003, +0.163] with portable inputs.
- **The 10-90% range of the final risk covers the truth about 92% of the time.** But
  most events end at the floor, so its lower end usually is the floor.

**Chosen:** gradient boosting with all fields for the ESA benchmark, and gradient
boosting with portable inputs for this system. Both thresholds are 0.03.

## Test result (ESA's official test set, read once, 2026-12-06)

2,167 events, 150 ending high-risk (`data/training/risk_runs/test.json`, `test.log`; per-event
predictions in `test_scores.npz`). Intervals are a bootstrap over events.

| model | L | MSE_HR | F2 | AP of P(high) | Brier |
|---|---|---|---|---|---|
| naive (latest risk) | 0.694 | 0.513 | 0.739 | 0.667 | 0.0452 |
| gradient boosting, all fields | 0.688 | 0.513 | 0.745 | 0.647 | 0.0600 |
| gradient boosting, portable | 0.695 | 0.513 | 0.738 | 0.649 | 0.0579 |

The naive score reproduces the competition paper's 0.694, which checks the scorer.

- **Neither model beats naive.** L minus naive: -0.006 [-0.024, +0.007] (all fields),
  +0.001 [-0.013, +0.011] (portable).
- **The ranking gain seen in development did not survive.** AP minus naive is
  -0.020 [-0.099, +0.063] and -0.018 [-0.086, +0.051]. (The development table's naive AP of
  0.125 ranked events by a yes/no flag. Ranked by the latest risk itself, naive scored
  0.18 in development, and the development bootstraps already used that.)
- **The probabilities are too low.** High-risk endings are 6.9% of the test set and 0.8%
  of training events, a known difference between the competition's splits. Brier is
  worse than naive's.

## This system's own passes

883 passes, 22 ending at 1e-6 or above (`transfer.json`). The portable model ranked them
**worse** than their latest Pc: average precision 0.15 against 0.45, difference
[-0.53, -0.08] (bootstrap over 516 pairs of objects). By the rule above it is not shown.

Why it transfers badly: the inputs mean different things here.

- **Miss direction.** ESA's misses lie in the local horizontal plane (radial direction
  10-90%: -0.09 to +0.09). TLE errors scatter this system's misses in every direction
  (-0.86 to +0.91).
- **Risk changes between updates** are hundreds of times larger.
- **Mahalanobis distances are small,** because sigma is tens of km.
- **History depth.** A pass usually has one update 2 or more days out, against ESA's eight.

The passes that ended high-risk here were already near 1e-6 with small Mahalanobis
distance, a combination that rarely rises in ESA's data. So the model gave them almost
no chance.

## What shipped

- **No forecast.** The trained model is kept as a record in
  `data/training/risk_runs/risk_model.json`, not in `backend/ml_artifacts/`.
  `train_risk.py transfer` installs it only if it passes the check, so a model retrained
  on more of this system's own history can earn its place.
- **The pass history does ship.** Each conjunction now shows its Pc at every TLE update
  in the week before it, re-screened through the unchanged screening chain
  (`backend/app/services/risk_history.py`, `GET /api/globe/events/{id}/outlook`).

## Reproduce

```bash
pip install -r training/requirements-maneuver.txt
python training/fetch_cdm_dataset.py      # 221 MB, md5-checked, not committed
python training/build_ocw_histories.py    # needs the local database
python training/train_risk.py cv          # about 25 minutes on an RTX 3050 Ti
python training/train_risk.py final
python training/train_risk.py transfer
```
