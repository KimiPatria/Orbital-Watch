# Sequence maneuver detector

## Protocol (written before any model was trained)

**Question.** Given an object's TLE history, when did it burn?

**Labels.** Operator burn logs for 15 satellites (Shorten et al. 2023,
arXiv:2212.08662), parsed from the raw logs. Burns within 3 days of each other
are one event. Satellites are scored only between their first and last logged burn.

**Split, by satellite.** Test: CryoSat-2, Haiyang-2A, Fengyun-2F, Fengyun-2H. The
other 11 are for development, in 5 folds (`training/maneuver_data.py`). The test
satellites are scored once, after the model is chosen. Before that, only their
label timing was looked at, to find the one-day error in the benchmark's labels.

**Score.** Each detector gives every TLE step a score. Steps within 3 days of a
stronger one are suppressed, and the rest are alarms. An alarm is a hit if it falls
between 1 day before and 3 days after an event that is not matched yet. All
satellites share one threshold, because that is what live use needs. The headline
number is average precision (AP) over events.

**Two settings.** *Live*: the step is the newest TLE. *Review*: 4 later TLEs are
known. Models are chosen on the mean of the two development APs.

**Must beat:** the current detector, a robust z-score rule on the same residuals,
and gradient boosting on the same inputs. If gradient boosting wins, it wins.

**Uncertainty.** Bootstrap over satellite-half-years.

## Development results and choice (before the test satellites were scored)

Average precision over 479 events on 11 satellites, each scored by models that never
saw it (`data/training/maneuver_runs/cv.json`, `cv_scores.npz`):

| detector | live | review |
|---|---|---|
| current detector | 0.310 | 0.310 |
| robust z rule | 0.530 | 0.525 |
| transformer, real labels only | 0.644 | 0.703 |
| transformer, pretrained on simulated burns | 0.619 | 0.750 |
| transformer, pretrained by filling in hidden steps | 0.682 | 0.796 |
| gradient boosting | 0.733 | 0.811 |
| gradient boosting, plus simulated burns | 0.717 | 0.801 |
| **blend: gradient boosting + hidden-step transformer** | **0.741** | **0.835** |

**Chosen: the blend**, by the rule above. Its gain over gradient boosting alone is
+0.007 [-0.023, +0.037] live and +0.023 [+0.004, +0.046] review, and it was tried after
the single models were scored, so the gain is probably flattered. Simulated burns
looked good on two folds and did not hold up on all five.

Alarm thresholds are the best-F1 points of these out-of-fold scores.

**One change before the test.** A rehearsal of the test command on development
satellites showed the blend raising about 5 alarms per object-year on debris, which
cannot burn. Half of the debris histories (20 objects) were added as known-quiet
training data and cross-validation was rerun (the table above is from before this;
its files are `cv_before_debris.*`). The blend scored 0.739 live and 0.837 review,
unchanged within noise. Alarms on the other 20 debris objects fell from 25 to 5 live
and from 28 to 10 review, over 5.2 object-years. That half was never trained on, but it
did prompt the change, so it is a check rather than an independent test.

## Test result (read once, 2026-12-04)

Four satellites, 274 burn events (`data/training/maneuver_runs/test.json`, `test.log`;
per-step scores in `test_scores.npz`). Average precision, 95% bootstrap interval:

| detector | live | review |
|---|---|---|
| current detector | 0.242 [0.181, 0.326] | same |
| robust z rule | 0.528 [0.426, 0.641] | 0.525 [0.421, 0.638] |
| transformer alone | 0.676 [0.565, 0.774] | 0.731 [0.627, 0.818] |
| gradient boosting alone | **0.763** [0.667, 0.837] | 0.753 [0.655, 0.834] |
| **blend (chosen beforehand)** | 0.742 [0.635, 0.826] | **0.771** [0.670, 0.852] |

At its live threshold the blend finds 75% of burns with 69% precision. The current
detector finds 15% with the same precision.

- **The blend does not beat gradient boosting alone.** The difference is inside the
  noise in both settings, so the transformer has not been shown to add anything.
  The blend ships because it was chosen before the test.
- **Haiyang-2A is the weak spot:** 72 of the 94 live false alarms. At 79% of its review
  false alarms the orbit did not stay changed, so the detector took a bad TLE for a burn.
  At the rest it did (by over 5 m), and some may be burns missing from the log. Nothing
  was tuned on this.
- **Alarm reliability was flattered by development data.** The strongest alarms were
  right 100% of the time there, but 90% (live) and 83% (review) on the test satellites. The app shows
  the share over all 15 satellites (`train_maneuver.py shares`).

## In the app

- The object inspector shows a burn timeline. It needs 8 daily steps of stored TLEs, which
  about 300 objects have. The rest say so.
- A conjunction warns "This screening may be invalid" when either object burned after,
  or within 2 days before, the TLE it was screened with. Only alarms that are right at
  least 80% of the time may trigger it, and never for debris or rocket bodies.
- Steps across a gap of more than 4 days between TLEs are not scored. This was added
  after the test, when a week without TLEs made Hubble, the ISS and Aqua all "burn" on
  the same day. On the development satellites it costs 2 of 479 events and removes 5
  false alarms. The test numbers above do not include it.
- Hubble has no thrusters and still gets 3 weak alarms in 100 days.
- The older detector still feeds the uncertainty models, the `anomalies` table and the
  briefings. Its training-time role is frozen into those models.

## Reproduce

```bash
pip install -r training/requirements-maneuver.txt
python training/fetch_maneuver_benchmark.py     # 30 data files, pinned and checksummed, not committed
python training/train_maneuver.py cv            # about an hour on an RTX 3050 Ti
python training/train_maneuver.py final
python training/train_maneuver.py shares
```
