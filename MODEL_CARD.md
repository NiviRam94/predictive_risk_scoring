# Model card — activity breach risk score

Version 1.0.0 · Synthetic demonstration model

## Overview

| Field | Value |
|---|---|
| Model type | Logistic regression (champion), monotone-constrained histogram gradient boosting (challenger), hand-weighted heuristic (benchmark) |
| Task | Binary classification: will this activity breach its next milestone within 30 days? |
| Output | Calibrated probability, 300-850 scorecard points, A-E risk band, top-3 reason codes |
| Training data | Synthetic activity/snapshot records (`riskscore/data.py`), 3,762 rows, 874 activities, 40 projects, 15 monthly snapshots |
| Split | Chronological: fit 1,946 rows / calibration 686 / out-of-time 1,130 |
| Owner | Nivetha Ramkumar |
| License | MIT |

## Intended use

- Portfolio demonstration of an end-to-end, review-ready risk scoring workflow.
- Teaching and template use: the split logic, calibration, scorecard and reason
  codes are meant to be lifted into a real project-controls pipeline.
- Comparing a learned model against a planner-style benchmark before committing
  to ML in a planning cadence.

## Out of scope

- Any decision about a real person, contract, vendor, or project.
- Safety-critical, financial, or employment decisions.
- Claims about real-world accuracy. Every record is synthetic.
- Cross-company or cross-industry transfer without refitting and recalibration.

## Data

The generator encodes an explicit causal story: late materials, crew shortfalls,
rework and change orders drag progress, and the drag raises breach probability.
The intercept is tuned so the base rate lands near 12%, roughly what a monthly
as-of extract on a healthy portfolio would show.

Known synthetic artifacts:

- No seasonality, no macroeconomic drift, no project cancellation.
- Supplier reliability and project quality are project-level constants, so they
  are excluded from predictors — at scoring time a new project's constant is not
  learnable, only memorizable.
- The additive construction flatters linear models and handicaps the booster.
  Real data with interactions would likely reverse the ranking.

## Features

Seventeen model inputs, all knowable on the snapshot date:

`discipline`, `phase`, `critical_path`, `planned_pct_complete`,
`actual_pct_complete`, `progress_gap_pct`, `schedule_variance_days`,
`material_shortfall_pct`, `procurement_late_days`, `crew_fill_rate`,
`resource_gap`, `rework_intensity`, `open_change_orders`, `open_rfis`,
`days_to_milestone`, `progress_velocity_30d`, `variance_trend`.

The set is curated rather than exhaustive (`ModelingConfig.feature_set` can
switch to `wide`): near-duplicate columns such as both raw and logged change
orders are dropped, and every remaining column can be explained to a planner.

Excluded by design: identifiers, the target, contract value, supplier on-time
rate, and any post-outcome column. `build_features` raises `LeakageError` if an
outcome column is present at all.

## Performance (out-of-time window, synthetic)

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | Flagged share |
|---|---|---|---|---|---|---|
| Logistic (champion) | 0.787 | 0.459 | 0.080 | 0.38 | 0.48 | 13.9% |
| Gradient boosting | 0.769 | 0.409 | 0.084 | 0.32 | 0.45 | 15.8% |
| Planner heuristic | 0.800 | 0.476 | n/a | n/a | n/a | n/a |

Base rate 11.2%. Champion ROC-AUC 95% bootstrap interval 0.737-0.830; PR-AUC
interval 0.378-0.534. Expected calibration error 0.027. Top score decile lift
4.0x.

Operating threshold 0.105, chosen to minimize expected review cost (missing a
breach weighted 12:1) subject to reviewing at most 15% of rows.

### Subgroup behaviour

From `artifacts/subgroup_metrics.csv` on the out-of-time window:

- Electrical activities breach at 17.3% but are predicted at 11.3% — the model
  under-scores that discipline. Small group (179 rows), so treat as a flag to
  investigate, not a proven bias.
- Civil has the weakest ranking (ROC-AUC 0.61, 116 rows) and is the noisiest
  subgroup.
- Piping and Mechanical carry most rows and rank in line with the overall model
  (0.79).

Any real deployment should compute these tables every refresh and review any
subgroup whose observed rate diverges from the predicted rate by more than a few
points.

## Calibration

Platt (sigmoid) scaling is fitted on a holdout carved from the end of the
training period. Isotonic is available (`ModelingConfig.calibration_method`) but
is smoother than the data supports here: with ~700 calibration rows and ~75
positives, isotonic produces flat plateaus and exact 0/1 predictions that look
absurd on a scorecard. Probabilities are clipped to [0.002, 0.95] and scores to
[300, 850] so no row is ever reported as certain.

## Explainability

Reason codes come from SHAP values on the booster and exact
coefficient-times-value contributions on the logistic model, folded back from
one-hot columns to their parent feature. Each scored row carries its top three
drivers with share of positive contribution. Global importance is reported as
mean absolute contribution.

Top drivers in the demonstration run: actual progress (31% of movement),
schedule variance (31%), progress gap (17%), lifecycle position (6%), material
shortfall (6%).

## Limitations and failure modes

1. **Additive synthetic data.** Model ranking is not evidence of real-world
   skill; the heuristic tie is a property of the generator.
2. **Small out-of-time window.** 1,130 rows and 126 positives; intervals are
   wide and subgroup estimates are unstable.
3. **Single time period.** No drift or regime-change test exists yet; the
   generator has none to detect.
4. **Project-level signal removed.** Contract value and supplier reliability are
   deliberately excluded, so the model cannot use vendor history even where a
   real deployment should (via vendor-level aggregates, not raw constants).
5. **Snapshot dependence.** Rows are monthly snapshots of the same activity;
   dependencies across rows mean bootstrap intervals are optimistic.
6. **Threshold economics are invented.** The 12:1 cost ratio and 15% capacity
   are placeholders; real values must come from the review team.

## Monitoring (what a production version needs)

- Monthly calibration check: observed vs. predicted breach rate per band.
- PSI on each feature, plus score-distribution shift by project.
- Subgroup table refresh with a minimum-row guard.
- Reason-code review sample: does the top driver match what the planner saw?
- Retrain trigger when calibration error exceeds ~0.05 for two consecutive
  months, or when the champion loses to the heuristic on two refreshes.

## Ethical and governance notes

The model scores work packages, not people. It should never be used to evaluate
individual performance, and reason codes describe activity conditions
(materials, schedule, crew fill) rather than blame. Scores are decision support:
a flagged activity is a prompt for a planner to look, not an automatic action.
