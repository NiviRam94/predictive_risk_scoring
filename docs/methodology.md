# Methodology

This document explains the choices behind the pipeline, including the ones that
made the model look worse. If you disagree with a decision, the reasoning should
be specific enough to argue with.

## 1. The prediction question

> At the monthly as-of date, which activities will breach their next milestone in
> the following 30 days?

Three things follow from that wording:

- **Point-in-time features only.** Every input must be knowable on the snapshot
  date. `build_features` refuses to run if an outcome column like
  `actual_breach_date` is present, rather than trusting a comment.
- **Chronological evaluation.** Repeated monthly snapshots of the same activity
  make random splits optimistic: the model sees March in training and is asked
  about March in test. Splits are `fit | calibration | out-of-time` by date.
- **The label must post-date the features.** If a label is defined over a window
  that overlaps the snapshot, the whole exercise is circular. The generator
  enforces this; a real extract must be checked the same way.

## 2. Why the calibration slice comes from the training period

A common mistake is calibrating on the test window, which quietly leaks the test
distribution into the operating threshold. Here the last 20% of the training
period is reserved for calibration, and the out-of-time window is scored exactly
once. The cost of that discipline is a smaller calibration set (~700 rows);
the benefit is that reported performance is not tuned.

## 3. Model choice

Two models, deliberately far apart in flexibility:

| Model | Role | Why |
|---|---|---|
| Logistic regression | Baseline and champion | Additive, auditable, stable on ~2k rows |
| Histogram gradient boosting | Challenger | Captures interactions and thresholds, if any exist |
| Hand-weighted heuristic | Benchmark | Answers "would a planner's rule have done this for free?" |

The booster carries monotone constraints on schedule variance, procurement
delay, change orders, RFIs, rework and progress gap. Constraints are a promise
to reviewers: these columns can raise risk, never lower it, regardless of what a
particular tree split would prefer. One-hot categorical effects stay
unconstrained.

Champion selection uses calibration-slice PR-AUC with a Brier tie-break, not the
test window. On the synthetic data the logistic model wins because the generator
is additive; on real data the ordering may flip, and the harness would report
that too.

What is deliberately absent: SMOTE, class weighting, and threshold tuning on the
test set. All three distort the probability scale, and a risk score that is not
calibrated cannot be turned into an expected breach count.

## 4. Calibration

Raw model output is a ranking. Platt scaling fits `p = sigmoid(a·s + b)` on the
calibration slice, which is smooth and stable at this sample size. Isotonic
regression is available but produces step functions: with ~700 rows it emitted
plateaus at exactly 0.71 and exactly 1.0, which maps to absurd scorecard values
(−370 before clipping). Probabilities are clipped to [0.002, 0.95] and scores to
[300, 850] so the output never claims certainty.

Calibration is checked two ways:

- **Reliability table** — predicted vs. observed per probability decile.
- **Expected calibration error** — row-weighted mean absolute gap (0.027 on the
  demonstration run).

## 5. The scorecard

Points follow standard PDO scaling:

\[
\text{score} = \text{offset} + \text{factor}\cdot\ln\!\left(\frac{1-p}{p}\right)
\]

with

\[
\text{factor} = \frac{\text{PDO}}{\ln 2} = \frac{40}{0.693} \approx 57.7,
\qquad
\text{offset} = 600 - 57.7\ln(20) \approx 427.1
\]

So 600 points means 20:1 odds against a breach, and every 40 points doubles the
odds. Because the mapping is monotone, a higher score is always lower risk —
there is no version of the scorecard where a reviewer has to remember an
exception.

Bands (A ≤ 5%, B ≤ 12%, C ≤ 25%, D ≤ 45%, E above) exist so a planning meeting
can triage before reading individual rows. They are cut on the probability
scale, not the score scale, so they stay meaningful when the scorecard is
recalibrated.

## 6. Choosing the operating threshold

Expected cost per scored row at threshold \(t\):

\[
C(t) = c_{FN}\cdot FN(t) + c_{FP}\cdot FP(t)
\]

For a calibrated score the unconstrained optimum is \(t^* = c_{FP}/(c_{FP}+c_{FN})\),
about 0.077 at a 12:1 ratio. That flags a third of the portfolio, which no
planning team will review. So the search is constrained:

1. Recall must stay above 50%.
2. Flagged share must stay under the review capacity (15% by default).
3. Among feasible points, minimize expected cost; ties break toward the lower
   threshold.

The result on the demonstration run is 0.105, flagging 13.9% of rows with 38%
precision and 48% recall. The cost curve is written to `artifacts/cost_curve.csv`
so anyone can move the operating point and see the trade.

## 7. Reason codes

Per-row contributions are computed with SHAP for the booster and exact
coefficient-times-value for the logistic model. One-hot columns are summed back
into their parent feature before reporting, so a planner sees "phase:
Installation" rather than five separate dummy contributions.

Only positive contributions are shown, capped at three, with a minimum 8% share
so a row never lists a rounding error as a driver. This is a deliberate
simplification: negative contributions ("this row is safer because...") are
useful for model debugging but noise in a review meeting.

## 8. Metrics, and why several

| Metric | Question it answers |
|---|---|
| ROC-AUC | Can the model rank at all? |
| PR-AUC | How good is it at the rare class we care about? |
| Brier / log loss | Are the probabilities honest? |
| Calibration table / ECE | Where are they dishonest? |
| Lift by decile | What does the top of the list buy us? |
| Cost curve | What does the operating point cost? |
| Bootstrap intervals | How much of this is noise? |

PR-AUC gets the emphasis because the base rate is 11%: ROC-AUC is generous when
negatives dominate, and a model can look fine while its precision at the review
threshold is unusable.

## 9. What is not here

- **Drift detection.** The generator has no drift, so any detector would be
  theatre. `MODEL_CARD.md` describes what to add against real extracts.
- **Hyperparameter search.** With ~2k rows and 126 positives, a serious search
  would fit noise. Parameters are fixed and documented instead.
- **Deep learning.** Nothing about the problem needs it.
- **Fairness testing beyond subgroups.** Discipline and phase are the only
  available dimensions; a real deployment would need site, region, contract type
  and a governance review.

## 10. Applying this to another risk domain

Swap `data.py` for a governed extract, redefine the target window, and keep the
rest:

- churn → `churn_next_90d`, entity-month snapshots, same split logic;
- default → `delinquent_next_6m`, account-month snapshots;
- equipment failure → `failure_next_30d`, asset-day snapshots.

The pieces that transfer are the leakage guard, the chronological split, the
calibration slice discipline, the cost-and-capacity threshold, and the
scorecard-plus-reason-code output. The pieces that do not transfer are the
features and the monotone constraints, which must be re-argued for each domain.
