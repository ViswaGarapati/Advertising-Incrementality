# Analysis Plan

## 1. Project objective

Estimate how assignment to advertising affects conversion probability
in the corrected Criteo uplift benchmark, then evaluate whether
uplift-based targeting improves incremental conversions at fixed
targeting budgets.

This is a retrospective benchmark analysis. This plan is written after
structural data checks and splitting, but before examining conversion
rates by treatment group in our analysis.

## 2. Primary outcome and treatment

Primary outcome: conversion (0 or 1).
Secondary outcome: visit (0 or 1).

Treatment is the treatment-assignment column.
We will not substitute actual advertising exposure for assignment.

## 3. Primary effect and hypothesis

The primary effect is the difference in conversion probability:

ATE = P(conversion = 1 | treatment = 1)
    - P(conversion = 1 | treatment = 0)

Null hypothesis: ATE = 0.
Alternative hypothesis: ATE is not 0.

Use a two-sided significance level of 0.05 and a 95% confidence interval.

## 4. Data splits

Random seed: 42.
Generator: NumPy PCG64.

Training: 8,389,158 rows.
Validation: 2,793,463 rows.
Test: 2,796,971 rows.

Use training data for exploration, power-planning inputs, and fitting.
Use validation data for model and targeting-rule selection.
Use the test set once for the frozen final analysis.

Preserve the saved splits. Do not rerandomize to improve results.

## 5. Baseline A/B analysis

Use the difference in mean conversion outcomes as the unadjusted
effect estimate.

Use a pooled two-proportion z-test for the null hypothesis.
Use an unpooled standard error for the difference-in-proportions
95% confidence interval, provided event counts support the normal
approximation. Document any required change before final evaluation.

Report:
- Treatment and control sample sizes and conversion counts.
- Conversion rates.
- Absolute lift in percentage points.
- Relative lift, if the control conversion rate is nonzero.
- A 95% confidence interval for absolute lift.
- Additional conversions per 100,000 eligible users.

Treat training-set results as exploratory.
Use the final test set for the primary reported hypothesis test.

## 6. Data and experiment diagnostics

Check missingness, nonfinite feature values, binary labels, and
feature distributions.

Examine treatment/control balance using baseline features.

Only run a sample-ratio mismatch test if the intended experimental
allocation is documented. Do not assume a 50:50 allocation.

Investigate identical records without automatically deleting them:
anonymized records need not identify unique users.

## 7. Model inputs and selection

Candidate model features: f0 through f11.

Do not use conversion, visit, exposure, or row_id as targeting features.
Treatment assignment may be used as required by a causal estimator.

Fit preprocessing using training data only.

Compare:
- Treatment-interaction regression.
- T-learner.
- Doubly robust learner.

Select the final model using validation-set policy performance.
Specify the detailed estimator and uncertainty procedure before
evaluating the test set.

## 8. Targeting policies

Compare:
- Random targeting.
- Targeting by predicted conversion probability under treatment.
- Targeting by estimated incremental conversion effect.

Evaluate targeting fractions of 10%, 25%, and 50%.
Use 25% as the primary policy comparison.

Compare policies at the same targeting fraction.
The primary policy contrast is uplift targeting versus
conversion-probability targeting.

Report held-out incremental policy value and uncertainty.
Label additional budget comparisons exploratory unless a
multiple-testing correction is specified in advance.

## 9. Economic interpretation

Statistical significance alone does not establish business value.

Costs and contribution margins are hypothetical scenario assumptions.
Determine break-even effects from targeting cost divided by
contribution margin.

Choose and record the scenario grid before final test evaluation.
Do not describe scenario profits as actual Criteo campaign profits.

## 10. Limitations

The released dataset combines experiments and includes privacy
transformations. Results describe this benchmark and cannot recover
Criteo's original campaign incrementality.

The data do not provide the counterfactual outcome for each individual.
Individual treatment effects cannot be directly verified.

The absence of documented user, advertiser, or campaign identifiers
limits checks for dependence and leakage across those groups.

## 11. Changes to this plan

Record any change, its reason, and whether evaluation outcomes had
already been inspected. Complete unresolved methodological details
before accessing final test results.

## Final evaluation settings

The primary policy comparison is conversion targeting minus regression
uplift targeting at a 25% budget. Secondary budgets are 10% and 50%.
At each budget, both policies target the same number of eligible users,
rounding up to a whole user. Ties use the frozen hashed row-ID rule.

For the later economic sensitivity analysis, use hypothetical contribution
margins of ₹500, ₹1,000, and ₹2,500 per incremental conversion and
hypothetical costs of ₹0.50, ₹1, and ₹2 per targeted user. These values
are illustrative assumptions for the released benchmark.