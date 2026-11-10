# Policy selection before final test evaluation

At the primary 25% targeting budget, conversion targeting achieved the
highest estimated validation value (100.63 additional conversions per
100,000 eligible users). Regression uplift was the highest-scoring
uplift candidate (95.58), followed by doubly robust uplift (94.41)
and tree uplift (88.41).

Primary test comparison: conversion targeting minus regression uplift.
Both policies use the original treatment-arm and control-arm logistic
regressions fitted on the fixed 25% training sample. Conversion targeting
ranks by predicted conversion under treatment. Regression uplift ranks
by predicted conversion under treatment minus predicted conversion
under control.

Rank scores descending. Break equal scores by ascending
md5(CAST(row_id AS VARCHAR)), then ascending row_id. Target the top
quartile using the same NTILE(4) rule as validation.

We adopted the hashed tie-break during validation after discovering that
source-row ordering placed zero controls in one doubly robust score
quartile. All three uplift policies were evaluated under the revised rule
before final model selection.

Report each policy's estimated additional conversions per 100,000
eligible users and the paired 95% confidence interval for the primary
difference. Use random targeting as a reference. Treat the planned 10%
and 50% budget comparisons as secondary.