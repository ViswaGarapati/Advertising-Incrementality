# Experiment reports

| Question | Evidence |
| --- | --- |
| What outcomes and comparisons were planned? | [Analysis plan](analysis_plan.md) |
| What did the held-out A/B test show? | [Final test results](final_test_results.txt) |
| How does targeting differ at equal reach? | [Estimated conversions and paired intervals](targeting_comparison.svg) |
| How were the final strategies selected? | [Policy freeze](policy_freeze.md) and [audience verification](regression_freeze_check.txt) |
| How do costs and margins change the estimates? | [81 hypothetical scenarios](economic_scenarios.csv) |
| How does checking early affect false positives and power? | [Six monitoring results](sequential_monitoring.csv) |

## Validation comparisons

The ranking rule matters when many people share the same score. Sorting ties by the original row order left zero controls in one doubly robust quartile. We compared the policies again with a deterministic hash of the row ID to break ties.

| Targeting strategy | Estimated extra conversions per 100,000 eligible users at 25% reach |
| --- | ---: |
| Conversion targeting | 100.63 |
| [Regression uplift](validation_regression_hashed.txt) | 95.58 |
| [Doubly robust uplift](validation_dr_tie_check.txt) | 94.41 |
| [Tree uplift](validation_tree_hashed.txt) | 88.41 |
| Random targeting, expected | 29.67 |

The earlier [regression](validation_policy_results.txt), [tree](validation_tree_policy_results.txt) and [doubly robust](validation_dr_policy_results.txt) reports document the original ordering. The table above uses the corrected tie rule. The [held-out report](final_test_results.txt) contains the final comparison.

[Reproduction guide](../src/README.md) · [Project overview](../README.md)
