# Reproducing the analysis

Use the commands below from the **repository root**. Run the dashboard or verify the saved reports without the raw data. Rebuilding the original analysis requires the corrected Criteo v2.1 file.

## Verify the saved reports

With a virtual environment active, install the full set of direct dependencies. The tests recompute the overall test from the arm counts, compare all 81 economic scenarios, rerun the simulation in a temporary folder, check the chart, exercise the dashboard and run the scoring logic on synthetic users.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

To regenerate the three derived outputs from the saved report and the simulation settings, run the following commands. They replace the corresponding files under `reports/`.

```bash
python -m src.plot_results
python -u src/economic_scenarios.py
python -u src/simulate_monitoring.py
```

The dashboard and economic grid share [one report reader](results.py). It checks the group totals, reported rates, reach, paired intervals and expected random policy values. At 10% reach, the difference of the displayed policy values is 4.66. The saved contrast is 4.67 because [the estimator](final_test.py) subtracts before rounding.

## Rebuild from raw data

Use a fresh working copy for a full rebuild. Preparation and splitting refuse to overwrite existing Parquet files. Later stages can replace generated reports or model files. Keep the same input order, software versions and assignment seed to reproduce row IDs and the original splits.

### 1. Prepare and validate

Place the compressed file at `data/raw/criteo-research-uplift-v2.1.csv.gz`. The audit checks the 13,979,592 rows, the 12 features and the four indicators. Missing, nonfinite and invalid binary values stop the command sequence.

```bash
python -u src/prepare_data.py &&
python -u src/audit_data.py &&
python -u src/split_data.py
```

Expected counts are 8,389,158 training, 2,793,463 validation and 2,796,971 test users. The split uses NumPy PCG64 with seed 42. Preserve these files through the remaining steps.

### 2. Explore training data

```bash
python -u src/analyze_training.py
python -u src/check_balance.py
python -u src/power_analysis.py
python -u src/adjust_training.py
```

The last script uses two folds for covariate adjustment. These results are exploratory. The [analysis plan](../reports/analysis_plan.md) defines the primary held-out comparison.

### 3. Compare models on validation

The modelling sample uses the deterministic filter `hash(row_id, 42) % 4 = 0` on training rows. Fit the two logistic regressions first. The other evaluators use their conversion predictions as the common baseline.

```bash
python -u src/train_interaction_model.py
python -u src/evaluate_regression_hashed.py
python -u src/train_tree_uplift.py
python -u src/evaluate_tree_hashed.py
python -u src/train_dr_uplift.py
python -u src/check_dr_ties.py
```

Use the [regression](../reports/validation_regression_hashed.txt), [tree](../reports/validation_tree_hashed.txt) and [doubly robust](../reports/validation_dr_tie_check.txt) validation results. All three sort tied scores by a hash of the row ID, then by row ID. The earlier scripts `evaluate_validation.py`, `evaluate_tree_validation.py` and `evaluate_dr_validation.py` preserve a diagnostic that used source order to break ties. That rule left one doubly robust quartile with zero controls.

### 4. Verify the freeze and reproduce the held-out report

The [policy freeze](../reports/policy_freeze.md) records the primary budget, models and contrast. For a reproduction, keep those choices fixed. Run the two commands together so a failed validation check stops the final evaluation.

```bash
python -u src/freeze_regression.py &&
python -u src/final_test.py
```

The freeze check compares membership of both 25% validation audiences. If either changes, the script exits with an error, preserves the existing model and leaves the candidate for inspection. The final evaluation checks test row IDs, treatment and conversion before writing [the held-out report](../reports/final_test_results.txt). After a successful reproduction, regenerate the derived outputs and run the tests above.
