# Analysis scripts

1. `prepare_data.py` converts the raw Criteo CSV to Parquet.
2. `audit_data.py` checks the columns, missing values, and binary indicators.
3. `split_data.py` creates the training, validation, and test sets.
4. `analyze_training.py`, `check_balance.py`, and `adjust_training.py`
   examine the treatment effect on training data.
5. The model training and validation scripts compare targeting policies.
6. `freeze_regression.py` saves the selected regression model and checks
   that it reproduces the original validation audiences.
7. `final_test.py` evaluates the frozen policies on held-out users.

`simulate_monitoring.py` runs the separate experiment-monitoring simulation.
