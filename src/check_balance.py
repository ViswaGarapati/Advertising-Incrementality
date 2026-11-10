from pathlib import Path
import math

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
train_file = ROOT / "data/processed/train.parquet"
report_file = ROOT / "reports/training_feature_balance.csv"

results = []

with duckdb.connect() as con:
    for i in range(12):
        feature = f"f{i}"

        # Read one feature and summarize it separately for each group.
        rows = con.execute(
            f"""
            SELECT treatment,
                   AVG({feature}),
                   VAR_SAMP({feature})
            FROM read_parquet(?)
            GROUP BY treatment
            ORDER BY treatment
            """,
            [str(train_file)],
        ).fetchall()

        # Treatment 0 is control; treatment 1 is the advertising group.
        (_, control_mean, control_var), (_, treatment_mean, treatment_var) = rows

        difference = treatment_mean - control_mean
        pooled_sd = math.sqrt((control_var + treatment_var) / 2)
        smd = difference / pooled_sd if pooled_sd > 0 else float("nan")

        results.append({
            "feature": feature,
            "control_mean": control_mean,
            "treatment_mean": treatment_mean,
            "smd": smd,
            "abs_smd": abs(smd),
        })

balance = pd.DataFrame(results).sort_values("abs_smd", ascending=False)

report_file.parent.mkdir(parents=True, exist_ok=True)
balance.to_csv(report_file, index=False)

print(balance.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nSaved to {report_file}")