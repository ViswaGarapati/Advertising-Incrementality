from pathlib import Path

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/train.parquet"
VALIDATION = ROOT / "data/processed/validation.parquet"
SCORES = ROOT / "data/processed/validation_interaction_scores.parquet"

FEATURES = [f"f{i}" for i in range(12)]
feature_sql = ", ".join(FEATURES)


def fit_arm(con, arm):
    # Select a repeatable sample using only the row ID.
    frame = con.execute(
        f"""
        SELECT {feature_sql}, conversion
        FROM read_parquet(?)
        WHERE treatment = ? AND hash(row_id, 42) % 4 = 0
        """,
        [str(TRAIN), arm],
    ).fetchdf()

    x = frame[FEATURES].to_numpy()
    y = frame["conversion"].to_numpy()

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    model = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
    model.fit(x_scaled, y)

    # Express the fitted model in the original feature units.
    # DuckDB can then score the validation file directly.
    slopes = model.coef_[0] / scaler.scale_
    intercept = model.intercept_[0] - np.dot(slopes, scaler.mean_)

    print(f"Arm {arm}: fitted on {len(y):,} users, {y.sum():,} conversions")
    terms = [f"({intercept:.17g})"]
    terms += [
        f"({slope:.17g}) * {feature}"
        for feature, slope in zip(FEATURES, slopes)
    ]
    return " + ".join(terms)


with duckdb.connect() as con:
    print("Fitting control and treatment models...", flush=True)
    control_formula = fit_arm(con, 0)
    treatment_formula = fit_arm(con, 1)

    print("Scoring validation users...", flush=True)
    scores = con.sql(f"""
        WITH logits AS (
            SELECT row_id,
                   {control_formula} AS logit_control,
                   {treatment_formula} AS logit_treatment
            FROM read_parquet('{VALIDATION.as_posix()}')
        ),
        probabilities AS (
            SELECT row_id,
                   1 / (1 + exp(-greatest(-700, least(700, logit_control))))
                       AS p_control,
                   1 / (1 + exp(-greatest(-700, least(700, logit_treatment))))
                       AS p_treatment
            FROM logits
        )
        SELECT row_id, p_control, p_treatment,
               p_treatment - p_control AS uplift
        FROM probabilities
    """)

    # Finish writing before replacing a previous run's output.
    temp_file = SCORES.with_suffix(".tmp.parquet")
    scores.write_parquet(str(temp_file), compression="zstd")
    temp_file.replace(SCORES)

    summary = con.execute(
        """
        WITH ranked AS (
            SELECT uplift,
                   NTILE(4) OVER (ORDER BY uplift DESC, row_id) AS quartile
            FROM read_parquet(?)
        )
        SELECT quartile, COUNT(*) AS users,
               AVG(uplift) * 100000 AS predicted_lift_per_100k
        FROM ranked
        GROUP BY quartile
        ORDER BY quartile
        """,
        [str(SCORES)],
    ).fetchall()

print("\nValidation users ranked by predicted uplift")
print("Quartile   Users        Predicted extra conversions per 100,000")
for quartile, users, lift in summary:
    print(f"{quartile:>8}   {users:>9,}    {lift:>10.2f}")

print(f"\nSaved scores to {SCORES}")