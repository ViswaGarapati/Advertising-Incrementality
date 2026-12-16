import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
TRAIN = DATA / "train.parquet"
VALIDATION = DATA / "validation.parquet"
ORIGINAL = DATA / "validation_interaction_scores.parquet"
MODEL = ROOT / "models/frozen_regression.json"

FEATURES = [f"f{i}" for i in range(12)]
EXPECTED_ROWS = 2_793_463


def fit_arm(con, arm):
    # Match the sample, features, scaling and solver in train_interaction_model.py.
    columns = ", ".join(FEATURES)
    frame = con.execute(
        f"""
        SELECT {columns}, conversion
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

    # Convert coefficients back to the original feature units.
    # This lets us score future rows without separately saving the scaler.
    slopes = model.coef_[0] / scaler.scale_
    intercept = model.intercept_[0] - np.dot(slopes, scaler.mean_)

    print(f"Arm {arm}: {len(y):,} training users, {int(y.sum()):,} conversions")
    return {"intercept": float(intercept), "slopes": slopes.tolist()}


def probability_sql(arm_model, features):
    terms = [f"({arm_model['intercept']:.17g})"]
    for feature, slope in zip(features, arm_model["slopes"], strict=True):
        terms.append(f"({slope:.17g}) * {feature}")
    logit = " + ".join(terms)
    return f"1 / (1 + exp(-greatest(-700, least(700, {logit}))))"


def main():
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    candidate = MODEL.with_suffix(".candidate.json")

    with duckdb.connect() as con:
        saved = {
            "features": FEATURES,
            "control": fit_arm(con, 0),
            "treatment": fit_arm(con, 1),
        }
        candidate.write_text(json.dumps(saved, indent=2), encoding="utf-8")

        # Verify the coefficients read back from disk.
        loaded = json.loads(candidate.read_text(encoding="utf-8"))
        p0 = probability_sql(loaded["control"], loaded["features"])
        p1 = probability_sql(loaded["treatment"], loaded["features"])

        con.read_parquet(str(VALIDATION)).create_view("validation")
        con.read_parquet(str(ORIGINAL)).create_view("original_scores")

        # Use the frozen tie-break for both versions of each ranking.
        tie = "md5(CAST(row_id AS VARCHAR)), row_id"
        con.execute(f"""
            CREATE TEMP TABLE comparison AS
            WITH predictions AS (
                SELECT row_id, {p0} AS new_p0, {p1} AS new_p1
                FROM validation
            ),
            matched AS (
                SELECT p.row_id, p.new_p0, p.new_p1,
                       p.new_p1 - p.new_p0 AS new_uplift,
                       o.p_control AS old_p0, o.p_treatment AS old_p1,
                       o.uplift AS old_uplift
                FROM predictions p
                JOIN original_scores o USING (row_id)
            )
            SELECT *,
                NTILE(4) OVER (ORDER BY new_p1 DESC, {tie}) = 1 AS new_conv_top,
                NTILE(4) OVER (ORDER BY old_p1 DESC, {tie}) = 1 AS old_conv_top,
                NTILE(4) OVER (ORDER BY new_uplift DESC, {tie}) = 1 AS new_up_top,
                NTILE(4) OVER (ORDER BY old_uplift DESC, {tie}) = 1 AS old_up_top
            FROM matched
        """)

        result = con.execute("""
            SELECT COUNT(*), COUNT(DISTINCT row_id),
                   MAX(ABS(new_p0 - old_p0)),
                   MAX(ABS(new_p1 - old_p1)),
                   COUNT(*) FILTER (WHERE new_conv_top <> old_conv_top),
                   COUNT(*) FILTER (WHERE new_up_top <> old_up_top)
            FROM comparison
        """).fetchall()[0]

    rows, unique_ids, diff_p0, diff_p1, changed_conv, changed_up = result

    if rows != EXPECTED_ROWS or unique_ids != EXPECTED_ROWS:
        raise RuntimeError(f"Validation join mismatch: {rows:,} rows, {unique_ids:,} IDs")

    print(f"\nMatched validation users: {rows:,}")
    print(f"Largest control probability difference:   {diff_p0:.3e}")
    print(f"Largest treatment probability difference: {diff_p1:.3e}")
    print(f"Changed conversion-target memberships: {changed_conv:,}")
    print(f"Changed uplift-target memberships:     {changed_up:,}")

    if changed_conv or changed_up:
        raise RuntimeError(
            "The refit changed the validation audience. The frozen model was left "
            f"unchanged. Review {candidate} before final testing."
        )

    candidate.replace(MODEL)
    print("\nBoth 25% validation audiences reproduced exactly.")
    print(f"Frozen model saved to: {MODEL}")


if __name__ == "__main__":
    main()
