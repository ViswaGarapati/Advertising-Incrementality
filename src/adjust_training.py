from pathlib import Path
from math import sqrt
from statistics import NormalDist

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/train.parquet"
FEATURES = [f"f{i}" for i in range(12)]
N_COEFFICIENTS = len(FEATURES) + 1  # 12 features plus an intercept

# Create two repeatable folds using the tracking ID.
# The ID determines fold membership only.
query = f"""
    SELECT {", ".join(FEATURES)}, treatment, conversion,
           CAST(hash(row_id) % 2 AS INTEGER) AS fold
    FROM read_parquet(?)
"""


def batches(connection):
    """Read manageable chunks from the training file."""
    result = connection.execute(query, [str(TRAIN)])
    while True:
        frame = result.fetch_df_chunk(32)
        if frame.empty:
            break
        x = frame[FEATURES].to_numpy(dtype=float)
        x = np.column_stack((np.ones(len(frame)), x))
        yield (
            x,
            frame["conversion"].to_numpy(dtype=float),
            frame["treatment"].to_numpy(),
            frame["fold"].to_numpy(),
        )


# Pass 1: collect the totals needed for a linear regression in each fold.
# X'X and X'y let us fit the model without storing 8.4 million rows in RAM.
xtx = np.zeros((2, N_COEFFICIENTS, N_COEFFICIENTS))
xty = np.zeros((2, N_COEFFICIENTS))

with duckdb.connect() as con:
    print("Pass 1 of 2: fitting the baseline models...", flush=True)
    for x, y, treatment, fold in batches(con):
        for k in (0, 1):
            use = fold == k
            x_k = x[use]
            xtx[k] += x_k.T @ x_k
            xty[k] += x_k.T @ y[use]

    coefficients = [
        np.linalg.lstsq(xtx[k], xty[k], rcond=None)[0]
        for k in (0, 1)
    ]

    # Pass 2: keep counts, sums, and squared sums by fold and treatment.
    # The last dimension stores these three totals.
    raw = np.zeros((2, 2, 3))
    adjusted = np.zeros((2, 2, 3))

    print("Pass 2 of 2: evaluating the opposite folds...", flush=True)
    for x, y, treatment, fold in batches(con):
        for k in (0, 1):
            use = fold == k
            observed = y[use]
            assigned = treatment[use]
            predicted = x[use] @ coefficients[1 - k]
            residual = observed - predicted

            for arm in (0, 1):
                in_arm = assigned == arm
                for totals, values in ((raw, observed), (adjusted, residual)):
                    v = values[in_arm]
                    totals[k, arm] += [v.size, v.sum(), v @ v]


def estimate(totals):
    """Combine the two fold estimates, weighted by their user counts."""
    total_users = totals[:, :, 0].sum()
    lift = 0.0
    variance = 0.0

    for fold_totals in totals:
        counts, sums, squares = fold_totals.T
        means = sums / counts
        sample_vars = (squares - sums**2 / counts) / (counts - 1)
        weight = counts.sum() / total_users

        lift += weight * (means[1] - means[0])
        variance += weight**2 * np.sum(sample_vars / counts)

    return lift, sqrt(variance)


raw_lift, raw_se = estimate(raw)
adjusted_lift, adjusted_se = estimate(adjusted)
critical = NormalDist().inv_cdf(0.975)

print("\nTraining results per 100,000 eligible users")
for label, lift, se in [
    ("Unadjusted", raw_lift, raw_se),
    ("Adjusted", adjusted_lift, adjusted_se),
]:
    low = (lift - critical * se) * 100_000
    high = (lift + critical * se) * 100_000
    print(f"{label:12} {lift * 100_000:8.2f}   95% CI [{low:.2f}, {high:.2f}]")

se_reduction = 100 * (1 - adjusted_se / raw_se)
print(f"Reduction in standard error: {se_reduction:.2f}%")
# Break down the adjustment by feature.
# The first row of each X'X matrix already holds the feature sums
# for that fold, but we need separate means for treatment and control.
mean_columns = ", ".join(f"AVG({feature})" for feature in FEATURES)

with duckdb.connect() as con:
    rows = con.execute(
        f"""
        SELECT CAST(hash(row_id) % 2 AS INTEGER) AS fold,
               treatment, COUNT(*) AS users, {mean_columns}
        FROM read_parquet(?)
        GROUP BY 1, 2
        """,
        [str(TRAIN)],
    ).fetchall()

groups = {
    (fold, arm): (users, np.array(means))
    for fold, arm, users, *means in rows
}

contributions = np.zeros(len(FEATURES))
total_users = sum(users for users, means in groups.values())

for k in (0, 1):
    n_control, control_means = groups[k, 0]
    n_treated, treated_means = groups[k, 1]
    weight = (n_control + n_treated) / total_users
    slopes = coefficients[1 - k][1:]  # Opposite fold, excluding intercept
    contributions += weight * slopes * (treated_means - control_means)

contributions *= 100_000

print("\nFeature contributions per 100,000 eligible users")
for i in np.argsort(-np.abs(contributions)):
    print(f"{FEATURES[i]:4} {contributions[i]:+8.2f}")

print(f"Total explained: {contributions.sum():+.2f}")
print(f"Observed shift:  {(raw_lift - adjusted_lift) * 100_000:+.2f}")