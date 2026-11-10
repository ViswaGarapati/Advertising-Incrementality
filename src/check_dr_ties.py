from math import sqrt
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

DR = DATA / "validation_dr_scores.parquet"
BASELINE = DATA / "validation_interaction_scores.parquet"
VALIDATION = DATA / "validation.parquet"
EXPECTED = 2_793_463

with duckdb.connect() as con:
    # Rank DR uplift and the original regression conversion scores separately.
    con.execute(
        """
        CREATE TEMP TABLE evaluation AS
        WITH dr AS (
            SELECT row_id,
                   NTILE(4) OVER (ORDER BY uplift DESC, md5(CAST(row_id AS VARCHAR)), row_id) AS quartile
            FROM read_parquet(?)
        ),
        baseline AS (
            SELECT row_id,
                   NTILE(4) OVER (ORDER BY p_treatment DESC, md5(CAST(row_id AS VARCHAR)), row_id) = 1
                       AS conversion_target
            FROM read_parquet(?)
        )
        SELECT v.row_id, dr.quartile, baseline.conversion_target,
               v.treatment, v.conversion
        FROM read_parquet(?) AS v
        JOIN dr USING (row_id)
        JOIN baseline USING (row_id)
        """,
        [str(DR), str(BASELINE), str(VALIDATION)],
    )

    n, unique_ids = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT row_id) FROM evaluation"
    ).fetchall()[0]

    if n != EXPECTED or unique_ids != EXPECTED:
        raise ValueError(f"Join check failed: {n:,} rows, {unique_ids:,} unique IDs.")

    cells = con.execute(
        """
        SELECT quartile, conversion_target, treatment,
               COUNT(*) AS users, SUM(conversion) AS events
        FROM evaluation
        GROUP BY quartile, conversion_target, treatment
        ORDER BY quartile, conversion_target, treatment
        """
    ).fetchall()


def arm_totals(selected):
    # Each pair contains [users, conversions] for one treatment arm.
    totals = [[0, 0], [0, 0]]
    for quartile, target, arm, users, events in selected:
        totals[arm][0] += users
        totals[arm][1] += events
    return totals


def estimate(totals):
    (n0, y0), (n1, y1) = totals
    p0, p1 = y0 / n0, y1 / n1
    lift = p1 - p0
    se = sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    return lift, se


print("VALIDATION RESULTS BY DR UPLIFT QUARTILE")
print("Quartile      Control    Treatment    Lift per 100,000       95% CI")

for q in range(1, 5):
    totals = arm_totals([cell for cell in cells if cell[0] == q])
    n0, n1 = totals[0][0], totals[1][0]
    if min(n0, n1) == 0:
        print(f"{q:>8}   {n0:>10,}   {n1:>10,}    Cannot estimate: missing arm")
        continue

    lift, se = estimate(totals)
    print(f"{q:>8}   {n0:>10,}   {n1:>10,}    {lift * 100_000:>10.2f}"
          f"    [{(lift - 1.96 * se) * 100_000:.2f}, "
          f"{(lift + 1.96 * se) * 100_000:.2f}]")


dr = arm_totals([cell for cell in cells if cell[0] == 1])
baseline = arm_totals([cell for cell in cells if cell[1]])
overall = arm_totals(cells)

if any(users == 0 for group in (dr, baseline) for users, events in group):
    raise ValueError("A top-quarter policy lacks a treatment arm. See counts above.")

dr_count = sum(users for users, events in dr)
baseline_count = sum(users for users, events in baseline)
if dr_count != baseline_count:
    raise ValueError("Policies selected different numbers of users.")

share = dr_count / n
dr_value = share * estimate(dr)[0]
baseline_value = share * estimate(baseline)[0]
random_value = share * estimate(overall)[0]

print("\nPOLICY COMPARISON PER 100,000 ELIGIBLE USERS")
print(f"DR uplift targeting:     {dr_value * 100_000:.2f}")
print(f"Conversion targeting:    {baseline_value * 100_000:.2f}")
print(f"Random targeting:        {random_value * 100_000:.2f}")

# Account for users selected by both policies in the paired interval.
variance = 0.0
overlap = 0
for q, in_baseline, arm, users, events in cells:
    in_dr = q == 1
    if in_dr and in_baseline:
        overlap += users

    nd, yd = dr[arm]
    nb, yb = baseline[arm]
    wd = share / nd if in_dr else 0.0
    wb = share / nb if in_baseline else 0.0

    pd, pb = yd / nd, yb / nb
    converted = wb * (1 - pb) - wd * (1 - pd)
    unconverted = -wb * pb + wd * pd
    variance += events * converted**2 + (users - events) * unconverted**2

gap = (baseline_value - dr_value) * 100_000
margin = 1.96 * sqrt(variance) * 100_000

print("\nPAIRED VALIDATION COMPARISON")
print(f"Users selected by both: {overlap:,} ({overlap / dr_count:.2%} of DR targets)")
print(f"Conversion minus DR uplift per 100,000 eligible users: {gap:+.2f}")
print(f"Approximate paired 95% CI: [{gap - margin:+.2f}, {gap + margin:+.2f}]")