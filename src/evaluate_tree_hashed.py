from math import sqrt
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "data/processed/validation.parquet"
SCORES = ROOT / "data/processed/validation_interaction_scores.parquet"

with duckdb.connect() as con:
    # Rank by the saved predictions before joining the actual outcomes.
    tree_file = ROOT / "data/processed/validation_tree_scores.parquet"

    con.read_parquet(str(tree_file)).create_view("tree_scores")
    con.read_parquet(str(SCORES)).create_view("regression_scores")

    con.execute("""
        CREATE TEMP VIEW scores AS
        SELECT t.row_id,
               t.uplift,
               r.p_treatment
        FROM tree_scores AS t
        JOIN regression_scores AS r USING (row_id)
    """)
    con.read_parquet(str(VALIDATION)).create_view("validation")

    con.execute("""
        CREATE TEMP TABLE evaluation AS
        WITH ranked AS (
            SELECT row_id, uplift,
                   NTILE(4) OVER (ORDER BY uplift DESC, md5(CAST(row_id AS VARCHAR)), row_id) AS uplift_quartile,
                   NTILE(4) OVER (ORDER BY p_treatment DESC, md5(CAST(row_id AS VARCHAR)), row_id) AS conversion_quartile
            FROM scores
        )
        SELECT r.*, v.treatment, v.conversion
        FROM ranked AS r
        JOIN validation AS v USING (row_id)
    """)

    n, unique_ids = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT row_id) FROM evaluation"
    ).fetchone()
    if n != 2_793_463 or unique_ids != n:
        raise ValueError("Expected one score for every validation user.")

    def summarize(condition):
        rows = con.execute(f"""
            SELECT treatment, COUNT(*) AS users, SUM(conversion) AS conversions
            FROM evaluation
            WHERE {condition}
            GROUP BY treatment
        """).fetchall()

        groups = {arm: (users, conversions) for arm, users, conversions in rows}
        n0, y0 = groups[0]
        n1, y1 = groups[1]
        p0, p1 = y0 / n0, y1 / n1

        lift = p1 - p0
        se = sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
        return n0 + n1, lift, se

    print("VALIDATION RESULTS BY PREDICTED UPLIFT")
    print("Units: extra conversions per 100,000 users in that quartile")
    print("Quartile       Users     Observed lift          95% CI")

    for quartile in range(1, 5):
        users, lift, se = summarize(f"uplift_quartile = {quartile}")
        low, high = lift - 1.96 * se, lift + 1.96 * se
        print(f"{quartile:>8}   {users:>9,}   {lift * 100_000:>12.2f}"
              f"    [{low * 100_000:.2f}, {high * 100_000:.2f}]")

    print("\nPOLICY COMPARISON AT THE SAME 25% BUDGET")
    print("Units: estimated extra conversions per 100,000 eligible users")

    target_count, uplift_lift, _ = summarize("uplift_quartile = 1")
    conversion_count, conversion_lift, _ = summarize("conversion_quartile = 1")
    _, average_lift, _ = summarize("TRUE")

    # A random policy targeting this share receives the average lift in expectation.
    target_share = target_count / n
    print(f"Uplift targeting:      {100_000 * target_share * uplift_lift:.2f}")
    print(f"Conversion targeting:  {100_000 * conversion_count / n * conversion_lift:.2f}")
    print(f"Random targeting:      {100_000 * target_share * average_lift:.2f}")

        # Count users and conversions by selection overlap and treatment arm.
    cells = con.execute("""
        SELECT uplift_quartile = 1 AS in_uplift,
               conversion_quartile = 1 AS in_conversion,
               treatment, COUNT(*) AS users, SUM(conversion) AS events
        FROM evaluation
        GROUP BY 1, 2, 3
    """).fetchall()

    def arm_stats(policy_index, arm):
        selected = [r for r in cells if r[policy_index] and r[2] == arm]
        users = sum(r[3] for r in selected)
        events = sum(r[4] for r in selected)
        return users, events / users

    uplift_arms = [arm_stats(0, arm) for arm in (0, 1)]
    conversion_arms = [arm_stats(1, arm) for arm in (0, 1)]

    uplift_share = target_count / n
    conversion_share = conversion_count / n
    gap = conversion_share * conversion_lift - uplift_share * uplift_lift
    variance = 0.0
    overlap = 0

    for in_uplift, in_conversion, arm, users, events in cells:
        if in_uplift and in_conversion:
            overlap += users

        nu, pu = uplift_arms[arm]
        nc, pc = conversion_arms[arm]
        wu = uplift_share / nu if in_uplift else 0.0
        wc = conversion_share / nc if in_conversion else 0.0

        # Each user's contribution to the difference, before squaring.
        # The common arm sign drops out when squared.
        if_converted = wc * (1 - pc) - wu * (1 - pu)
        if_no_conversion = wc * (0 - pc) - wu * (0 - pu)
        variance += events * if_converted**2
        variance += (users - events) * if_no_conversion**2

    se_gap = sqrt(variance)
    print("\nPAIRED VALIDATION COMPARISON")
    print(f"Users selected by both policies: {overlap:,}")
    print(f"Share of uplift targets also selected by conversion: "
          f"{overlap / target_count:.2%}")
    print(f"Conversion minus uplift per 100,000 eligible users: "
          f"{100_000 * gap:+.2f}")
    print(f"Approximate paired 95% CI: "
          f"[{100_000 * (gap - 1.96 * se_gap):+.2f}, "
          f"{100_000 * (gap + 1.96 * se_gap):+.2f}]")