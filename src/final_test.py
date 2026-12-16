import json
from math import ceil, sqrt
from pathlib import Path

import duckdb
from scipy.stats import norm

if __package__:
    from .freeze_regression import probability_sql
else:
    from freeze_regression import probability_sql


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data/processed/test.parquet"
MODEL = ROOT / "models/frozen_regression.json"
REPORT = ROOT / "reports/final_test_results.txt"
EXPECTED_ROWS = 2_796_971
SCALE = 100_000
Z95 = norm.ppf(0.975)


def arm_totals(cells):
    """Return [users, conversions] separately for control and treatment."""
    totals = [[0, 0], [0, 0]]
    for in_conv, in_uplift, arm, users, events in cells:
        totals[arm][0] += users
        totals[arm][1] += events
    return totals


def lift_and_se(totals):
    (n0, y0), (n1, y1) = totals
    if min(n0, n1) == 0:
        raise ValueError("A selected group has no treatment or control users.")
    p0, p1 = y0 / n0, y1 / n1
    se = sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
    return p1 - p0, se


def policy_result(con, n, budget, overall_lift):
    k = ceil(n * budget)
    share = k / n

    cells = con.execute(
        """
        SELECT conv_rank <= ? AS in_conv,
               uplift_rank <= ? AS in_uplift,
               treatment, COUNT(*) AS users, SUM(conversion) AS events
        FROM ranked
        GROUP BY 1, 2, 3
        """,
        [k, k],
    ).fetchall()

    conv = arm_totals([cell for cell in cells if cell[0]])
    uplift = arm_totals([cell for cell in cells if cell[1]])

    if sum(a[0] for a in conv) != k or sum(a[0] for a in uplift) != k:
        raise ValueError("The policies did not select the intended audience size.")

    conv_value = share * lift_and_se(conv)[0]
    uplift_value = share * lift_and_se(uplift)[0]
    gap = conv_value - uplift_value

    # Paired uncertainty: shared users contribute to both policy estimates.
    variance = 0.0
    overlap = 0
    for in_conv, in_uplift, arm, users, events in cells:
        if in_conv and in_uplift:
            overlap += users

        nc, yc = conv[arm]
        nu, yu = uplift[arm]
        pc, pu = yc / nc, yu / nu
        wc = share / nc if in_conv else 0.0
        wu = share / nu if in_uplift else 0.0

        converted = wc * (1 - pc) - wu * (1 - pu)
        unconverted = -wc * pc + wu * pu
        variance += events * converted**2 + (users - events) * unconverted**2

    margin = Z95 * sqrt(variance)
    return [
        f"\nBudget: {budget:.0%} | Targeted per policy: {k:,}",
        f"Conversion targeting: {conv_value * SCALE:.2f}",
        f"Regression uplift targeting: {uplift_value * SCALE:.2f}",
        f"Random targeting (expected): {share * overall_lift * SCALE:.2f}",
        f"Conversion minus uplift: {gap * SCALE:+.2f}",
        (f"Paired 95% CI: [{(gap - margin) * SCALE:+.2f}, {(gap + margin) * SCALE:+.2f}]"),
        f"Target audience overlap: {overlap / k:.2%}",
    ]


def main():
    frozen = json.loads(MODEL.read_text(encoding="utf-8"))
    p0_sql = probability_sql(frozen["control"], frozen["features"])
    p1_sql = probability_sql(frozen["treatment"], frozen["features"])
    tie = "md5(CAST(row_id AS VARCHAR)), row_id"

    with duckdb.connect() as con:
        con.read_parquet(str(TEST)).create_view("test_data")

        # Rankings use only the frozen scores and the fixed tie-break.
        con.execute(f"""
            CREATE TEMP TABLE ranked AS
            WITH predictions AS (
                SELECT row_id, treatment, conversion,
                       {p0_sql} AS p0, {p1_sql} AS p1
                FROM test_data
            )
            SELECT row_id, treatment, conversion,
                   ROW_NUMBER() OVER (ORDER BY p1 DESC, {tie}) AS conv_rank,
                   ROW_NUMBER() OVER (ORDER BY (p1 - p0) DESC, {tie}) AS uplift_rank
            FROM predictions
        """)

        n, unique_ids, invalid = con.execute("""
            SELECT COUNT(*), COUNT(DISTINCT row_id),
                   COUNT(*) FILTER (WHERE treatment IS NULL OR treatment NOT IN (0, 1)
                                    OR conversion IS NULL OR conversion NOT IN (0, 1))
            FROM ranked
        """).fetchall()[0]
        if invalid:
            raise ValueError(f"Invalid treatment or conversion in {invalid:,} test rows.")
        if n != EXPECTED_ROWS or unique_ids != n:
            raise ValueError(f"Unexpected test data: {n:,} rows, {unique_ids:,} IDs.")

        groups = con.execute("""
            SELECT treatment, COUNT(*), SUM(conversion)
            FROM ranked GROUP BY treatment ORDER BY treatment
        """).fetchall()
        if [row[0] for row in groups] != [0, 1]:
            raise ValueError("Expected both treatment and control.")

        (_, n0, y0), (_, n1, y1) = groups
        p0, p1 = y0 / n0, y1 / n1
        lift, se = lift_and_se([(n0, y0), (n1, y1)])

        pooled = (y0 + y1) / n
        se_null = sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))
        p_value = 2 * norm.sf(abs(lift / se_null))

        lines = [
            "FINAL HELD-OUT A/B TEST",
            f"Test users: {n:,}",
            f"Control: {y0:,} conversions / {n0:,} users = {p0:.4%}",
            f"Treatment: {y1:,} conversions / {n1:,} users = {p1:.4%}",
            f"Absolute lift: {100 * lift:+.4f} percentage points",
            f"Relative lift: {lift / p0:+.2%}",
            f"Extra conversions per 100,000 eligible users: {lift * SCALE:+.2f}",
            (
                f"95% CI per 100,000: [{(lift - Z95 * se) * SCALE:+.2f}, "
                f"{(lift + Z95 * se) * SCALE:+.2f}]"
            ),
            f"Two-sided p-value: {p_value:.6g}",
            "\nPOLICY VALUES — extra conversions per 100,000 eligible users",
        ]

        for budget in (0.25, 0.10, 0.50):
            lines.extend(policy_result(con, n, budget, lift))

    report = "\n".join(lines) + "\n"
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
