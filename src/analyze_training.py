from pathlib import Path
import math

import duckdb
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
data_file = PROJECT_ROOT / "data/processed/train.parquet"
report_file = PROJECT_ROOT / "reports/training_ab_results.txt"

if not data_file.exists():
    raise FileNotFoundError(f"Dataset not found: {data_file}")

# Read only the training set and summarize each treatment group.
con = duckdb.connect()

try:
    rows = con.execute(
        """
        SELECT
            treatment,
            COUNT(*) AS users,
            SUM(conversion) AS conversions
        FROM read_parquet(?)
        GROUP BY treatment
        ORDER BY treatment
        """,
        [str(data_file)],
    ).fetchall()
finally:
    con.close()

groups = {
    int(treatment): (int(users), int(conversions))
    for treatment, users, conversions in rows
}

if set(groups) != {0, 1}:
    raise ValueError("Expected both treatment and control groups.")

n_control, y_control = groups[0]
n_treatment, y_treatment = groups[1]

# Check whether the normal approximation is reasonable.
event_counts = [
    y_control,
    n_control - y_control,
    y_treatment,
    n_treatment - y_treatment,
]

if min(event_counts) < 10:
    raise ValueError(
        "Too few conversions or non-conversions for this approximation."
    )

# Conversion rates and treatment effect.
p_control = y_control / n_control
p_treatment = y_treatment / n_treatment

absolute_lift = p_treatment - p_control
relative_lift = absolute_lift / p_control

# Unpooled standard error for the 95% confidence interval.
se = math.sqrt(
    p_treatment * (1 - p_treatment) / n_treatment
    + p_control * (1 - p_control) / n_control
)

critical_value = norm.ppf(0.975)
ci_low = absolute_lift - critical_value * se
ci_high = absolute_lift + critical_value * se

# Pooled standard error for testing H0: equal conversion rates.
p_pooled = (
    (y_treatment + y_control)
    / (n_treatment + n_control)
)

se_null = math.sqrt(
    p_pooled * (1 - p_pooled)
    * (1 / n_treatment + 1 / n_control)
)

z_stat = absolute_lift / se_null
p_value = 2 * norm.sf(abs(z_stat))

treatment_share = n_treatment / (n_treatment + n_control)

report = f"""EXPLORATORY A/B RESULTS — TRAINING SET

Control users: {n_control:,}
Treatment users: {n_treatment:,}
Treatment allocation: {treatment_share:.2%}

Control conversions: {y_control:,}
Treatment conversions: {y_treatment:,}

Control conversion rate: {p_control:.4%}
Treatment conversion rate: {p_treatment:.4%}

Absolute lift: {absolute_lift * 100:.4f} percentage points
Relative lift: {relative_lift:.2%}

95% CI for absolute lift:
[{ci_low * 100:.4f}, {ci_high * 100:.4f}] percentage points

Estimated additional conversions per 100,000 eligible users:
{absolute_lift * 100_000:.2f}
95% CI: [{ci_low * 100_000:.2f}, {ci_high * 100_000:.2f}]

Z-statistic: {z_stat:.4f}
Two-sided p-value: {p_value:.6g}

These results are exploratory and describe the released benchmark.
They do not establish actual campaign profitability.
"""

print(report)

report_file.parent.mkdir(parents=True, exist_ok=True)
report_file.write_text(report, encoding="utf-8")

print(f"Report saved to: {report_file}")