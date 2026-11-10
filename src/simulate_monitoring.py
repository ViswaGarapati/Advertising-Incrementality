import csv
from pathlib import Path
from statistics import NormalDist

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/sequential_monitoring.csv"

SEED = 42
RUNS = 20_000
LOOKS = 5
CONTROL_PER_LOOK = 30_000
TREATMENT_PER_LOOK = 170_000
BASELINE = 2_423 / 1_257_772

rng = np.random.default_rng(SEED)
look_numbers = np.arange(1, LOOKS + 1)
run_ids = np.arange(RUNS)


def cumulative_rates(users_per_look, probability):
    # Each column adds a fresh batch of users to the same experiment.
    new_events = rng.binomial(
        users_per_look, probability, size=(RUNS, LOOKS)
    )
    cumulative_events = new_events.cumsum(axis=1)
    return cumulative_events / (users_per_look * look_numbers)


results = []

for extra_per_100k in (0, 40):
    true_lift = extra_per_100k / 100_000
    control = cumulative_rates(CONTROL_PER_LOOK, BASELINE)
    treated = cumulative_rates(TREATMENT_PER_LOOK, BASELINE + true_lift)
    observed_lift = treated - control

    # Two-sided pooled z-test, as in the main project.
    pooled = 0.85 * treated + 0.15 * control
    null_se = np.sqrt(
        pooled * (1 - pooled)
        * (1 / CONTROL_PER_LOOK + 1 / TREATMENT_PER_LOOK)
        / look_numbers
    )
    z_scores = observed_lift / null_se

    # Unpooled standard error for the interval on the conversion difference.
    interval_se = np.sqrt(
        (control * (1 - control) / CONTROL_PER_LOOK
         + treated * (1 - treated) / TREATMENT_PER_LOOK)
        / look_numbers
    )

    for method, alpha in [
        ("Fixed horizon", 0.05),
        ("Repeated 5% checks", 0.05),
        ("Bonferroni 1% checks", 0.05 / LOOKS),
    ]:
        cutoff = NormalDist().inv_cdf(1 - alpha / 2)
        crossed = np.abs(z_scores) >= cutoff

        if method == "Fixed horizon":
            crossed[:, :-1] = False

        rejected = crossed.any(axis=1)

        # Stop at the first crossing, or at the final look if none occurs.
        stop = np.where(rejected, crossed.argmax(axis=1), LOOKS - 1)
        estimate = observed_lift[run_ids, stop]
        margin = cutoff * interval_se[run_ids, stop]
        covered = np.abs(estimate - true_lift) <= margin

        total_per_look = CONTROL_PER_LOOK + TREATMENT_PER_LOOK
        results.append({
            "true_extra_per_100k": extra_per_100k,
            "method": method,
            "rejection_pct": round(100 * rejected.mean(), 3),
            "coverage_pct_at_stop": round(100 * covered.mean(), 3),
            "average_users": round(float(((stop + 1) * total_per_look).mean())),
        })

REPORT.parent.mkdir(parents=True, exist_ok=True)
with REPORT.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("True lift/100k | Method                 | Reject % | Coverage % | Avg users")
for row in results:
    print(
        f"{row['true_extra_per_100k']:>14} | {row['method']:<22} | "
        f"{row['rejection_pct']:>8.3f} | {row['coverage_pct_at_stop']:>10.3f} | "
        f"{row['average_users']:>9,}"
    )
print(f"\nSaved to {REPORT}")