"""Shared scenario calculations for the CSV export and dashboard."""

import csv
from itertools import product
from math import isfinite

if __package__:
    from .results import REPORTS, SCALE, parse_experiment
else:  # Also support python src/economic_scenarios.py.
    from results import REPORTS, SCALE, parse_experiment


MARGINS = (500, 1000, 2500)
COSTS = (0.50, 1.00, 2.00)


def scenarios(experiment, margins=MARGINS, costs=COSTS):
    """Apply a uniform cost per target to the nominal budget per 100k eligible users."""
    for budget, policy in experiment.policies.items():
        targeted = SCALE * budget / 100
        for name, extra in policy.values.items():
            for margin, cost in product(margins, costs):
                if not (isfinite(margin) and isfinite(cost) and margin >= 0 and cost >= 0):
                    raise ValueError("Margin and cost must be finite and nonnegative.")
                yield {
                    "budget_pct": budget,
                    "policy": name,
                    "margin_per_conversion_inr": margin,
                    "cost_per_target_inr": cost,
                    "extra_conversions_per_100k_eligible": extra,
                    "net_contribution_per_100k_eligible_inr": round(
                        extra * margin - targeted * cost, 2
                    ),
                    "break_even_cost_per_target_inr": round(extra * margin / targeted, 4),
                }


def main():
    experiment = parse_experiment((REPORTS / "final_test_results.txt").read_text(encoding="utf-8"))
    rows = list(scenarios(experiment))
    output = REPORTS / "economic_scenarios.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} scenarios to {output}")


if __name__ == "__main__":
    main()
