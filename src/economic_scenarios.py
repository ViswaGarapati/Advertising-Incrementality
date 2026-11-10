import csv
import re
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
reports = ROOT / "reports"
text = (reports / "final_test_results.txt").read_text(encoding="utf-8")

margins = [500, 1000, 2500]
costs = [0.50, 1.00, 2.00]
policies = {
    "Conversion targeting": "conversion",
    "Regression uplift targeting": "uplift",
    "Random targeting (expected)": "random",
}

rows = []
budget = None

for line in text.splitlines():
    match = re.match(r"^Budget: (\d+)%", line)
    if match:
        budget = int(match.group(1))
        continue

    label, _, value = line.partition(":")
    if budget is None or label not in policies:
        continue

    extra = float(value)
    targeted = 100_000 * budget / 100

    for margin, cost in product(margins, costs):
        rows.append({
            "budget_pct": budget,
            "policy": policies[label],
            "margin_per_conversion_inr": margin,
            "cost_per_target_inr": cost,
            "extra_conversions_per_100k_eligible": extra,
            "net_contribution_per_100k_eligible_inr": round(
                extra * margin - targeted * cost, 2
            ),
            "break_even_cost_per_target_inr": round(extra * margin / targeted, 4),
        })

if len(rows) != 81:
    raise ValueError(f"Expected 81 scenarios from the final report, found {len(rows)}.")

output = reports / "economic_scenarios.csv"
with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved {len(rows)} scenarios to {output}")