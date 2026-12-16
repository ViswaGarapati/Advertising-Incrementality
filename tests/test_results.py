"""Reproduce the published numbers using only the checked-in reports."""

import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from src.economic_scenarios import scenarios
from src.plot_results import comparison_svg
from src.results import REPORTS, SCALE, parse_experiment

REPORT = (REPORTS / "final_test_results.txt").read_text(encoding="utf-8")


class ReportTests(TestCase):
    def setUp(self):
        self.result = parse_experiment(REPORT)

    def test_pooled_test_and_unpooled_interval_from_counts(self):
        a, b = self.result.control, self.result.treatment
        pooled = (a.events + b.events) / (a.users + b.users)
        difference = b.rate - a.rate
        null_se = math.sqrt(pooled * (1 - pooled) * (1 / a.users + 1 / b.users))
        p = math.erfc(abs(difference / null_se) / math.sqrt(2))
        se = math.sqrt(a.rate * (1 - a.rate) / a.users + b.rate * (1 - b.rate) / b.users)
        self.assertTrue(math.isclose(self.result.p_value, p, rel_tol=5e-6))
        self.assertEqual(self.result.lift, round(SCALE * difference, 2))
        self.assertEqual(self.result.low, round(SCALE * (difference - 1.959964 * se), 2))
        self.assertEqual(self.result.high, round(SCALE * (difference + 1.959964 * se), 2))

    def test_policy_counts_and_unrounded_contrast(self):
        policies = self.result.policies
        self.assertEqual(set(policies), {10, 25, 50})
        self.assertEqual(policies[25].targeted, 699_243)
        self.assertEqual(policies[10].gap, 4.67)
        self.assertEqual(
            (policies[25].gap, policies[25].low, policies[25].high), (0.72, -4.14, 5.59)
        )
        for percent, policy in policies.items():
            self.assertEqual(policy.targeted, math.ceil(self.result.users * percent / 100))
            self.assertLess(policy.low, 0)
            self.assertGreater(policy.high, 0)

    def test_incomplete_or_inconsistent_reports_fail(self):
        for old, new in [
            ("699,243", "699,244"),
            ("+5.59", "-5.59"),
            ("99.59", "nan"),
            ("29.13", "28.13"),
            ("825 conversions", "812 conversions"),
            ("Budget: 25%", "Budget: 10%"),
            ("Budget: 10%", "Missing: 10%"),
        ]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                parse_experiment(REPORT.replace(old, new))

    def test_readme_plot_matches_saved_estimates(self):
        plot = (REPORTS / "targeting_comparison.svg").read_text(encoding="utf-8")
        self.assertEqual(comparison_svg(self.result), plot)
        self.assertIn("[-4.14, +5.59]", plot)

    def test_saved_scenario_grid(self):
        with (REPORTS / "economic_scenarios.csv").open(encoding="utf-8") as file:
            saved = list(csv.DictReader(file))
        grid = list(scenarios(self.result))
        self.assertEqual(len(grid), 81)
        self.assertEqual(saved, [{k: str(v) for k, v in row.items()} for row in grid])

    def test_break_even_zero_cost_and_losses(self):
        for cost, net in [(0, 99_590), (1, 74_590), (3.9836, 0), (4, -410)]:
            rows = list(scenarios(self.result, [1000], [cost]))
            self.assertEqual(len(rows), 9)
            target = next(
                row for row in rows if row["budget_pct"] == 25 and row["policy"] == "conversion"
            )
            self.assertEqual(target["net_contribution_per_100k_eligible_inr"], net)
            self.assertEqual(target["break_even_cost_per_target_inr"], 3.9836)
        with self.assertRaises(ValueError):
            list(scenarios(self.result, [1000], [-1]))

    def test_seeded_simulation_reproduces_all_six_rows(self):
        # Run the script in a temporary project so the reference CSV stays untouched.
        with TemporaryDirectory() as folder:
            script = Path(folder) / "src/simulate_monitoring.py"
            script.parent.mkdir()
            shutil.copyfile(REPORTS.parent / "src" / script.name, script)
            subprocess.run([sys.executable, str(script)], check=True, capture_output=True)
            generated = Path(folder) / "reports/sequential_monitoring.csv"
            saved = REPORTS / generated.name
            self.assertEqual(
                generated.read_text(encoding="utf-8"), saved.read_text(encoding="utf-8")
            )
