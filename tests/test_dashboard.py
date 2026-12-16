"""Exercise the app in process. No browser or raw dataset is required."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.results import REPORTS

DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard.py"


def panels(app):
    return "\n".join(el.proto.body for el in app.get("html"))


class DashboardTests(TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(DASHBOARD), default_timeout=15).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def test_budget_changes_estimate_interval_and_context(self):
        self.assertEqual(self.app.segmented_control[0].value, 25)
        self.assertIn("Primary comparison", panels(self.app))
        self.assertIn("699,243", panels(self.app))
        for budget, counts, estimate, low, high in [
            (10, "279,698", "+4.67", "-0.48", "+9.81"),
            (50, "1,398,486", "+2.24", "-2.17", "+6.65"),
        ]:
            self.app.segmented_control[0].set_value(budget).run()
            self.assertFalse(self.app.exception)
            for label in (counts, estimate, low, high, "Exploratory comparison"):
                self.assertIn(label, panels(self.app))

    def test_margin_price_and_targeting_inputs(self):
        self.assertIn("0.8673", panels(self.app))
        self.assertIn("-1,990.00", panels(self.app))
        self.app.radio[0].set_value((25, 50)).run()
        self.assertIn("0.4200", panels(self.app))
        self.app.selectbox[0].set_value("uplift").run()
        self.app.number_input[1].set_value(4.00).run()
        self.assertEqual(self.app.dataframe[0].value.iloc[1]["Net contribution"], "₹-1,130.00")
        self.app.number_input[0].set_value(0.0).run()
        self.assertEqual(self.app.dataframe[0].value.iloc[0]["Net contribution"], "₹-40,000.00")
        self.assertFalse(self.app.exception)

    def test_monitoring_switch(self):
        self.assertIn("14.25%", panels(self.app))
        self.app.radio[1].set_value(40).run()
        self.assertFalse(self.app.exception)
        self.assertIn("90.34%", panels(self.app))
        self.assertIn("Power", self.app.dataframe[1].value.columns)

    def test_incomplete_monitoring_file_does_not_hide_experiment(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "final_test_results.txt").write_bytes(
                (REPORTS / "final_test_results.txt").read_bytes()
            )
            (path / "sequential_monitoring.csv").write_text("bad,data\n1,2\n", encoding="utf-8")
            with patch("src.results.REPORTS", path):
                self.app.run()
            self.assertFalse(self.app.exception)
            self.assertIn("sequential_monitoring.csv", self.app.error[0].value)
            self.assertIn("116.50", panels(self.app))
