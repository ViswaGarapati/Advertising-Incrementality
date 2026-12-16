"""Small Parquet fixtures exercise the audit and policy estimators without Criteo rows."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src import audit_data, final_test, freeze_regression
from src.results import parse_experiment


class PipelineTests(TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "fixture.parquet"
        self.fields = {name: [0.1, 1.0] for name in audit_data.FEATURES}
        self.fields.update({name: [0, 1] for name in audit_data.FLAGS})

    def audit(self, fields):
        pq.write_table(pa.table(fields), self.path)
        with redirect_stdout(StringIO()):
            audit_data.audit(self.path, expected_rows=2)

    def test_valid_data(self):
        self.audit(self.fields)

    def test_invalid_data_stops_pipeline(self):
        for field, values, reason in [
            ("f0", [0.0, np.nan], "Nonfinite f0"),
            ("f11", [np.inf, 1.0], "Nonfinite f11"),
            ("f1", [None, 1.0], "Missing f1"),
            ("visit", [0, 2], "Invalid visit"),
            ("conversion", [1, None], "Missing conversion"),
            ("treatment", [1, 1], "Assignment groups"),
            ("f1", ["text", "text"], "numeric column"),
            ("extra", [1, 1], "unexpected columns"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                self.audit({**self.fields, field: values})
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            self.audit({k: v for k, v in self.fields.items() if k != "visit"})

    def test_identical_audiences_cancel_paired_variance(self):
        with duckdb.connect() as con:
            con.execute("""
                CREATE TABLE ranked AS SELECT i AS conv_rank, i AS uplift_rank,
                       i % 2 AS treatment, (i < 3)::INT AS conversion
                FROM range(1, 17) r(i)
            """)
            report = final_test.policy_result(con, 16, 0.25, 0)
            self.assertIn("Paired 95% CI: [+0.00, +0.00]", report)
            self.assertIn("Target audience overlap: 100.00%", report)
            with self.assertRaisesRegex(ValueError, "no treatment or control"):
                final_test.policy_result(con, 16, 0.05, 0)

    def test_tied_scores_and_reordered_rows(self):
        # Constant features force every score to tie. Row order must not select an arm.
        n = 1000
        ids = np.arange(n)
        fields = {name: np.ones(n) for name in audit_data.FEATURES}
        fields.update(row_id=ids, treatment=ids // 500, conversion=(ids % 7 == 0).astype(int))
        fixture = pa.table(fields)
        output = self.path.parent / "held_out.txt"
        reports = []
        for table in [fixture, fixture.take(ids[::-1])]:
            pq.write_table(table, self.path)
            with (
                patch.multiple(final_test, TEST=self.path, REPORT=output, EXPECTED_ROWS=n),
                redirect_stdout(StringIO()),
            ):
                final_test.main()
            reports.append(parse_experiment(output.read_text(encoding="utf-8")))
        self.assertEqual(reports[0], reports[1])
        for policy in reports[0].policies.values():
            self.assertEqual(policy.overlap, 100)
            self.assertEqual(policy.gap, 0)

    def test_validation_mismatch_preserves_frozen_model(self):
        directory = self.path.parent
        model = directory / "frozen.json"
        model.write_text("original", encoding="utf-8")
        ids = list(range(8))
        data = {f: ids for f in freeze_regression.FEATURES}
        pq.write_table(pa.table({"row_id": ids, **data}), self.path)
        scores = directory / "scores.parquet"
        falling = [1 - i / 10 for i in ids]
        pq.write_table(
            pa.table(
                {"row_id": ids, "p_control": [0.1] * 8, "p_treatment": falling, "uplift": falling}
            ),
            scores,
        )
        candidate = {"intercept": 0, "slopes": [0.1] * 12}
        with (
            patch.multiple(
                freeze_regression,
                MODEL=model,
                VALIDATION=self.path,
                ORIGINAL=scores,
                EXPECTED_ROWS=len(ids),
            ),
            patch.object(freeze_regression, "fit_arm", return_value=candidate),
            redirect_stdout(StringIO()),
            self.assertRaisesRegex(RuntimeError, "changed"),
        ):
            freeze_regression.main()
        self.assertEqual(model.read_text(encoding="utf-8"), "original")
