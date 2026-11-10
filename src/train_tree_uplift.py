from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"

TRAIN = DATA / "train.parquet"
VALIDATION = DATA / "validation.parquet"
SCORES = DATA / "validation_tree_scores.parquet"
TEMP_SCORES = DATA / "validation_tree_scores.tmp.parquet"

FEATURES = [f"f{i}" for i in range(12)]
EXPECTED_VALIDATION_ROWS = 2_793_463
BATCH_SIZE = 65_536


def fit_arm(con, arm):
    """Fit one conversion model for the control or treatment group."""
    feature_sql = ", ".join(FEATURES)

    # Use the same training sample as the earlier regression model.
    frame = con.execute(
        f"""
        SELECT {feature_sql}, conversion
        FROM read_parquet(?)
        WHERE treatment = ?
          AND hash(row_id, 42) % 4 = 0
        ORDER BY row_id
        """,
        [str(TRAIN), arm],
    ).fetchdf()

    outcome = frame.pop("conversion")

    print(
        f"Fitting arm {arm}: {len(outcome):,} users, "
        f"{int(outcome.sum()):,} conversions",
        flush=True,
    )

    model = HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=500,
        l2_regularization=5.0,
        early_stopping=False,
        random_state=42,
    )
    model.fit(frame, outcome)
    return model


def main():
    for path in (TRAIN, VALIDATION):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input file: {path}")

    schema = pa.schema([
        ("row_id", pa.int64()),
        ("p_control", pa.float64()),
        ("p_treatment", pa.float64()),
        ("uplift", pa.float64()),
    ])

    with threadpool_limits(limits=2):
        with duckdb.connect() as con:
            control_model = fit_arm(con, arm=0)
            treatment_model = fit_arm(con, arm=1)

        print("Scoring validation users...", flush=True)
        rows_scored = 0

        # Read one batch at a time and write its predictions immediately.
        with pq.ParquetFile(VALIDATION) as source:
            with pq.ParquetWriter(TEMP_SCORES, schema, compression="zstd") as writer:
                for batch in source.iter_batches(
                    batch_size=BATCH_SIZE,
                    columns=["row_id", *FEATURES],
                ):
                    frame = batch.to_pandas()
                    row_ids = frame.pop("row_id")

                    p_control = control_model.predict_proba(frame)[:, 1]
                    p_treatment = treatment_model.predict_proba(frame)[:, 1]

                    scores = pa.Table.from_pydict(
                        {
                            "row_id": row_ids,
                            "p_control": p_control,
                            "p_treatment": p_treatment,
                            "uplift": p_treatment - p_control,
                        },
                        schema=schema,
                    )
                    writer.write_table(scores)
                    rows_scored += batch.num_rows

    # Check the finished Parquet file using a fresh DuckDB connection.
    with duckdb.connect() as con:
        saved_rows, unique_ids = con.execute(
            """
            SELECT COUNT(*), COUNT(DISTINCT row_id)
            FROM read_parquet(?)
            """,
            [str(TEMP_SCORES)],
        ).fetchall()[0]

    if not (rows_scored == saved_rows == unique_ids == EXPECTED_VALIDATION_ROWS):
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_ROWS:,} validation rows. "
            f"Scored {rows_scored:,}, saved {saved_rows:,}, "
            f"found {unique_ids:,} unique row IDs."
        )

    TEMP_SCORES.replace(SCORES)
    print(f"Saved {saved_rows:,} validation scores to {SCORES}")


if __name__ == "__main__":
    main()