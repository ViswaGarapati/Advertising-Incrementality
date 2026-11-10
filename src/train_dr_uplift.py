from pathlib import Path

import duckdb
import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
TRAIN = DATA / "train.parquet"
VALIDATION = DATA / "validation.parquet"
SCORES = DATA / "validation_dr_scores.parquet"
MODEL = DATA / "dr_uplift_model.joblib"
FEATURES = [f"f{i}" for i in range(12)]


def logistic_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, solver="lbfgs"),
    )


def main():
    with duckdb.connect() as con:
        frame = con.execute(
            f"""
            SELECT {", ".join(FEATURES)}, treatment, conversion
            FROM read_parquet(?)
            WHERE hash(row_id, 42) % 4 = 0
            ORDER BY row_id
            """,
            [str(TRAIN)],
        ).fetchdf()

    treatment = frame.pop("treatment").to_numpy(dtype=np.int8)
    outcome = frame.pop("conversion").to_numpy(dtype=np.int8)
    x = frame.to_numpy(dtype=np.float64)
    del frame

    # Spread rare conversions from both arms across the two folds.
    strata = 2 * treatment + outcome
    folds = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    pseudo = np.full(len(outcome), np.nan)

    print(f"Training users: {len(outcome):,}", flush=True)

    with threadpool_limits(limits=2):
        for fold, (fit, hold) in enumerate(folds.split(x, strata), start=1):
            print(f"Cross-fitting fold {fold}/2...", flush=True)
            x_hold = x[hold]
            predictions = []

            for arm in (0, 1):
                arm_fit = fit[treatment[fit] == arm]
                model = logistic_model()
                model.fit(x[arm_fit], outcome[arm_fit])
                predictions.append(model.predict_proba(x_hold)[:, 1])

            p0, p1 = predictions

            # Estimate treatment probability in the released benchmark.
            assignment = logistic_model()
            assignment.fit(x[fit], treatment[fit])
            e_raw = assignment.predict_proba(x_hold)[:, 1]

            # Limit extreme inverse weights and report how often this occurs.
            e = np.clip(e_raw, 0.02, 0.98)
            t = treatment[hold]
            y = outcome[hold]

            pseudo[hold] = (
                p1 - p0
                + t * (y - p1) / e
                - (1 - t) * (y - p0) / (1 - e)
            )

            print(
                f"  Held-out users: {len(hold):,} | "
                f"Propensities clipped: {np.mean(e != e_raw):.3%}",
                flush=True,
            )

        if not np.isfinite(pseudo).all():
            raise ValueError("Some training rows have missing or infinite targets.")

        print("Fitting final uplift model...", flush=True)
        final_model = HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.05,
            max_leaf_nodes=7,
            min_samples_leaf=1000,
            l2_regularization=5.0,
            early_stopping=False,
            random_state=42,
        )
        final_model.fit(x, pseudo)
        del x, pseudo

        # Save the fitted ranking rule for later use on the final test set.
        temp_model = MODEL.with_suffix(".tmp.joblib")
        joblib.dump({"features": FEATURES, "model": final_model}, temp_model)
        temp_model.replace(MODEL)

        print("Scoring validation users...", flush=True)
        schema = pa.schema([("row_id", pa.int64()), ("uplift", pa.float64())])
        temporary = SCORES.with_suffix(".tmp.parquet")

        with pq.ParquetFile(VALIDATION) as source:
            expected = source.metadata.num_rows
            with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
                for batch in source.iter_batches(
                    batch_size=65_536, columns=["row_id", *FEATURES]
                ):
                    data = batch.to_pandas()
                    ids = data.pop("row_id")
                    uplift = final_model.predict(data[FEATURES].to_numpy())
                    if not np.isfinite(uplift).all():
                        raise ValueError("Found a nonfinite validation score.")
                    writer.write_table(pa.Table.from_pydict(
                        {"row_id": ids, "uplift": uplift}, schema=schema
                    ))

    with duckdb.connect() as con:
        rows, unique_ids = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT row_id) FROM read_parquet(?)",
            [str(temporary)],
        ).fetchall()[0]

    if rows != expected or unique_ids != expected:
        raise ValueError(f"Score check failed: {rows:,} rows, {unique_ids:,} IDs.")

    temporary.replace(SCORES)
    print(f"Saved {rows:,} validation scores to {SCORES}")
    print(f"Saved fitted model to {MODEL}")


if __name__ == "__main__":
    main()