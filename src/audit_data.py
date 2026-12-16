"""Check the raw benchmark schema and values in one pass before splitting."""

from pathlib import Path

import duckdb

DATA = Path(__file__).resolve().parents[1] / "data/processed/criteo.parquet"
FEATURES = [f"f{i}" for i in range(12)]
FLAGS = ["treatment", "conversion", "visit", "exposure"]
EXPECTED_ROWS = 13_979_592
NUMERIC = {
    "tinyint",
    "smallint",
    "integer",
    "bigint",
    "hugeint",
    "utinyint",
    "usmallint",
    "uinteger",
    "ubigint",
    "uhugeint",
    "float",
    "double",
    "decimal",
}


def audit(path=DATA, expected_rows=EXPECTED_ROWS):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with duckdb.connect() as con:
        dataset = con.read_parquet(str(path))
        columns = FEATURES + FLAGS
        missing = sorted(set(columns) - set(dataset.columns))
        extra = sorted(set(dataset.columns) - set(columns))
        if missing or extra:
            raise ValueError(f"Missing columns {missing}, unexpected columns {extra}.")

        print("COLUMN TYPES")
        for name, dtype in zip(dataset.columns, dataset.types, strict=True):
            print(f"{name}: {dtype}")
            if dtype.id not in NUMERIC:
                raise ValueError(f"Expected a numeric column for {name}, found {dtype}.")

        # COUNT(*) - COUNT(column) counts NULLs separately from NaN and infinity.
        checks = {
            "Rows": "COUNT(*)",
            "Assignment groups": "COUNT(DISTINCT treatment)",
            **{f"Missing {c}": f"COUNT(*) - COUNT({c})" for c in columns},
            **{f"Nonfinite {c}": f"COUNT(*) FILTER (WHERE NOT isfinite({c}))" for c in FEATURES},
            **{f"Invalid {c}": f"COUNT(*) FILTER (WHERE {c} NOT IN (0, 1))" for c in FLAGS},
        }
        dataset.create_view("dataset")
        sql = "SELECT " + ", ".join(checks.values()) + " FROM dataset"
        counts = dict(zip(checks, con.execute(sql).fetchall()[0], strict=True))

    print("\nDATA CHECKS")
    expected = {"Rows": expected_rows, "Assignment groups": 2}
    failures = []
    for name, count in counts.items():
        print(f"{name}: {count:,}")
        if count != expected.get(name, 0):
            failures.append(f"{name} = {count:,} (expected {expected.get(name, 0):,})")
    if failures:
        raise ValueError("Data audit failed. " + ", ".join(failures))
    print("\nData audit passed.")


if __name__ == "__main__":
    audit()
