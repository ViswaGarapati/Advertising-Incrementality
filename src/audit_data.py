from pathlib import Path
import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[1]
data_file = PROJECT_ROOT / "data/processed/criteo.parquet"

if not data_file.exists():
    raise FileNotFoundError(f"Dataset not found: {data_file}")

con = duckdb.connect()

try:
    # Give the Parquet file a name we can use in SQL queries.
    con.read_parquet(str(data_file)).create_view("dataset")

    schema = con.execute("DESCRIBE dataset").fetchall()
    columns = [column[0] for column in schema]

    expected = [f"f{i}" for i in range(12)] + [
        "treatment", "conversion", "visit", "exposure"
    ]

    print("\nCOLUMN CHECK")
    print("Missing columns:", sorted(set(expected) - set(columns)))
    print("Unexpected columns:", sorted(set(columns) - set(expected)))

    print("\nCOLUMN TYPES")
    for column in schema:
        print(f"{column[0]}: {column[1]}")

    # Count missing values in all columns.
    expressions = [
        f'COUNT(*) - COUNT("{name}")'
        for name in columns
    ]

    missing_counts = con.execute(
        "SELECT " + ", ".join(expressions) + " FROM dataset"
    ).fetchone()

    print("\nMISSING VALUES")
    for name, count in zip(columns, missing_counts):
        print(f"{name}: {count:,}")

    # Missing entries are counted above; this checks other invalid values.
    print("\nINVALID BINARY VALUES")
    for name in ["treatment", "conversion", "visit", "exposure"]:
        if name not in columns:
            print(f"{name}: column missing")
            continue

        invalid_count = con.execute(
            f"""
            SELECT COUNT(*)
            FROM dataset
            WHERE "{name}" NOT IN (0, 1)
            """
        ).fetchone()[0]

        print(f"{name}: {invalid_count:,}")

finally:
    con.close()