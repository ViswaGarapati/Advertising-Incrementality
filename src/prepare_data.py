from pathlib import Path
import duckdb

# Find the project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

raw_file = (
    PROJECT_ROOT / "data/raw/criteo-research-uplift-v2.1.csv.gz"
)
output_file = PROJECT_ROOT / "data/processed/criteo.parquet"

if not raw_file.exists():
    raise FileNotFoundError(f"Dataset not found: {raw_file}")

if output_file.exists():
    raise FileExistsError(f"Output already exists: {output_file}")

output_file.parent.mkdir(parents=True, exist_ok=True)

con = duckdb.connect()
con.execute("SET memory_limit = '1GB'")
con.execute("SET threads = 2")

try:
    print("Converting the dataset to Parquet...", flush=True)

    con.read_csv(str(raw_file), header=True).write_parquet(
        str(output_file),
        compression="zstd",
    )

    row_count = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)",
        [str(output_file)],
    ).fetchone()[0]

    size_mb = output_file.stat().st_size / (1024 ** 2)

    print(f"Saved: {output_file}")
    print(f"Rows: {row_count:,}")
    print(f"File size: {size_mb:.1f} MiB")

finally:
    con.close()