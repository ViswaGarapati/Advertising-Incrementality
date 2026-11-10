from pathlib import Path
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
data_dir = PROJECT_ROOT / "data/processed"
input_file = data_dir / "criteo.parquet"

SEED = 42
BATCH_SIZE = 65_536

names = ["train", "validation", "test"]
output_files = {
    name: data_dir / f"{name}.parquet"
    for name in names
}

if not input_file.exists():
    raise FileNotFoundError(f"Dataset not found: {input_file}")

for path in output_files.values():
    if path.exists():
        raise FileExistsError(f"Output already exists: {path}")

# A fixed seed makes the random assignments reproducible
# for the same input file, row order, and software environment.
rng = np.random.Generator(np.random.PCG64(SEED))

source = pq.ParquetFile(input_file)

# Add a row number for tracking records across the split.
schema = source.schema_arrow.append(
    pa.field("row_id", pa.int64())
)

counts = {name: 0 for name in names}
offset = 0

print("Splitting the dataset...", flush=True)

with ExitStack() as stack:
    writers = {
        name: stack.enter_context(
            pq.ParquetWriter(path, schema, compression="zstd")
        )
        for name, path in output_files.items()
    }

    for batch in source.iter_batches(batch_size=BATCH_SIZE):
        table = pa.Table.from_batches([batch])
        n = table.num_rows

        row_ids = np.arange(offset, offset + n, dtype=np.int64)
        table = table.append_column("row_id", pa.array(row_ids))

        # Assign each row using a random number between 0 and 1.
        draw = rng.random(n)

        masks = {
            "train": draw < 0.6,
            "validation": (draw >= 0.6) & (draw < 0.8),
            "test": draw >= 0.8,
        }

        for name, mask in masks.items():
            subset = table.filter(pa.array(mask))
            writers[name].write_table(subset)
            counts[name] += subset.num_rows

        offset += n

# Verify the saved files contain the expected number of rows.
for name, path in output_files.items():
    saved_count = pq.ParquetFile(path).metadata.num_rows
    if saved_count != counts[name]:
        raise RuntimeError(f"Row-count mismatch in {name}")

if sum(counts.values()) != source.metadata.num_rows:
    raise RuntimeError("Total row count does not match the source")

print("\nSPLIT COMPLETE")
for name in names:
    percentage = 100 * counts[name] / offset
    print(f"{name}: {counts[name]:,} rows ({percentage:.2f}%)")

print(f"\nTotal: {offset:,} rows")
print("Saved row-count checks passed.")