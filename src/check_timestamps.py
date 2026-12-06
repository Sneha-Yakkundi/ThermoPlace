
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AZURE_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "azure"

CPU_FILE = (
    AZURE_DATA_DIR
    / "trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz"
)

COLUMNS = [
    "timestamp",
    "vm id",
    "min cpu",
    "max cpu",
    "avg cpu",
]


def main() -> None:
    print("Checking the first 10 records...")
    first = pd.read_csv(
        CPU_FILE,
        compression="gzip",
        header=None,
        names=COLUMNS,
        nrows=10,
    )
    print(first[["timestamp", "vm id", "avg cpu"]].to_string(index=False))

    print("\nChecking the timestamp distribution in the first 1 million rows...")
    chunks = pd.read_csv(
        CPU_FILE,
        compression="gzip",
        header=None,
        names=COLUMNS,
        usecols=["timestamp"],
        chunksize=100_000,
    )

    timestamps = []
    rows_checked = 0

    for chunk in chunks:
        timestamps.extend(chunk["timestamp"].tolist())
        rows_checked += len(chunk)

        if rows_checked >= 1_000_000:
            break

    values = pd.Series(timestamps)

    print(f"Rows checked: {len(values):,}")
    print(f"Unique timestamps: {values.nunique():,}")
    print(f"Minimum timestamp: {values.min()}")
    print(f"Maximum timestamp: {values.max()}")
    print("\nMost frequent timestamps:")
    print(values.value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
