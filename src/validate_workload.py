
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_FILE = PROJECT_ROOT / "data" / "processed" / "azure_cpu_sample.csv"


def main() -> None:
    if not SAMPLE_FILE.is_file():
        raise FileNotFoundError(
            f"Workload sample not found: {SAMPLE_FILE}"
        )

    data = pd.read_csv(SAMPLE_FILE)

    required_columns = {
        "timestamp",
        "vm id",
        "min cpu",
        "max cpu",
        "avg cpu",
    }

    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    print("=== Dataset validation ===")
    print(f"Total records: {len(data):,}")
    print(f"Unique VMs: {data['vm id'].nunique():,}")
    print(f"Unique timestamps: {data['timestamp'].nunique():,}")
    print(f"Missing values:\n{data[list(required_columns)].isna().sum()}")

    print("\n=== Readings per VM ===")
    readings_per_vm = data.groupby("vm id")["timestamp"].nunique()
    print(readings_per_vm.describe())

    repeated = readings_per_vm[readings_per_vm > 1]
    print(f"VMs with multiple timestamps: {len(repeated):,}")

    print("\n=== CPU range checks ===")
    for column in ["min cpu", "max cpu", "avg cpu"]:
        print(
            f"{column}: min={data[column].min():.3f}, "
            f"max={data[column].max():.3f}"
        )

    inconsistent = (
        (data["min cpu"] > data["max cpu"])
        | (data["avg cpu"] < data["min cpu"])
        | (data["avg cpu"] > data["max cpu"])
    )
    print(f"Rows with inconsistent CPU ranges: {inconsistent.sum():,}")

    print("\n=== Example VM timeline ===")
    vm_id = data["vm id"].value_counts().index[0]
    timeline = data.loc[data["vm id"] == vm_id].sort_values("timestamp")
    print(timeline.to_string(index=False))


if __name__ == "__main__":
    main()
