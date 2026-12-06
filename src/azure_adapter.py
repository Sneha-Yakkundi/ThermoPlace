
"""Convert validated Azure records into ThermoPlace VM objects."""

from pathlib import Path

import pandas as pd

from src.models import VM

ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "azure_workload.csv"

CPU_BUCKET = "vm virtual core count bucket"
MEMORY_BUCKET = "vm memory (gb) bucket"

REQUIRED_COLUMNS = {
    "timestamp",
    "vm id",
    "avg cpu",
    CPU_BUCKET,
    MEMORY_BUCKET,
}

# Supported numeric bucket labels in the Azure VM metadata.
# These are the values used by the dataset's VM metadata table.
SUPPORTED_CPU_BUCKETS = {2, 4, 8, 24}
SUPPORTED_MEMORY_BUCKETS = {2, 4, 8, 32, 64}


def load_azure_workload(
    path: Path = INPUT_FILE,
    max_vms: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Azure workload and separate supported from overflow VMs.

    By default, all VMs in the processed workload are retained.
    Set max_vms explicitly only when a smaller experiment is intended.
    """
    if max_vms is not None and max_vms <= 0:
        raise ValueError("max_vms must be positive or None.")

    if not path.is_file():
        raise FileNotFoundError(f"Workload file not found: {path}")

    data = pd.read_csv(path, dtype={"vm id": "string"})

    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data["timestamp"] = pd.to_numeric(data["timestamp"], errors="coerce")
    data["avg cpu"] = pd.to_numeric(data["avg cpu"], errors="coerce")

    data[CPU_BUCKET] = (
        data[CPU_BUCKET].astype("string").str.strip()
    )
    data[MEMORY_BUCKET] = (
        data[MEMORY_BUCKET].astype("string").str.strip()
    )

    valid = (
        data["vm id"].notna()
        & data["timestamp"].notna()
        & data["timestamp"].ge(0)
        & data["avg cpu"].between(0, 100)
    )

    invalid_count = int((~valid).sum())
    data = data.loc[valid].copy()

    data[CPU_BUCKET] = pd.to_numeric(
        data[CPU_BUCKET], errors="coerce"
    )
    data[MEMORY_BUCKET] = pd.to_numeric(
        data[MEMORY_BUCKET], errors="coerce"
    )

    supported = (
        data[CPU_BUCKET].isin(SUPPORTED_CPU_BUCKETS)
        & data[MEMORY_BUCKET].isin(SUPPORTED_MEMORY_BUCKETS)
    )

    supported_data = data.loc[supported].copy()
    overflow = data.loc[~supported].copy()

    # Limit by distinct VM IDs only when explicitly requested.
    if max_vms is not None:
        selected_ids = (
            supported_data["vm id"]
            .drop_duplicates()
            .head(max_vms)
        )
        supported_data = supported_data[
            supported_data["vm id"].isin(selected_ids)
        ].copy()

    supported_data[CPU_BUCKET] = supported_data[CPU_BUCKET].astype(int)
    supported_data[MEMORY_BUCKET] = (
        supported_data[MEMORY_BUCKET].astype(int)
    )

    # Keep resource bucket values and lifecycle timestamps in the data.
    print("=== Azure workload loading ===")
    print(f"Valid records: {len(data):,}")
    print(f"Invalid records excluded: {invalid_count:,}")
    print(f"Supported records: {len(supported_data):,}")
    print(f"Supported unique VMs: {supported_data['vm id'].nunique():,}")
    print(f"Overflow/unsupported records: {len(overflow):,}")
    print(f"Overflow/unsupported unique VMs: {overflow['vm id'].nunique():,}")

    if not overflow.empty:
        print("\nUnsupported resource bucket combinations:")
        print(
            overflow[[CPU_BUCKET, MEMORY_BUCKET]]
            .value_counts(dropna=False)
            .to_string()
        )

    return supported_data, overflow


def row_to_vm(row: pd.Series) -> VM:
    """Convert one supported Azure workload row into a simulator VM.

    The numeric metadata buckets are used as resource requirements.
    Average CPU is interpreted as workload utilization percentage.
    """
    cpu_bucket = int(row[CPU_BUCKET])
    memory_bucket = int(row[MEMORY_BUCKET])

    if cpu_bucket not in SUPPORTED_CPU_BUCKETS:
        raise ValueError(f"Unsupported vCPU bucket: {cpu_bucket}")

    if memory_bucket not in SUPPORTED_MEMORY_BUCKETS:
        raise ValueError(f"Unsupported memory bucket: {memory_bucket}")

    return VM(
        vm_id=str(row["vm id"]),
        vcpus=cpu_bucket,
        memory_gb=float(memory_bucket),
        cpu_utilization=float(row["avg cpu"]),
        created_at=(
            int(row["timestamp vm created"])
            if pd.notna(row.get("timestamp vm created"))
            else None
        ),
        deleted_at=(
            int(row["timestamp vm deleted"])
            if pd.notna(row.get("timestamp vm deleted"))
            else None
        ),
    )


def main() -> None:
    data, overflow = load_azure_workload()

    print("\n=== Azure adapter validation ===")
    print(f"Supported workload rows: {len(data):,}")
    print(f"Supported unique VMs: {data['vm id'].nunique():,}")
    print(f"Overflow/unsupported rows: {len(overflow):,}")
    print(
        f"Unique timestamps in supported workload: "
        f"{data['timestamp'].nunique():,}"
    )

    print("\nResource requirements:")
    print(
        data[[CPU_BUCKET, MEMORY_BUCKET]]
        .drop_duplicates()
        .sort_values([CPU_BUCKET, MEMORY_BUCKET])
        .to_string(index=False)
    )

    if not data.empty:
        example = row_to_vm(data.iloc[0])
        print("\nExample converted VM:")
        print(example)
        print(
            f"Estimated CPU demand: "
            f"{example.cpu_demand_vcpus:.3f} vCPUs"
        )


if __name__ == "__main__":
    main()
