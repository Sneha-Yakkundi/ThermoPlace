
from pathlib import Path
import hashlib

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AZURE_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "azure"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

CPU_FILE_PATTERN = (
    "trace_data_vm_cpu_readings_vm_cpu_readings-file-*-of-195.csv.gz"
)

CPU_COLUMNS = [
    "timestamp",
    "vm id",
    "min cpu",
    "max cpu",
    "avg cpu",
]


def find_cpu_files() -> list[Path]:
    """Find every downloaded Azure CPU-reading shard."""
    files = sorted(AZURE_DATA_DIR.glob(CPU_FILE_PATTERN))

    if not files:
        raise FileNotFoundError(
            f"No Azure CPU-reading shards found in {AZURE_DATA_DIR}"
        )

    return files


def select_vm_ids(
    files: list[Path],
    max_vms: int,
    seed: int,
    chunk_size: int,
) -> set[str]:
    """Select VM IDs reproducibly without relying on file order."""
    if max_vms <= 0:
        raise ValueError("max_vms must be positive.")

    unique_ids = set()

    print("Pass 1: collecting distinct VM IDs...")

    for file in files:
        print(f"Scanning: {file.name}")

        for chunk in pd.read_csv(
            file,
            compression="gzip",
            header=None,
            names=CPU_COLUMNS,
            usecols=["vm id"],
            dtype={"vm id": "string"},
            chunksize=chunk_size,
        ):
            unique_ids.update(
                chunk["vm id"].dropna().astype(str).tolist()
            )

    if not unique_ids:
        raise ValueError("No VM IDs found in CPU-reading files.")

    # Hash-based ordering avoids selecting IDs by file position.
    ranked_ids = sorted(
        unique_ids,
        key=lambda vm_id: hashlib.sha256(
            f"{seed}:{vm_id}".encode("utf-8")
        ).digest(),
    )

    selected = set(ranked_ids[:max_vms])

    print(f"Distinct VMs found: {len(unique_ids):,}")
    print(f"VMs selected: {len(selected):,}")

    return selected


def load_cpu_sample(
    max_vms: int = 500,
    chunk_size: int = 100_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load all available CPU readings for a reproducible VM sample.

    The VM sample is selected across all downloaded shards.
    No arbitrary CPU-record limit is applied.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    files = find_cpu_files()

    print(f"CPU shards found: {len(files)}")

    selected_ids = select_vm_ids(
        files=files,
        max_vms=max_vms,
        seed=seed,
        chunk_size=chunk_size,
    )

    samples = []

    print("\nPass 2: loading all available readings for selected VMs...")

    for file in files:
        print(f"Reading: {file.name}")

        for chunk in pd.read_csv(
            file,
            compression="gzip",
            header=None,
            names=CPU_COLUMNS,
            dtype={"vm id": "string"},
            chunksize=chunk_size,
        ):
            selected = chunk[
                chunk["vm id"].isin(selected_ids)
            ].copy()

            if not selected.empty:
                samples.append(selected)

    if not samples:
        raise ValueError("No readings found for selected VMs.")

    data = pd.concat(samples, ignore_index=True)

    numeric_columns = [
        "timestamp",
        "min cpu",
        "max cpu",
        "avg cpu",
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce",
        )

    valid = (
        data["vm id"].notna()
        & data["timestamp"].notna()
        & data["min cpu"].between(0, 100)
        & data["avg cpu"].between(0, 100)
        & data["max cpu"].between(0, 100)
        & (data["min cpu"] <= data["avg cpu"])
        & (data["avg cpu"] <= data["max cpu"])
        & (data["timestamp"] >= 0)
    )

    invalid_count = int((~valid).sum())
    data = data.loc[valid].copy()

    data = data.sort_values(
        ["vm id", "timestamp"],
        ignore_index=True,
    )

    duplicate_count = int(
        data.duplicated(["vm id", "timestamp"]).sum()
    )

    print("\n=== CPU workload loading summary ===")
    print(f"Valid CPU records: {len(data):,}")
    print(f"Selected VMs with readings: {data['vm id'].nunique():,}")
    print(f"Invalid records excluded: {invalid_count:,}")
    print(f"Duplicate VM-timestamp pairs: {duplicate_count:,}")
    print(f"Timestamp count: {data['timestamp'].nunique():,}")
    print(
        "Timestamp range:",
        data["timestamp"].min(),
        "to",
        data["timestamp"].max(),
    )

    return data


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    data = load_cpu_sample(
        max_vms=500,
        chunk_size=100_000,
        seed=42,
    )

    output_file = PROCESSED_DIR / "azure_cpu_sample.csv"
    data.to_csv(output_file, index=False)

    print(f"\nSaved workload to: {output_file}")


if __name__ == "__main__":
    main()
