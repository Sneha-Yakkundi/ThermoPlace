
"""Join selected Azure CPU readings with VM metadata."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

CPU_FILE = ROOT / "data" / "processed" / "azure_cpu_sample.csv"
VM_FILE = (
    ROOT
    / "data"
    / "raw"
    / "azure"
    / "trace_data_vmtable_vmtable.csv.gz"
)
OUTPUT_FILE = ROOT / "data" / "processed" / "azure_workload.csv"

VM_COLUMNS = [
    "vm id",
    "subscription id",
    "deployment id",
    "timestamp vm created",
    "timestamp vm deleted",
    "max cpu",
    "avg cpu",
    "p95 max cpu",
    "vm category",
    "vm virtual core count bucket",
    "vm memory (gb) bucket",
]

RESOURCE_COLUMNS = [
    "vm id",
    "vm category",
    "vm virtual core count bucket",
    "vm memory (gb) bucket",
    "timestamp vm created",
    "timestamp vm deleted",
]


def main() -> None:
    if not CPU_FILE.is_file():
        raise FileNotFoundError(f"CPU data not found: {CPU_FILE}")

    if not VM_FILE.is_file():
        raise FileNotFoundError(f"VM metadata not found: {VM_FILE}")

    cpu = pd.read_csv(
        CPU_FILE,
        dtype={"vm id": "string"},
    )

    required_cpu = {
        "timestamp",
        "vm id",
        "min cpu",
        "max cpu",
        "avg cpu",
    }

    missing = required_cpu - set(cpu.columns)

    if missing:
        raise ValueError(
            f"CPU data missing columns: {sorted(missing)}"
        )

    if cpu.duplicated(["vm id", "timestamp"]).any():
        raise ValueError("Duplicate VM-timestamp pairs in CPU data.")

    target_ids = set(cpu["vm id"].dropna().astype(str))

    print(f"CPU records: {len(cpu):,}")
    print(f"Selected VMs: {len(target_ids):,}")
    print("Scanning VM metadata...")

    metadata_parts = []

    for chunk in pd.read_csv(
        VM_FILE,
        compression="gzip",
        header=None,
        names=VM_COLUMNS,
        usecols=RESOURCE_COLUMNS,
        dtype={"vm id": "string"},
        chunksize=100_000,
    ):
        selected = chunk[
            chunk["vm id"].isin(target_ids)
        ]

        if not selected.empty:
            metadata_parts.append(selected.copy())

    if not metadata_parts:
        raise ValueError("No selected VMs matched VM metadata.")

    metadata = pd.concat(
        metadata_parts,
        ignore_index=True,
    )

    duplicate_metadata = metadata["vm id"].duplicated().sum()

    if duplicate_metadata:
        raise ValueError(
            f"Found {duplicate_metadata} duplicate metadata IDs."
        )

    workload = cpu.merge(
        metadata,
        on="vm id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    matched_rows = int((workload["_merge"] == "both").sum())
    unmatched_rows = int((workload["_merge"] == "left_only").sum())

    unmatched_vms = workload.loc[
        workload["_merge"] == "left_only",
        "vm id",
    ].nunique()

    workload = workload.drop(columns="_merge")

    # Preserve unmatched records for auditing.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    workload.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n=== Metadata join validation ===")
    print(f"CPU records: {len(cpu):,}")
    print(f"Matched CPU records: {matched_rows:,}")
    print(f"Unmatched CPU records: {unmatched_rows:,}")
    print(f"Unmatched unique VMs: {unmatched_vms:,}")
    print(f"Metadata records matched: {len(metadata):,}")
    print(
        "Unique VMs in output:",
        workload["vm id"].nunique(),
    )
    print(
        "VMs with missing creation timestamps:",
        workload["timestamp vm created"].isna().sum(),
    )
    print(
        "VMs with missing deletion timestamps:",
        workload["timestamp vm deleted"].isna().sum(),
    )
    print(f"\nSaved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
