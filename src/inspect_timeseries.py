
"""Inspect CPU changes over time for the selected Azure VMs."""

from src.azure_adapter import load_azure_workload


def main() -> None:
    data, overflow = load_azure_workload(max_vms=500)

    if data.empty:
        raise ValueError("No supported Azure workload records were loaded.")

    data["timestamp"] = data["timestamp"].astype(int)
    data["avg cpu"] = data["avg cpu"].astype(float)

    print("=== Azure time-series inspection ===")
    print(f"Selected VMs: {data['vm id'].nunique():,}")
    print(f"Workload records: {len(data):,}")
    print(f"Distinct timestamps: {data['timestamp'].nunique():,}")
    print(
        f"Time range: {data['timestamp'].min()} to "
        f"{data['timestamp'].max()} seconds"
    )

    print("\nRecords per timestamp:")
    print(data.groupby("timestamp").size().to_string())

    print("\nCPU utilization statistics by timestamp:")
    summary = data.groupby("timestamp")["avg cpu"].agg(
        ["mean", "median", "min", "max"]
    )
    print(summary.round(2).to_string())

    print("\nExample VM CPU readings:")
    example_vm_id = data["vm id"].iloc[0]
    example = data.loc[data["vm id"] == example_vm_id].sort_values("timestamp")
    print(example[["timestamp", "avg cpu"]].head(15).to_string(index=False))

    print(f"\nOverflow-bucket rows excluded: {len(overflow)}")


if __name__ == "__main__":
    main()
