
"""Analyze resource demand and placement capacity for the Azure snapshot."""

from src.azure_adapter import load_azure_workload

def main() -> None:
    data, overflow = load_azure_workload(max_vms=500)

    timestamp = data["timestamp"].min()
    snapshot = (
        data.loc[data["timestamp"] == timestamp]
        .drop_duplicates("vm id", keep="last")
        .copy()
    )

    # These are requested VM allocations, not actual measured server usage.
    snapshot["vcpus"] = snapshot["vm virtual core count bucket"].astype(int)
    snapshot["memory_gb"] = snapshot["vm memory (gb) bucket"].astype(float)
    snapshot["cpu_demand_vcpus"] = (
        snapshot["vcpus"] * snapshot["avg cpu"] / 100.0
    )

    server_count = 20
    server_vcpus = 32
    server_memory_gb = 128

    print("=== Azure snapshot capacity analysis ===")
    print(f"Timestamp: {timestamp}")
    print(f"VMs requested: {len(snapshot)}")
    print(f"Total requested vCPUs: {snapshot['vcpus'].sum():.0f}")
    print(f"Total requested memory: {snapshot['memory_gb'].sum():.0f} GB")
    print(
        "Total estimated CPU demand: "
        f"{snapshot['cpu_demand_vcpus'].sum():.2f} vCPUs"
    )
    print(f"Total server vCPU capacity: {server_count * server_vcpus}")
    print(
        "Total server memory capacity: "
        f"{server_count * server_memory_gb} GB"
    )
    print(
        "Aggregate vCPU allocation ratio: "
        f"{snapshot['vcpus'].sum() / (server_count * server_vcpus) * 100:.2f}%"
    )
    print(
        "Aggregate memory allocation ratio: "
        f"{snapshot['memory_gb'].sum() / (server_count * server_memory_gb) * 100:.2f}%"
    )
    print(
        "VMs individually larger than one server's CPU capacity: "
        f"{(snapshot['vcpus'] > server_vcpus).sum()}"
    )
    print(
        "VMs individually larger than one server's memory capacity: "
        f"{(snapshot['memory_gb'] > server_memory_gb).sum()}"
    )
    print(f"Overflow-bucket records excluded by adapter: {len(overflow)}")

    print("\nVM allocation counts by vCPU requirement:")
    print(snapshot["vcpus"].value_counts().sort_index().to_string())

    print("\nVM allocation counts by memory requirement:")
    print(snapshot["memory_gb"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
