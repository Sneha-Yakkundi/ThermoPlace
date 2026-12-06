
"""Run First-Fit placement on one Azure workload timestamp."""

from src.azure_adapter import load_azure_workload, row_to_vm
from src.infrastructure import (
    InfrastructureConfig,
    build_racks,
    print_infrastructure_summary,
)
from src.models import Rack
from src.simulator import ThermoPlaceSimulator


INFRASTRUCTURE_CONFIG = InfrastructureConfig()


def build_infrastructure() -> list[Rack]:
    """Build infrastructure from the shared configuration."""
    return build_racks(INFRASTRUCTURE_CONFIG)


def main() -> None:
    data, overflow = load_azure_workload(max_vms=500)

    if data.empty:
        raise ValueError("No supported Azure workload records were loaded.")

    # Use one timestamp so each VM is considered once in this experiment.
    timestamp = data["timestamp"].min()
    snapshot = data.loc[data["timestamp"] == timestamp].copy()

    # Keep one row per VM at the selected timestamp.
    snapshot = snapshot.drop_duplicates("vm id", keep="last")
    vms = [row_to_vm(row) for _, row in snapshot.iterrows()]

    racks = build_infrastructure()
    print_infrastructure_summary(INFRASTRUCTURE_CONFIG)

    simulator = ThermoPlaceSimulator(
        racks=racks,
        hotspot_threshold_c=INFRASTRUCTURE_CONFIG.hotspot_threshold_c,
        infrastructure_config=INFRASTRUCTURE_CONFIG,
    )

    result = simulator.run(vms)

    print("\n=== ThermoPlace: Azure First-Fit experiment ===")
    print(f"Selected timestamp: {timestamp}")
    print(f"VMs requested: {result.total_vms}")
    print(f"VMs placed: {result.placed_vms}")
    print(f"VMs rejected: {len(result.rejected_vm_ids)}")
    print(
        f"Placement success: "
        f"{100 * result.placed_vms / result.total_vms:.2f}%"
    )
    print(f"Servers: {result.server_count}")
    print(
        f"Average modeled temperature: "
        f"{result.average_temperature_c:.2f} °C"
    )
    print(
        f"Hottest modeled server: "
        f"{result.hottest_server_temperature_c:.2f} °C"
    )
    print(f"Hotspots: {result.hotspot_count}")

    print("CPU utilization by server:")
    for server_id, utilization in result.server_utilization_percent.items():
        print(f"  {server_id}: {utilization:.2f}%")

    print(
        "\nOverflow rows excluded from supported workload: "
        f"{len(overflow)}"
    )


if __name__ == "__main__":
    main()
