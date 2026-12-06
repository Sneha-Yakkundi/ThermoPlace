
"""Run a lifecycle-aware First-Fit simulation on Azure CPU readings.

VM arrivals and departures follow the Azure VM metadata timestamps.
Temperature values are modeled estimates, not physical measurements.
"""

import argparse
import math
from pathlib import Path

import pandas as pd

from src.azure_adapter import load_azure_workload
from src.infrastructure import (
    InfrastructureConfig,
    advance_thermal_model,
    build_racks,
    flatten_servers,
)
from src.models import VM


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "first_fit_timeseries.csv"

SERVER_COUNT = 40
SERVER_VCPUS = 32
SERVER_MEMORY_GB = 128.0
AMBIENT_TEMPERATURE_C = 25.0
HOTSPOT_THRESHOLD_C = 35.0


DEFAULT_INFRASTRUCTURE_CONFIG = InfrastructureConfig(
    servers_per_rack=(20, 20),
    server_vcpus=32,
    server_memory_gb=128.0,
    rack_ambient_temperatures_c=(25.0, 25.0),
    rack_inlet_temperatures_c=(25.0, 25.0),
)

HOTSPOT_THRESHOLD_C = (
    DEFAULT_INFRASTRUCTURE_CONFIG.hotspot_threshold_c
)


def build_infrastructure(
    config: InfrastructureConfig | None = None,
):
    """Build the configured multi-rack infrastructure."""

    selected_config = config or DEFAULT_INFRASTRUCTURE_CONFIG
    return build_racks(selected_config)

def advance_thermal_model_for_interval(
    racks,
    elapsed_seconds: float,
    config: InfrastructureConfig | None = None,
) -> None:
    """Advance the shared thermal model using actual elapsed seconds."""

    if (
        isinstance(elapsed_seconds, bool)
        or not isinstance(elapsed_seconds, (int, float))
        or not math.isfinite(elapsed_seconds)
        or elapsed_seconds <= 0
    ):
        raise ValueError("elapsed_seconds must be a finite positive number.")

    elapsed_minutes = elapsed_seconds / 60.0

    advance_thermal_model(
        racks,
        time_step_minutes=elapsed_minutes,
        config=config,
    )

def distribute_servers(server_count: int, rack_count: int) -> tuple[int, ...]:
    """Distribute servers as evenly as possible across racks."""

    if (
        isinstance(server_count, bool)
        or not isinstance(server_count, int)
        or server_count <= 0
    ):
        raise ValueError("server_count must be a positive integer.")

    if (
        isinstance(rack_count, bool)
        or not isinstance(rack_count, int)
        or rack_count < 2
    ):
        raise ValueError("rack_count must be an integer of at least 2.")

    if server_count < rack_count:
        raise ValueError("server_count must be at least rack_count.")

    base, remainder = divmod(server_count, rack_count)

    return tuple(
        base + (1 if index < remainder else 0)
        for index in range(rack_count)
    )


def parse_arguments(argv=None):
    """Parse configurable Azure workload and infrastructure settings."""

    parser = argparse.ArgumentParser(
        description="Run a configurable lifecycle-aware Azure First-Fit simulation."
    )

    parser.add_argument("--vms", type=int, default=500)
    parser.add_argument("--servers", type=int, default=40)
    parser.add_argument("--racks", type=int, default=2)

    parser.add_argument("--server-vcpus", type=int, default=32)
    parser.add_argument("--server-memory", type=float, default=128.0)

    parser.add_argument("--ambient-temperature", type=float, default=25.0)
    parser.add_argument("--inlet-temperature", type=float, default=25.0)

    parser.add_argument("--warm-threshold", type=float, default=28.0)
    parser.add_argument("--hot-threshold", type=float, default=32.0)
    parser.add_argument("--hotspot-threshold", type=float, default=35.0)

    parser.add_argument("--server-heat-gain", type=float, default=0.12)
    parser.add_argument("--server-cooling-rate", type=float, default=0.08)
    parser.add_argument("--rack-heat-gain", type=float, default=0.02)
    parser.add_argument("--rack-cooling-rate", type=float, default=0.08)
    parser.add_argument("--thermal-step", type=float, default=5.0)

    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--output-file",
        type=str,
        default="first_fit_timeseries.csv",
    )

    return parser.parse_args(argv)

def build_cli_configs(args) -> InfrastructureConfig:
    """Build infrastructure configuration from command-line arguments."""

    servers_per_rack = distribute_servers(
        server_count=args.servers,
        rack_count=args.racks,
    )

    return InfrastructureConfig(
        servers_per_rack=servers_per_rack,
        server_vcpus=args.server_vcpus,
        server_memory_gb=args.server_memory,
        warm_threshold_c=args.warm_threshold,
        hot_threshold_c=args.hot_threshold,
        hotspot_threshold_c=args.hotspot_threshold,
        server_heat_gain_c=args.server_heat_gain,
        server_cooling_rate=args.server_cooling_rate,
        rack_heat_gain_c=args.rack_heat_gain,
        rack_cooling_rate=args.rack_cooling_rate,
        thermal_step_minutes=args.thermal_step,
        rack_ambient_temperatures_c=(
            args.ambient_temperature,
        ) * args.racks,
        rack_inlet_temperatures_c=(
            args.inlet_temperature,
        ) * args.racks,
    )


def main_from_cli() -> pd.DataFrame:
    """Run the simulation using command-line configuration."""

    args = parse_arguments()
    infrastructure_config = build_cli_configs(args)

    return main(
        max_vms=args.vms,
        infrastructure_config=infrastructure_config,
        output_dir=args.output_dir,
        output_file=args.output_file,
    )

def main(
    max_vms: int = 500,
    infrastructure_config: InfrastructureConfig | None = None,
    output_dir: Path = OUTPUT_DIR,
    output_file: str = "first_fit_timeseries.csv",
) -> pd.DataFrame:
    """Run the lifecycle-aware simulation with configurable settings."""

    if (
        isinstance(max_vms, bool)
        or not isinstance(max_vms, int)
        or max_vms <= 0
    ):
        raise ValueError("max_vms must be a positive integer.")

    infra_config = (
        infrastructure_config or DEFAULT_INFRASTRUCTURE_CONFIG
    )

    data, overflow = load_azure_workload(max_vms=max_vms)

    if data.empty:
        raise ValueError("No supported Azure workload records were loaded.")

    data = data.copy()

    for column in [
        "timestamp",
        "avg cpu",
        "timestamp vm created",
        "timestamp vm deleted",
    ]:
        data[column] = pd.to_numeric(data[column], errors="raise")

    data["vm id"] = data["vm id"].astype(str)
    data = data.sort_values(["timestamp", "vm id"])

    # Build one VM object per VM, including its lifecycle timestamps.
    first_rows = data.drop_duplicates("vm id", keep="first")

    vm_objects = {}

    for _, row in first_rows.iterrows():
        vm_id = str(row["vm id"])

        vm_objects[vm_id] = VM(
            vm_id=vm_id,
            vcpus=int(row["vm virtual core count bucket"]),
            memory_gb=float(row["vm memory (gb) bucket"]),
            cpu_utilization=0.0,
            created_at=int(row["timestamp vm created"]),
            deleted_at=int(row["timestamp vm deleted"]),
        )

    racks = build_infrastructure(infra_config)
    servers = flatten_servers(racks)

    # Maps each currently placed VM to its server.
    assignments = {}

    # Remember the most recent CPU reading for each VM.
    # Before its first reading, its utilization is zero.
    last_cpu = {vm_id: 0.0 for vm_id in vm_objects}

    readings = (
        data.groupby(["timestamp", "vm id"])["avg cpu"]
        .last()
    )

    timestamps = sorted(data["timestamp"].unique())

    rows = []
    ever_placed = set()
    ever_rejected = set()

    total_placement_attempts = 0
    total_rejected_attempts = 0

    previous_timestamp = None

    for timestamp_value in timestamps:
        timestamp = int(timestamp_value)
        # Advance the previous interval using the workload state
        # established at the previous timestamp.
        if previous_timestamp is not None:
            elapsed_seconds = timestamp - previous_timestamp

            advance_thermal_model_for_interval(
                racks,
                elapsed_seconds=elapsed_seconds,
                config=infra_config,
            )

        # 1. Update CPU values only when a reading exists at this time.
        for vm_id in vm_objects:
            key = (timestamp_value, vm_id)

            if key in readings.index:
                last_cpu[vm_id] = float(readings.loc[key])

        # 2. Remove VMs whose inclusive lifetime has ended.
        departed_this_step = 0

        for vm_id, server in list(assignments.items()):
            vm = vm_objects[vm_id]

            if not vm.is_active_at(timestamp):
                if not server.remove_vm(vm_id):
                    raise RuntimeError(
                        f"Could not remove VM {vm_id} from {server.server_id}"
                    )

                del assignments[vm_id]
                departed_this_step += 1

        # 3. Attempt First-Fit placement for every active, unplaced VM.
        # Previously rejected VMs are retried at each time step.
        placement_attempts_this_step = 0

        for vm_id in sorted(vm_objects):
            vm = vm_objects[vm_id]

            if not vm.is_active_at(timestamp):
                continue

            if vm_id in assignments:
                continue

            vm.cpu_utilization = last_cpu[vm_id]
            placement_attempts_this_step += 1
            total_placement_attempts += 1

            placed = False

            for server in servers:
                if server.place_vm(vm):
                    assignments[vm_id] = server
                    ever_placed.add(vm_id)
                    placed = True
                    break

            if not placed:
                ever_rejected.add(vm_id)
                total_rejected_attempts += 1

        # 4. Refresh CPU utilization on all currently placed VMs.
        for vm_id, server in assignments.items():
            vm = vm_objects[vm_id]
            vm.cpu_utilization = last_cpu[vm_id]



        active_vms = sum(
            vm.is_active_at(timestamp)
            for vm in vm_objects.values()
        )

        arrivals = sum(
            vm.created_at == timestamp
            for vm in vm_objects.values()
        )

        # Record lifecycle departures even if a VM was never placed.
        lifecycle_departures = 0

        if previous_timestamp is not None:
            lifecycle_departures = sum(
                vm.deleted_at is not None
                and previous_timestamp <= vm.deleted_at < timestamp
                for vm in vm_objects.values()
            )

        currently_rejected = active_vms - len(assignments)

        # 6. Record one row per server per timestamp.
        for server in servers:
            rows.append(
                {
                    "timestamp": timestamp,
                    "rack_id": server.rack_id,
                    "server_id": server.server_id,
                    "active_vms": active_vms,
                    "arrivals": arrivals,
                    "departures": lifecycle_departures,
                    "placed_vms": len(server.vms),
                    "total_placed_vms": len(assignments),
                    "rejected_active_vms": currently_rejected,
                    "placement_attempts": placement_attempts_this_step,
                    "cpu_utilization_percent": server.cpu_utilization,
                    "memory_utilization_percent": (
                        server.memory_utilization
                    ),
                    "temperature_c": server.temperature_c,
                    "thermal_zone": server.thermal_zone,
                    "hotspot": (
                         server.temperature_c >= infra_config.hotspot_threshold_c
                    ),
                }
            )

        previous_timestamp = timestamp

    results = pd.DataFrame(rows)

    output_dir = Path(output_dir)
    output_path = output_dir / output_file

    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    never_placed = set(vm_objects) - ever_placed

    print("=== Lifecycle-aware First-Fit simulation ===")
    print(f"Input VM count: {len(vm_objects)}")
    print(f"VMs successfully placed at least once: {len(ever_placed)}")
    print(f"VMs never successfully placed: {len(never_placed)}")
    print(f"VMs rejected at least once: {len(ever_rejected)}")
    print(f"Total placement attempts: {total_placement_attempts}")
    print(f"Total rejected placement attempts: {total_rejected_attempts}")
    print(f"Time steps: {len(timestamps)}")
    print(f"Server count: {len(servers)}")
    print(f"Time-series records: {len(results)}")
    print(
        "Average modeled temperature: "
        f"{results['temperature_c'].mean():.2f} deg C"
    )
    print(
        "Maximum modeled temperature: "
        f"{results['temperature_c'].max():.2f} deg C"
    )
    print(
        "Server-time hotspot records: "
        f"{int(results['hotspot'].sum())}"
    )
    print(f"Overflow rows excluded: {len(overflow)}")
    print(f"Results saved to: {output_path}")

    return results


if __name__ == "__main__":
    main_from_cli()
