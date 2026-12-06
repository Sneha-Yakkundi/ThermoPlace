
"""Evaluate First-Fit and trained Q-Learning on an unseen synthetic workload."""

import ast
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.energy_model import (
    calculate_facility_energy_kwh,
    calculate_facility_overhead_kwh,
    calculate_total_energy_kwh,
)
from src.infrastructure import (
    advance_thermal_model,
    build_racks,
    flatten_servers,
)
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.models import VM
from src.synthetic_workload import generate_synthetic_workload

from src.train_q_learning_synthetic_fragmentation import (
    INFRASTRUCTURE_CONFIG,
    Q_TABLE_FILE,
    TRAINING_WORKLOAD_CONFIG,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

METRICS_FILE = OUTPUT_DIR / "scheduler_synthetic_fragmentation_metrics.csv"
TIMESERIES_FILE = OUTPUT_DIR / "scheduler_synthetic_fragmentation_timeseries.csv"

# A different seed creates an independent test workload.
TEST_SEED = 2026

# Illustrative facility overhead assumption, not measured cooling data.
PUE = 1.5


def load_trained_scheduler():
    """Load the saved synthetic Q-table without further training."""

    if not Q_TABLE_FILE.exists():
        raise FileNotFoundError(
            f"Trained Q-table not found: {Q_TABLE_FILE}. "
            "Run the synthetic training script first."
        )

    config = QLearningConfig(
        epsilon=0.0,
        warm_temperature_c=INFRASTRUCTURE_CONFIG.warm_threshold_c,
        hot_temperature_c=INFRASTRUCTURE_CONFIG.hot_threshold_c,
        hotspot_temperature_c=INFRASTRUCTURE_CONFIG.hotspot_threshold_c,
    )

    scheduler = QLearningScheduler(config, seed=TEST_SEED)

    with open(Q_TABLE_FILE, "r", encoding="utf-8") as file:
        saved_table = json.load(file)

    for state_text, values in saved_table.items():
        state = ast.literal_eval(state_text)
        scheduler.q_table[state] = values

    if not scheduler.q_table:
        raise ValueError("The saved Q-table is empty.")

    return scheduler


def clone_workload(workload):
    """Create independent VM objects while preserving their attributes."""

    return [
        VM(
            vm_id=vm.vm_id,
            vcpus=vm.vcpus,
            memory_gb=vm.memory_gb,
            cpu_utilization=vm.cpu_utilization,
            created_at=vm.created_at,
            deleted_at=vm.deleted_at,
        )
        for vm in workload
    ]


def select_server_first_fit(vm, servers):
    """Select the first server with sufficient allocated capacity."""

    for server in servers:
        if server.can_host(vm):
            return server

    return None


def select_server_q_learning(vm, servers, racks, scheduler):
    """Select a feasible server using the frozen trained policy."""

    return scheduler.choose_server(
        vm,
        servers,
        explore=False,
        racks=racks,
    )


def run_simulation(scheduler_name, workload, scheduler=None):
    """Run one scheduler on fresh infrastructure."""

    racks = build_racks(INFRASTRUCTURE_CONFIG)
    servers = flatten_servers(racks)

    rack_by_id = {
        rack.rack_id: rack
        for rack in racks
    }

    placed_vms = 0
    rejected_vms = 0

    total_it_energy = 0.0
    temperature_readings = []
    rack_temperature_readings = []
    cpu_readings = []
    memory_readings = []
    used_server_readings = []

    hotspot_readings = 0
    hotspot_server_ids = set()

    timeseries = []

    for index, vm in enumerate(clone_workload(workload), start=1):

        if scheduler_name == "First-Fit":
            selected_server = select_server_first_fit(vm, servers)

        elif scheduler_name == "Q-Learning":
            selected_server = select_server_q_learning(
                vm,
                servers,
                racks,
                scheduler,
            )

        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")

        if selected_server is None:
            rejected_vms += 1
            placement_status = "Rejected"
            selected_server_id = None

        else:
            if not selected_server.place_vm(vm):
                raise RuntimeError(
                    f"Placement failed on {selected_server.server_id}."
                )

            placed_vms += 1
            placement_status = "Placed"
            selected_server_id = selected_server.server_id

        # Measure the state during this simulated interval.
        server_temperatures = [
            server.temperature_c
            for server in servers
        ]

        rack_temperatures = [
            rack.inlet_temperature_c
            for rack in racks
        ]

        server_cpu = [
            server.cpu_utilization
            for server in servers
        ]

        server_memory = [
            server.memory_utilization
            for server in servers
        ]

        used_servers = sum(
            1 for server in servers if server.vms
        )

        current_hotspots = [
            server
            for server in servers
            if server.temperature_c
            >= INFRASTRUCTURE_CONFIG.hotspot_threshold_c
        ]

        temperature_readings.extend(server_temperatures)
        rack_temperature_readings.extend(rack_temperatures)
        cpu_readings.extend(server_cpu)
        memory_readings.extend(server_memory)
        used_server_readings.append(used_servers)

        hotspot_readings += len(current_hotspots)

        for server in current_hotspots:
            hotspot_server_ids.add(server.server_id)

        # Energy is calculated from server power in watts.
        interval_energy = calculate_total_energy_kwh(
            servers,
            time_step_minutes=INFRASTRUCTURE_CONFIG.thermal_step_minutes,
        )

        total_it_energy += interval_energy

        timeseries.append({
            "scheduler": scheduler_name,
            "attempt": index,
            "elapsed_minutes": (
                index * INFRASTRUCTURE_CONFIG.thermal_step_minutes
            ),
            "vm_id": vm.vm_id,
            "placement_status": placement_status,
            "selected_server": selected_server_id,
            "placed_vms_so_far": placed_vms,
            "rejected_vms_so_far": rejected_vms,
            "average_server_temperature_c": (
                sum(server_temperatures) / len(server_temperatures)
            ),
            "maximum_server_temperature_c": max(server_temperatures),
            "average_rack_inlet_temperature_c": (
                sum(rack_temperatures) / len(rack_temperatures)
            ),
            "maximum_rack_inlet_temperature_c": max(rack_temperatures),
            "average_cpu_utilization_percent": (
                sum(server_cpu) / len(server_cpu)
            ),
            "average_memory_utilization_percent": (
                sum(server_memory) / len(server_memory)
            ),
            "used_servers": used_servers,
            "hotspot_server_readings": len(current_hotspots),
            "it_energy_interval_kwh": interval_energy,
        })

        # Advance the thermal model once per VM attempt,
        # including attempts where placement was rejected.
        advance_thermal_model(
            racks,
            time_step_minutes=INFRASTRUCTURE_CONFIG.thermal_step_minutes,
            config=INFRASTRUCTURE_CONFIG,
        )

    facility_energy = calculate_facility_energy_kwh(
        total_it_energy,
        PUE,
    )

    facility_overhead = calculate_facility_overhead_kwh(
        total_it_energy,
        PUE,
    )

    total_vms = len(workload)

    metrics = {
        "scheduler": scheduler_name,
        "total_vms": total_vms,
        "placed_vms": placed_vms,
        "rejected_vms": rejected_vms,
        "placement_rate_percent": (
            placed_vms / total_vms * 100 if total_vms else 0.0
        ),
        "average_server_temperature_c": (
            sum(temperature_readings) / len(temperature_readings)
            if temperature_readings else 0.0
        ),
        "maximum_server_temperature_c": (
            max(temperature_readings)
            if temperature_readings else 0.0
        ),
        "average_rack_inlet_temperature_c": (
            sum(rack_temperature_readings) /
            len(rack_temperature_readings)
            if rack_temperature_readings else 0.0
        ),
        "maximum_rack_inlet_temperature_c": (
            max(rack_temperature_readings)
            if rack_temperature_readings else 0.0
        ),
        "average_cpu_utilization_percent": (
            sum(cpu_readings) / len(cpu_readings)
            if cpu_readings else 0.0
        ),
        "average_memory_utilization_percent": (
            sum(memory_readings) / len(memory_readings)
            if memory_readings else 0.0
        ),
        "average_used_servers": (
            sum(used_server_readings) / len(used_server_readings)
            if used_server_readings else 0.0
        ),
        "hotspot_server_readings": hotspot_readings,
        "unique_hotspot_servers": len(hotspot_server_ids),
        "it_energy_kwh": total_it_energy,
        "facility_overhead_energy_kwh": facility_overhead,
        "facility_energy_kwh": facility_energy,
        "pue_assumption": PUE,
    }

    return metrics, timeseries


def main():
    """Evaluate both schedulers on the same unseen workload."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test_config = replace(
        TRAINING_WORKLOAD_CONFIG,
        seed=TEST_SEED,
    )

    test_workload = generate_synthetic_workload(test_config)

    print("\n=== Independent Synthetic Scheduler Evaluation ===")
    print(f"Test workload VMs: {len(test_workload)}")
    print(f"Training seed: {TRAINING_WORKLOAD_CONFIG.seed}")
    print(f"Test seed: {TEST_SEED}")
    print(f"Q-table file: {Q_TABLE_FILE}")
    print(f"Q-table states: loading...")

    scheduler = load_trained_scheduler()

    print(f"Loaded Q-table states: {len(scheduler.q_table)}")
    print(f"Rack count: {INFRASTRUCTURE_CONFIG.rack_count}")
    print(f"Server count: {INFRASTRUCTURE_CONFIG.server_count}")

    first_fit_metrics, first_fit_timeseries = run_simulation(
        "First-Fit",
        test_workload,
    )

    q_learning_metrics, q_learning_timeseries = run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=scheduler,
    )

    metrics_df = pd.DataFrame([
        first_fit_metrics,
        q_learning_metrics,
    ])

    timeseries_df = pd.DataFrame(
        first_fit_timeseries + q_learning_timeseries
    )

    metrics_df.to_csv(METRICS_FILE, index=False)
    timeseries_df.to_csv(TIMESERIES_FILE, index=False)

    print("\n=== Synthetic Evaluation Results ===")
    print(
        metrics_df[
            [
                "scheduler",
                "placed_vms",
                "rejected_vms",
                "placement_rate_percent",
                "average_server_temperature_c",
                "maximum_server_temperature_c",
                "maximum_rack_inlet_temperature_c",
                "average_cpu_utilization_percent",
                "average_memory_utilization_percent",
                "it_energy_kwh",
                "facility_energy_kwh",
                "hotspot_server_readings",
            ]
        ].to_string(index=False)
    )

    print("\n=== Output Files ===")
    print(f"Metrics: {METRICS_FILE}")
    print(f"Timeseries: {TIMESERIES_FILE}")


if __name__ == "__main__":
    main()
