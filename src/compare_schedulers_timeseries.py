
"""Compare First-Fit and Q-Learning using the chronological Azure workload."""

import argparse
import math
import ast
import json
from pathlib import Path

import pandas as pd

from src.models import VM
from src.energy_model import (
    estimate_server_power,
    calculate_energy_kwh,
    calculate_facility_energy_kwh,
    calculate_facility_overhead_kwh,
)
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.infrastructure import (
    InfrastructureConfig,
    build_racks,
    flatten_servers,
    advance_thermal_model,
)
from src.train_q_learning_timeseries import (
    VM_LIMIT,
    START_TIMESTAMP,
    END_TIMESTAMP,
    INFRASTRUCTURE_CONFIG as TRAINING_INFRASTRUCTURE_CONFIG,
    load_timeseries_workload,
    build_cpu_reading_map,
    update_vm_cpu_utilization,
    remove_departed_vms,
    get_unassigned_active_vms,
    distribute_servers,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

Q_TABLE_FILE = OUTPUT_DIR / "q_learning_timeseries_warm_table.json"
RESULT_FILE = OUTPUT_DIR / "scheduler_timeseries_warm_comparison.csv"
TIMESERIES_FILE = OUTPUT_DIR / "scheduler_timeseries_warm_metrics.csv"

DEFAULT_SERVER_COUNT = 10
DEFAULT_RACK_COUNT = 2

INFRASTRUCTURE_CONFIG = TRAINING_INFRASTRUCTURE_CONFIG

# Illustrative facility efficiency scenario, not a measured Azure PUE.
PUE = 1.5


def clone_vms(vms):
    """Create independent VM objects for each scheduler."""

    return [
        VM(
            vm_id=vm.vm_id,
            vcpus=vm.vcpus,
            memory_gb=vm.memory_gb,
            cpu_utilization=0.0,
            created_at=vm.created_at,
            deleted_at=vm.deleted_at,
        )
        for vm in vms
    ]



def build_infrastructure_config(
    server_count=DEFAULT_SERVER_COUNT,
    rack_count=DEFAULT_RACK_COUNT,
    server_vcpus=32,
    server_memory_gb=128.0,
    ambient_temperatures=None,
    inlet_temperatures=None,
    warm_threshold=28.0,
    hot_threshold=32.0,
    hotspot_threshold=35.0,
    server_heat_gain=0.12,
    server_cooling_rate=0.08,
    rack_heat_gain=0.02,
    rack_cooling_rate=0.08,
    thermal_step_minutes=5.0,
):
    """Build infrastructure using configurable thermal settings."""

    servers_per_rack = distribute_servers(
        server_count,
        rack_count,
    )

    default_ambient = (24.0, 30.0)
    default_inlet = (25.0, 32.0)

    if ambient_temperatures is None:
        ambient_temperatures = tuple(
            default_ambient[index] if index < 2 else 25.0
            for index in range(rack_count)
        )
    else:
        ambient_temperatures = tuple(ambient_temperatures)

    if inlet_temperatures is None:
        inlet_temperatures = tuple(
            default_inlet[index] if index < 2 else 25.0
            for index in range(rack_count)
        )
    else:
        inlet_temperatures = tuple(inlet_temperatures)

    if len(ambient_temperatures) != rack_count:
        raise ValueError(
            "Provide exactly one ambient temperature per rack."
        )

    if len(inlet_temperatures) != rack_count:
        raise ValueError(
            "Provide exactly one inlet temperature per rack."
        )

    return InfrastructureConfig(
        servers_per_rack=servers_per_rack,
        server_vcpus=server_vcpus,
        server_memory_gb=server_memory_gb,
        rack_ambient_temperatures_c=ambient_temperatures,
        rack_inlet_temperatures_c=inlet_temperatures,
        warm_threshold_c=warm_threshold,
        hot_threshold_c=hot_threshold,
        hotspot_threshold_c=hotspot_threshold,
        server_heat_gain_c=server_heat_gain,
        server_cooling_rate=server_cooling_rate,
        rack_heat_gain_c=rack_heat_gain,
        rack_cooling_rate=rack_cooling_rate,
        thermal_step_minutes=thermal_step_minutes,
    )


def build_infrastructure(infrastructure_config=None):
    """Build a fresh and identical infrastructure for each scheduler."""

    config = infrastructure_config or INFRASTRUCTURE_CONFIG
    racks = build_racks(config)
    servers = flatten_servers(racks)

    return racks, servers


def load_trained_scheduler(
    q_table_file=Q_TABLE_FILE,
    infrastructure_config=None,
    seed=42,
):
    """Load and validate the Q-table produced by chronological training."""

    q_table_file = Path(q_table_file)
    infra_config = infrastructure_config or INFRASTRUCTURE_CONFIG

    if not q_table_file.is_file():
        raise FileNotFoundError(
            f"Temporal Q-table not found: {q_table_file}"
        )

    try:
        with open(q_table_file, "r", encoding="utf-8") as file:
            saved_table = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in temporal Q-table: {q_table_file}"
        ) from exc

    if not isinstance(saved_table, dict) or not saved_table:
        raise ValueError("The saved Q-table must be a non-empty JSON object.")


    racks, servers = build_infrastructure(infra_config)
    valid_server_ids = {str(server.server_id) for server in servers}

    # Derive the expected state dimensions from the current Q-Learning model.
    probe_vm = VM(
        vm_id="q-table-validation-probe",
        vcpus=1,
        memory_gb=1.0,
    )

    expected_state = QLearningScheduler.state(
        probe_vm,
        servers,
        racks,
        candidate_server=servers[0],
    )

    expected_state_dimensions = len(expected_state)


    scheduler = QLearningScheduler(
        config=QLearningConfig(
            epsilon=0.0,
            warm_temperature_c=infra_config.warm_threshold_c,
            hot_temperature_c=infra_config.hot_threshold_c,
            hotspot_temperature_c=infra_config.hotspot_threshold_c,
        ),
        seed=seed,
    )

    # Training saves tuple states as strings.
    # literal_eval restores the original tuple representation.
    scheduler.q_table = {}
    encountered_server_ids = set()

    for state_text, actions in saved_table.items():

        if not isinstance(state_text, str):
            raise ValueError("Q-table state keys must be strings.")

        try:
            state = ast.literal_eval(state_text)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(
                f"Invalid Q-table state: {state_text}"
            ) from exc


        if (
            not isinstance(state, tuple)
            or len(state) != expected_state_dimensions
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in state
            )
        ):
            raise ValueError(
                f"Invalid Q-table state or incompatible dimensions: {state_text}. "
                f"Expected {expected_state_dimensions} dimensions."
            )


        if not isinstance(actions, dict) or not actions:
            raise ValueError(
                f"Invalid or empty actions for state: {state_text}"
            )

        validated_actions = {}

        for server_id, value in actions.items():

            server_id = str(server_id)

            if server_id not in valid_server_ids:
                raise ValueError(
                    f"Q-table references unknown server: {server_id}"
                )

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(
                    f"Invalid Q-value for server {server_id}: {value}"
                )

            validated_actions[server_id] = float(value)
            encountered_server_ids.add(server_id)

        scheduler.q_table[state] = validated_actions

    if not scheduler.q_table:
        raise ValueError("The saved Q-table is empty.")

    print(f"Loaded Q-table: {q_table_file}")
    print(f"Loaded Q-table states: {len(scheduler.q_table)}")
    print(f"Q-table server actions: {len(encountered_server_ids)}")
    print(f"Available comparison servers: {len(valid_server_ids)}")

    return scheduler


def calculate_interval_energy(servers, interval_minutes):
    """Calculate total IT energy during one actual time interval."""

    total_energy = 0.0

    for server in servers:
        power_kw = estimate_server_power(
            server.cpu_utilization
        )

        total_energy += calculate_energy_kwh(
            power_kw,
            interval_minutes,
        )

    return total_energy



def take_snapshot(
    scheduler_name,
    timestamp,
    servers,
    racks,
    active_vm_count,
    placed_vm_count,
    hotspot_threshold_c,
):
    """Capture aggregate metrics and detailed rack/server state."""

    cpu_values = [server.cpu_utilization for server in servers]
    memory_values = [server.memory_utilization for server in servers]
    temperatures = [server.temperature_c for server in servers]
    rack_temperatures = [rack.inlet_temperature_c for rack in racks]

    used_servers = sum(bool(server.vms) for server in servers)

    hotspot_servers = [
        server.server_id
        for server in servers
        if server.temperature_c >= hotspot_threshold_c
    ]

    rack_states = []

    for rack in racks:
        server_states = []

        for server in rack.servers:
            server_states.append({
                "server_id": server.server_id,
                "temperature_c": server.temperature_c,
                "thermal_zone": server.thermal_zone,
                "power_state": getattr(
                    server.power_state, "value", str(server.power_state)
                ),
                "cpu_utilization_percent": server.cpu_utilization,
                "memory_utilization_percent": server.memory_utilization,
                "allocated_vcpus": server.allocated_vcpus,
                "total_vcpus": server.total_vcpus,
                "allocated_memory_gb": server.allocated_memory_gb,
                "total_memory_gb": server.total_memory_gb,
                "vms": [
                    {
                        "vm_id": vm.vm_id,
                        "vcpus": vm.vcpus,
                        "memory_gb": vm.memory_gb,
                        "cpu_utilization": vm.cpu_utilization,
                    }
                    for vm in server.vms
                ],
            })

        rack_states.append({
            "rack_id": rack.rack_id,
            "ambient_temperature_c": rack.ambient_temperature_c,
            "inlet_temperature_c": rack.inlet_temperature_c,
            "servers": server_states,
        })

    return {
        "scheduler": scheduler_name,
        "timestamp_seconds": timestamp,
        "active_vms": active_vm_count,
        "placed_vms_cumulative": placed_vm_count,
        "average_cpu_utilization_percent": sum(cpu_values) / len(cpu_values),
        "maximum_cpu_utilization_percent": max(cpu_values),
        "average_memory_utilization_percent": (
            sum(memory_values) / len(memory_values)
        ),
        "maximum_memory_utilization_percent": max(memory_values),
        "average_temperature_c": sum(temperatures) / len(temperatures),
        "maximum_temperature_c": max(temperatures),
        "average_rack_inlet_temperature_c": (
            sum(rack_temperatures) / len(rack_temperatures)
        ),
        "maximum_rack_inlet_temperature_c": max(rack_temperatures),
        "used_servers": used_servers,
        "hotspot_server_readings": len(hotspot_servers),
        "rack_states": rack_states,
    }


def run_temporal_simulation(
    scheduler_name,
    workload_data,
    vm_templates,
    timestamps,
    scheduler=None,
    infrastructure_config=None,
    pue=PUE,
):
    """Run one scheduler over the same chronological workload."""

    infra_config = infrastructure_config or INFRASTRUCTURE_CONFIG

    racks, servers = build_infrastructure(infra_config)

    vms = clone_vms(vm_templates)
    vms_by_id = {
        vm.vm_id: vm for vm in vms
    }

    reading_map = build_cpu_reading_map(workload_data)
    last_cpu_readings = {}

    assignments = {}
    placed_vm_ids = set()

    rejected_attempts = 0

    # Q-Learning policy coverage diagnostics.
    q_learning_placement_decisions = 0
    q_learning_feasible_candidate_actions = 0
    q_learning_candidates_with_learned_q_values = 0
    q_learning_decisions_with_any_learned_candidate = 0
    q_learning_selected_actions_with_learned_q_values = 0

    interval_energy_readings = []
    snapshot_records = []

    temperature_readings = []
    rack_temperature_readings = []
    hotspot_server_ids = set()

    cpu_snapshot_values = []
    memory_snapshot_values = []
    used_server_readings = []
    active_vm_readings = []

    for index, timestamp in enumerate(timestamps):

        # 1. Apply the CPU readings for this Azure timestamp.
        readings_at_timestamp = reading_map.get(timestamp, {})

        update_vm_cpu_utilization(
            vms_by_id,
            readings_at_timestamp,
            last_cpu_readings,
            timestamp,
        )

        # 2. Release resources belonging to departed VMs.
        remove_departed_vms(
            vms_by_id,
            assignments,
            timestamp,
        )

        # 3. Find active VMs that have not yet been placed.
        waiting_vms = get_unassigned_active_vms(
            vms_by_id,
            assignments,
            timestamp,
        )

        # 4. Place VMs using the selected scheduling method.
        for vm in waiting_vms:

            selected_server = None

            if scheduler_name == "First-Fit":

                for server in servers:
                    if server.can_host(vm):
                        selected_server = server
                        break

            elif scheduler_name == "Q-Learning":

                q_learning_placement_decisions += 1

                feasible_candidates = [
                    server for server in servers
                    if server.can_host(vm)
                ]

                learned_candidates = []

                for candidate_server in feasible_candidates:
                    candidate_state = scheduler.state(
                        vm,
                        servers,
                        racks,
                        candidate_server=candidate_server,
                    )

                    q_learning_feasible_candidate_actions += 1

                    state_values = scheduler.q_table.get(
                        candidate_state,
                        {},
                    )

                    if candidate_server.server_id in state_values:
                        learned_candidates.append(candidate_server.server_id)
                        q_learning_candidates_with_learned_q_values += 1

                if learned_candidates:
                    q_learning_decisions_with_any_learned_candidate += 1

                selected_server = scheduler.choose_server(
                    vm,
                    servers,
                    explore=False,
                    racks=racks,
                )

                if selected_server is not None:
                    selected_state = scheduler.state(
                        vm,
                        servers,
                        racks,
                        candidate_server=selected_server,
                    )

                    selected_state_values = scheduler.q_table.get(
                        selected_state,
                        {},
                    )

                    if selected_server.server_id in selected_state_values:
                        q_learning_selected_actions_with_learned_q_values += 1

            else:
                raise ValueError(
                    f"Unknown scheduler: {scheduler_name}"
                )

            if (
                selected_server is not None
                and selected_server.place_vm(vm)
            ):
                assignments[vm.vm_id] = selected_server
                placed_vm_ids.add(vm.vm_id)
            else:
                rejected_attempts += 1

        # 5. Count active VMs at this timestamp.
        active_vm_count = sum(
            vm.is_active_at(timestamp) for vm in vms
        )

        # 6. Record server and rack conditions.
        snapshot = take_snapshot(
            scheduler_name,
            timestamp,
            servers,
            racks,
            active_vm_count,
            len(placed_vm_ids),
            hotspot_threshold_c=infra_config.hotspot_threshold_c,
        )

        snapshot_records.append(snapshot)

        cpu_snapshot_values.extend(
            server.cpu_utilization for server in servers
        )

        memory_snapshot_values.extend(
            server.memory_utilization for server in servers
        )

        temperature_readings.extend(
            server.temperature_c for server in servers
        )

        rack_temperature_readings.extend(
            rack.inlet_temperature_c for rack in racks
        )

        for server in servers:
            if server.temperature_c >= infra_config.hotspot_threshold_c:
                hotspot_server_ids.add(server.server_id)

        used_server_readings.append(
            sum(bool(server.vms) for server in servers)
        )

        active_vm_readings.append(active_vm_count)

        # 7. Calculate energy and advance thermal conditions
        #    only when there is a following Azure timestamp.
        if index < len(timestamps) - 1:

            next_timestamp = timestamps[index + 1]

            interval_minutes = (
                next_timestamp - timestamp
            ) / 60.0

            interval_energy = calculate_interval_energy(
                servers,
                interval_minutes,
            )

            interval_energy_readings.append(interval_energy)

            snapshot["interval_it_energy_kwh"] = interval_energy
            snapshot["interval_facility_energy_kwh"] = (
                calculate_facility_energy_kwh(
                    interval_energy,
                    pue,
                )
            )

            advance_thermal_model(
                racks,
                time_step_minutes=interval_minutes,
                config=infra_config,
            )

        else:
            snapshot["interval_it_energy_kwh"] = 0.0
            snapshot["interval_facility_energy_kwh"] = 0.0

    # 8. Calculate the overall simulation results.
    total_it_energy = sum(interval_energy_readings)

    total_facility_energy = calculate_facility_energy_kwh(
        total_it_energy,
        pue,
    )

    facility_overhead = calculate_facility_overhead_kwh(
        total_it_energy,
        pue,
    )

    total_vms = len(vms)
    placed_vms = len(placed_vm_ids)

    duration_minutes = (
        timestamps[-1] - timestamps[0]
    ) / 60.0

    results = {
        "scheduler": scheduler_name,
        "total_vms": total_vms,
        "placed_vms": placed_vms,
        "unplaced_vms": total_vms - placed_vms,
        "rejected_attempts": rejected_attempts,
        "q_learning_placement_decisions": q_learning_placement_decisions,
        "q_learning_feasible_candidate_actions": q_learning_feasible_candidate_actions,
        "q_learning_candidates_with_learned_q_values": q_learning_candidates_with_learned_q_values,
        "q_learning_decisions_with_any_learned_candidate": q_learning_decisions_with_any_learned_candidate,
        "q_learning_decisions_without_learned_candidates": (
            q_learning_placement_decisions
            - q_learning_decisions_with_any_learned_candidate
        ),
        "q_learning_selected_actions_with_learned_q_values": (
            q_learning_selected_actions_with_learned_q_values
        ),
        "placement_success_percent": (
            100.0 * placed_vms / total_vms
            if total_vms else 0.0
        ),
        "simulation_snapshots": len(timestamps),
        "simulation_intervals": len(interval_energy_readings),
        "simulation_duration_minutes": duration_minutes,
        "average_active_vms": (
            sum(active_vm_readings) / len(active_vm_readings)
        ),
        "average_cpu_utilization_percent": (
            sum(cpu_snapshot_values) / len(cpu_snapshot_values)
        ),
        "maximum_cpu_utilization_percent": max(cpu_snapshot_values),
        "average_memory_utilization_percent": (
            sum(memory_snapshot_values) / len(memory_snapshot_values)
        ),
        "maximum_memory_utilization_percent": max(memory_snapshot_values),
        "average_temperature_c": (
            sum(temperature_readings) / len(temperature_readings)
        ),
        "maximum_temperature_c": max(temperature_readings),
        "average_rack_inlet_temperature_c": (
            sum(rack_temperature_readings)
            / len(rack_temperature_readings)
        ),
        "maximum_rack_inlet_temperature_c": max(
            rack_temperature_readings
        ),
        "hotspot_server_count": len(hotspot_server_ids),
        "hotspot_server_readings": sum(
            record["hotspot_server_readings"]
            for record in snapshot_records
        ),
        "average_used_servers": (
            sum(used_server_readings) / len(used_server_readings)
        ),
        "peak_used_servers": max(used_server_readings),
        "it_energy_kwh": total_it_energy,
        "facility_overhead_kwh": facility_overhead,
        "total_facility_energy_kwh": total_facility_energy,
        "pue": pue,
        "average_it_energy_per_interval_kwh": (
            total_it_energy / len(interval_energy_readings)
            if interval_energy_readings else 0.0
        ),
    }

    return results, snapshot_records

def parse_arguments(argv=None):
    """Parse configurable temporal comparison parameters."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare First-Fit and trained Q-Learning "
            "using chronological Azure CPU time-series data."
        )
    )

    # Azure workload
    parser.add_argument("--vms", type=int, default=VM_LIMIT)
    parser.add_argument("--start-timestamp", type=int, default=START_TIMESTAMP)
    parser.add_argument("--end-timestamp", type=int, default=END_TIMESTAMP)

    # Infrastructure
    parser.add_argument("--servers", type=int, default=DEFAULT_SERVER_COUNT)
    parser.add_argument("--racks", type=int, default=DEFAULT_RACK_COUNT)
    parser.add_argument("--server-vcpus", type=int, default=32)
    parser.add_argument("--server-memory", type=float, default=128.0)

        # Thermal configuration
    parser.add_argument(
        "--ambient-temperatures",
        type=float,
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--inlet-temperatures",
        type=float,
        nargs="+",
        default=None,
    )
    parser.add_argument("--warm-threshold", type=float, default=28.0)
    parser.add_argument("--hot-threshold", type=float, default=32.0)
    parser.add_argument("--hotspot-threshold", type=float, default=35.0)
    parser.add_argument("--server-heat-gain", type=float, default=0.12)
    parser.add_argument("--server-cooling-rate", type=float, default=0.08)
    parser.add_argument("--rack-heat-gain", type=float, default=0.02)
    parser.add_argument("--rack-cooling-rate", type=float, default=0.08)
    parser.add_argument("--thermal-step-minutes", type=float, default=5.0)

    # Evaluation
    parser.add_argument("--pue", type=float, default=PUE)
    parser.add_argument("--seed", type=int, default=42)

    # Files
    parser.add_argument("--q-table", type=Path, default=Q_TABLE_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--result-file",
        type=Path,
        default=Path(RESULT_FILE.name),
    )
    parser.add_argument(
        "--timeseries-file",
        type=Path,
        default=Path(TIMESERIES_FILE.name),
    )

    return parser.parse_args(argv)


def build_cli_configs(args):
    """Build infrastructure settings from comparison CLI arguments."""

    return build_infrastructure_config(
        server_count=args.servers,
        rack_count=args.racks,
        server_vcpus=args.server_vcpus,
        server_memory_gb=args.server_memory,
        ambient_temperatures=args.ambient_temperatures,
        inlet_temperatures=args.inlet_temperatures,
        warm_threshold=args.warm_threshold,
        hot_threshold=args.hot_threshold,
        hotspot_threshold=args.hotspot_threshold,
        server_heat_gain=args.server_heat_gain,
        server_cooling_rate=args.server_cooling_rate,
        rack_heat_gain=args.rack_heat_gain,
        rack_cooling_rate=args.rack_cooling_rate,
        thermal_step_minutes=args.thermal_step_minutes,
    )


def validate_comparison_parameters(
    max_vms,
    seed,
    pue,
):
    """Validate general comparison parameters."""

    if (
        isinstance(max_vms, bool)
        or not isinstance(max_vms, int)
        or max_vms <= 0
    ):
        raise ValueError("max_vms must be a positive integer.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    if (
        isinstance(pue, bool)
        or not isinstance(pue, (int, float))
        or not math.isfinite(pue)
        or pue < 1
    ):
        raise ValueError("pue must be a finite number greater than or equal to 1.")

def main(
    max_vms=VM_LIMIT,
    start_timestamp=START_TIMESTAMP,
    end_timestamp=END_TIMESTAMP,
    server_count=DEFAULT_SERVER_COUNT,
    rack_count=DEFAULT_RACK_COUNT,
    server_vcpus=32,
    server_memory_gb=128.0,
    pue=PUE,
    seed=42,
    q_table_file=Q_TABLE_FILE,
    output_dir=OUTPUT_DIR,
    result_file=RESULT_FILE.name,
    timeseries_file=TIMESERIES_FILE.name,
    infrastructure_config=None,
):
    """Load the workload and compare both schedulers."""

    validate_comparison_parameters(
        max_vms=max_vms,
        seed=seed,
        pue=pue,
    )

    infra_config = infrastructure_config or build_infrastructure_config(
        server_count=server_count,
        rack_count=rack_count,
        server_vcpus=server_vcpus,
        server_memory_gb=server_memory_gb,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q_table_file = Path(q_table_file)

    result_file = Path(result_file)
    if not result_file.is_absolute():
        result_file = output_dir / result_file

    timeseries_file = Path(timeseries_file)
    if not timeseries_file.is_absolute():
        timeseries_file = output_dir / timeseries_file

    print("=== Loading chronological Azure workload ===")

    workload_data, vm_templates, timestamps = load_timeseries_workload(
        max_vms=max_vms,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )

    print("\n=== Temporal comparison configuration ===")
    print(f"Selected VMs: {len(vm_templates)}")
    print(f"Requested VM limit: {max_vms}")
    print(f"First timestamp: {timestamps[0]} seconds")
    print(f"Last timestamp: {timestamps[-1]} seconds")
    print(f"Workload snapshots: {len(timestamps)}")
    print(
        f"Time interval: "
        f"{(timestamps[1] - timestamps[0]) / 60:.1f} minutes"
    )
    print(
        f"Simulation duration: "
        f"{(timestamps[-1] - timestamps[0]) / 60:.1f} minutes"
    )
    print(f"Racks: {len(infra_config.servers_per_rack)}")
    print(f"Servers per rack: {infra_config.servers_per_rack}")
    print(f"Total servers: {infra_config.server_count}")
    print(f"Server capacity: {infra_config.server_vcpus} vCPUs")
    print(f"Server memory: {infra_config.server_memory_gb} GB")
    print(
        f"Hotspot threshold: "
        f"{infra_config.hotspot_threshold_c:.1f} C"
    )
    print(f"Illustrative PUE: {pue}")
    print(f"Q-table: {q_table_file}")
    print(f"Random seed: {seed}")

    print("\n=== Running First-Fit ===")

    first_fit_results, first_fit_series = run_temporal_simulation(
        "First-Fit",
        workload_data,
        vm_templates,
        timestamps,
        infrastructure_config=infra_config,
        pue=pue,
    )

    print("First-Fit simulation completed.")

    print("\n=== Loading trained Q-Learning policy ===")

    q_learning_scheduler = load_trained_scheduler(
        q_table_file=q_table_file,
        infrastructure_config=infra_config,
        seed=seed,
    )

    print("\n=== Running Q-Learning ===")

    q_learning_results, q_learning_series = run_temporal_simulation(
        "Q-Learning",
        workload_data,
        vm_templates,
        timestamps,
        scheduler=q_learning_scheduler,
        infrastructure_config=infra_config,
        pue=pue,
    )

    print("Q-Learning simulation completed.")

    # Save the overall comparison.
    results_df = pd.DataFrame([
        first_fit_results,
        q_learning_results,
    ])

    results_df.to_csv(result_file, index=False)

    # Save the per-timestamp measurements.
    timeseries_df = pd.DataFrame(
        first_fit_series + q_learning_series
    )

    timeseries_df.to_csv(timeseries_file, index=False)

        # Save detailed rack, server, and VM state for dashboard visualization.
    detailed_snapshot_file = timeseries_file.with_name(
        f"{timeseries_file.stem}_details.json"
    )

    with detailed_snapshot_file.open("w", encoding="utf-8") as file:
        json.dump(
            first_fit_series + q_learning_series,
            file,
            indent=2,
        )

    display_columns = [
        "scheduler",
        "placed_vms",
        "unplaced_vms",
        "placement_success_percent",
        "it_energy_kwh",
        "facility_overhead_kwh",
        "total_facility_energy_kwh",
        "average_temperature_c",
        "maximum_temperature_c",
        "average_rack_inlet_temperature_c",
        "maximum_rack_inlet_temperature_c",
        "hotspot_server_count",
        "average_cpu_utilization_percent",
        "average_memory_utilization_percent",
        "average_used_servers",
    ]

    print("\n=== TEMPORAL SCHEDULER COMPARISON ===")
    print(
        results_df[display_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\n=== Output files saved ===")
    print(f"Comparison results: {result_file}")
    print(f"Timestamp measurements: {timeseries_file}")
    print(f"Detailed snapshots: {detailed_snapshot_file}")

    print("\nNote:")
    print(
        "For a same-workload evaluation, use the same VM limit, "
        "timestamp range, and infrastructure topology used during training."
    )
    print(
        "The Q-table does not currently store training configuration metadata; "
        "matching these settings must be ensured by the experiment."
    )
    print(
        "PUE and thermal parameters are simulation assumptions, "
        "not measured Azure facility values."
    )

    return results_df, timeseries_df


def main_from_cli():
    """Run temporal comparison using command-line configuration."""

    args = parse_arguments()
    infra_config = build_cli_configs(args)

    return main(
        max_vms=args.vms,
        start_timestamp=args.start_timestamp,
        end_timestamp=args.end_timestamp,
        server_count=args.servers,
        rack_count=args.racks,
        server_vcpus=args.server_vcpus,
        server_memory_gb=args.server_memory,
        pue=args.pue,
        seed=args.seed,
        q_table_file=args.q_table,
        output_dir=args.output_dir,
        result_file=args.result_file,
        timeseries_file=args.timeseries_file,
        infrastructure_config=infra_config,
    )


if __name__ == "__main__":
    main_from_cli()
