
"""Evaluate First-Fit and Q-Learning with simulated server power states."""

import argparse
import ast
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.energy_model import (
    calculate_facility_energy_kwh,
    calculate_facility_overhead_kwh,
    calculate_power_state_energy_kwh,
)
from src.infrastructure import (
    advance_thermal_model,
    build_racks,
    flatten_servers,
)
from src.models import ServerPowerState
from src.power_state_controller import (
    PowerStateConfig,
    ServerPowerStateController,
)
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.models import VM
from src.synthetic_workload import generate_synthetic_workload

from src.train_q_learning_synthetic_fragmentation import (
    INFRASTRUCTURE_CONFIG,
    Q_TABLE_FILE,
    TRAINING_WORKLOAD_CONFIG,
    distribute_servers,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

# Experiment configuration.
TEST_SEED = 2026
TEST_VM_COUNT = 500

METRICS_FILE = (
    OUTPUT_DIR
    / f"scheduler_synthetic_power_states_{TEST_VM_COUNT}_vms_metrics.csv"
)

TIMESERIES_FILE = (
    OUTPUT_DIR
    / f"scheduler_synthetic_power_states_{TEST_VM_COUNT}_vms_timeseries.csv"
)


# Illustrative facility overhead assumption, not measured cooling data.
PUE = 1.5

# Simulated power-management assumptions.
IDLE_TIMEOUT_MINUTES = 10.0
STARTUP_DELAY_MINUTES = 5.0

POWER_STATE_CONFIG = PowerStateConfig(
    idle_timeout_minutes=IDLE_TIMEOUT_MINUTES,
    startup_delay_minutes=STARTUP_DELAY_MINUTES,
)

# Each simulation interval represents this many minutes.
TIME_STEP_MINUTES = INFRASTRUCTURE_CONFIG.thermal_step_minutes

def parse_arguments(argv=None):
    """Parse configurable synthetic power-state experiment arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Compare First-Fit and Q-Learning with server power states."
        )
    )

    # Workload settings
    parser.add_argument("--vms", type=int, default=TEST_VM_COUNT)
    parser.add_argument("--min-vcpus", type=int, default=TRAINING_WORKLOAD_CONFIG.min_vcpus)
    parser.add_argument("--max-vcpus", type=int, default=TRAINING_WORKLOAD_CONFIG.max_vcpus)
    parser.add_argument("--min-memory-gb", type=float, default=TRAINING_WORKLOAD_CONFIG.min_memory_gb)
    parser.add_argument("--max-memory-gb", type=float, default=TRAINING_WORKLOAD_CONFIG.max_memory_gb)
    parser.add_argument("--min-cpu-utilization", type=float, default=TRAINING_WORKLOAD_CONFIG.min_cpu_utilization)
    parser.add_argument("--max-cpu-utilization", type=float, default=TRAINING_WORKLOAD_CONFIG.max_cpu_utilization)
    parser.add_argument(
        "--profile",
        choices=["low", "medium", "high", "custom"],
        default=TRAINING_WORKLOAD_CONFIG.profile,
    )
    parser.add_argument("--seed", type=int, default=TEST_SEED)

    # Infrastructure settings
    parser.add_argument("--servers", type=int, default=INFRASTRUCTURE_CONFIG.server_count)
    parser.add_argument("--racks", type=int, default=INFRASTRUCTURE_CONFIG.rack_count)
    parser.add_argument("--server-vcpus", type=int, default=INFRASTRUCTURE_CONFIG.server_vcpus)
    parser.add_argument("--server-memory", type=float, default=INFRASTRUCTURE_CONFIG.server_memory_gb)

    # Power-state and energy settings
    parser.add_argument("--pue", type=float, default=PUE)
    parser.add_argument(
        "--idle-timeout-minutes",
        type=float,
        default=IDLE_TIMEOUT_MINUTES,
    )
    parser.add_argument(
        "--startup-delay-minutes",
        type=float,
        default=STARTUP_DELAY_MINUTES,
    )
    parser.add_argument(
        "--time-step-minutes",
        type=float,
        default=TIME_STEP_MINUTES,
    )

    # Input and output paths
    parser.add_argument("--q-table", type=Path, default=Q_TABLE_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    return parser.parse_args(argv)

def build_cli_configs(args):
    """Build workload, infrastructure, and power-state configurations."""

    workload_config = replace(
        TRAINING_WORKLOAD_CONFIG,
        vm_count=args.vms,
        min_vcpus=args.min_vcpus,
        max_vcpus=args.max_vcpus,
        min_memory_gb=args.min_memory_gb,
        max_memory_gb=args.max_memory_gb,
        min_cpu_utilization=args.min_cpu_utilization,
        max_cpu_utilization=args.max_cpu_utilization,
        profile=args.profile,
        seed=args.seed,
    )

    servers_per_rack = distribute_servers(
        args.servers,
        args.racks,
    )

    ambient_temperatures = tuple(
        [24.0, 30.0] + [25.0] * max(0, args.racks - 2)
    )[:args.racks]

    inlet_temperatures = tuple(
        [25.0, 32.0] + [25.0] * max(0, args.racks - 2)
    )[:args.racks]

    infrastructure_config = replace(
        INFRASTRUCTURE_CONFIG,
        servers_per_rack=servers_per_rack,
        server_vcpus=args.server_vcpus,
        server_memory_gb=args.server_memory,
        rack_ambient_temperatures_c=ambient_temperatures,
        rack_inlet_temperatures_c=inlet_temperatures,
    )

    power_state_config = PowerStateConfig(
        idle_timeout_minutes=args.idle_timeout_minutes,
        startup_delay_minutes=args.startup_delay_minutes,
    )

    return workload_config, infrastructure_config, power_state_config


def validate_policy_compatibility(
    infrastructure_config,
    time_step_minutes,
    training_config=INFRASTRUCTURE_CONFIG,
):
    """Prevent evaluation with infrastructure incompatible with the saved Q-table."""

    differences = []

    for field_name in training_config.__dataclass_fields__:
        expected = getattr(training_config, field_name)
        actual = getattr(infrastructure_config, field_name)

        if actual != expected:
            differences.append(
                f"{field_name}: training={expected}, evaluation={actual}"
            )

    if differences:
        details = "\n".join(f"  - {item}" for item in differences)
        raise ValueError(
            "Evaluation infrastructure is incompatible with the "
            "currently loaded Q-table.\n"
            f"Configuration differences:\n{details}\n"
            "Retrain the Q-Learning policy for this infrastructure "
            "before evaluating it."
        )

    if abs(
        time_step_minutes - training_config.thermal_step_minutes
    ) > 1e-9:
        raise ValueError(
            "Evaluation time step must match the Q-table training "
            f"time step ({training_config.thermal_step_minutes} minutes). "
            f"Received {time_step_minutes} minutes."
        )


def load_trained_scheduler(
    q_table_file=None,
    infrastructure_config=None,
    seed=TEST_SEED,
):
    """Load the saved synthetic Q-table without further training."""

    q_table_file = Path(q_table_file or Q_TABLE_FILE)
    infrastructure_config = (
        infrastructure_config or INFRASTRUCTURE_CONFIG
    )

    if not q_table_file.exists():
        raise FileNotFoundError(
            f"Trained Q-table not found: {q_table_file}. "
            "Run the synthetic training script first."
        )

    config = QLearningConfig(
        epsilon=0.0,
        warm_temperature_c=infrastructure_config.warm_threshold_c,
        hot_temperature_c=infrastructure_config.hot_threshold_c,
        hotspot_temperature_c=infrastructure_config.hotspot_threshold_c,
    )

    scheduler = QLearningScheduler(config, seed=seed)

    with open(q_table_file, "r", encoding="utf-8") as file:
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

def advance_simulation_interval(
    racks,
    servers,
    power_controller,
    infrastructure_config=None,
    time_step_minutes=None,
):
    """Advance energy, temperature, and power-state timers by one interval."""

    infrastructure_config = (
        infrastructure_config or INFRASTRUCTURE_CONFIG
    )
    time_step_minutes = (
        time_step_minutes
        if time_step_minutes is not None
        else TIME_STEP_MINUTES
    )

    interval_energy = calculate_power_state_energy_kwh(
        servers,
        time_step_minutes=time_step_minutes,
    )

    advance_thermal_model(
        racks,
        time_step_minutes=time_step_minutes,
        config=infrastructure_config,
    )

    power_controller.advance_time(
        servers,
        time_step_minutes=time_step_minutes,
    )

    return interval_energy

def collect_system_measurements(
    racks,
    servers,
    temperature_readings,
    rack_temperature_readings,
    cpu_readings,
    memory_readings,
    used_server_readings,
    infrastructure_config=None,
):
    """Collect system measurements at the current simulation time."""

    infrastructure_config = (
        infrastructure_config or INFRASTRUCTURE_CONFIG
    )

    server_temperatures = [
        server.temperature_c for server in servers
    ]

    rack_temperatures = [
        rack.inlet_temperature_c for rack in racks
    ]

    server_cpu = [
        server.cpu_utilization for server in servers
    ]

    server_memory = [
        server.memory_utilization for server in servers
    ]

    used_servers = sum(
        1 for server in servers if server.vms
    )

    current_hotspots = [
        server
        for server in servers
        if server.temperature_c
        >= infrastructure_config.hotspot_threshold_c
    ]

    temperature_readings.extend(server_temperatures)
    rack_temperature_readings.extend(rack_temperatures)
    cpu_readings.extend(server_cpu)
    memory_readings.extend(server_memory)
    used_server_readings.append(used_servers)

    return (
        server_temperatures,
        rack_temperatures,
        server_cpu,
        server_memory,
        used_servers,
        current_hotspots,
    )

def start_server_for_vm(
    vm,
    racks,
    servers,
    power_controller,
    temperature_readings,
    rack_temperature_readings,
    cpu_readings,
    memory_readings,
    used_server_readings,
    hotspot_readings,
    hotspot_server_ids,
    infrastructure_config=None,
    time_step_minutes=None,
):
    """Start an OFF server and measure every startup interval."""

    infrastructure_config = (
        infrastructure_config or INFRASTRUCTURE_CONFIG
    )
    time_step_minutes = (
        time_step_minutes
        if time_step_minutes is not None
        else TIME_STEP_MINUTES
    )

    for server in servers:
        if (
            server.power_state == ServerPowerState.OFF
            and vm.vcpus <= server.total_vcpus
            and vm.memory_gb <= server.total_memory_gb
        ):
            started = power_controller.request_start(server)

            if not started:
                continue

            startup_energy = 0.0
            startup_wait_minutes = 0.0
            startup_hotspot_readings = 0

            while server.power_state == ServerPowerState.STARTING:
                remaining_startup_minutes = (
                    power_controller.config.startup_delay_minutes
                    - power_controller.startup_minutes.get(
                        server.server_id,
                        0.0,
                    )
                )

                startup_interval_minutes = min(
                    time_step_minutes,
                    remaining_startup_minutes,
                )

                startup_energy += advance_simulation_interval(
                    racks,
                    servers,
                    power_controller,
                    infrastructure_config=infrastructure_config,
                    time_step_minutes=startup_interval_minutes,
                )

                startup_wait_minutes += startup_interval_minutes

                (
                    _,
                    _,
                    _,
                    _,
                    _,
                    current_hotspots,
                ) = collect_system_measurements(
                    racks,
                    servers,
                    temperature_readings,
                    rack_temperature_readings,
                    cpu_readings,
                    memory_readings,
                    used_server_readings,
                    infrastructure_config=infrastructure_config,
                )

                hotspot_readings[0] += len(current_hotspots)
                startup_hotspot_readings += len(current_hotspots)

                for hotspot_server in current_hotspots:
                    hotspot_server_ids.add(hotspot_server.server_id)


            if server.can_host(vm):
                return (
                    server,
                    startup_energy,
                    startup_wait_minutes,
                    startup_hotspot_readings,
                )

    return None, 0.0, 0.0, 0

def select_server_q_learning(vm, servers, racks, scheduler):
    """Select a feasible server using the frozen trained policy."""

    return scheduler.choose_server(
        vm,
        servers,
        explore=False,
        racks=racks,
    )



def run_simulation(
    scheduler_name,
    workload,
    scheduler=None,
    infrastructure_config=None,
    power_state_config=None,
    time_step_minutes=None,
    pue=None,
):
    """Run one scheduler with simulated server power management."""

    infrastructure_config = (
        infrastructure_config or INFRASTRUCTURE_CONFIG
    )
    power_state_config = power_state_config or POWER_STATE_CONFIG
    time_step_minutes = (
        time_step_minutes
        if time_step_minutes is not None
        else TIME_STEP_MINUTES
    )
    pue = pue if pue is not None else PUE

    racks = build_racks(infrastructure_config)
    servers = flatten_servers(racks)

    power_controller = ServerPowerStateController(
        power_state_config
    )

    placed_vms = 0
    rejected_vms = 0

    total_it_energy = 0.0
    elapsed_minutes = 0.0

    startup_count = 0
    total_startup_wait_minutes = 0.0

    temperature_readings = []
    rack_temperature_readings = []
    cpu_readings = []
    memory_readings = []
    used_server_readings = []

    hotspot_readings = [0]
    hotspot_server_ids = set()

    timeseries = []

    for index, vm in enumerate(clone_workload(workload), start=1):

        if scheduler_name == "First-Fit":
            selected_server = select_server_first_fit(
                vm,
                servers,
            )

        elif scheduler_name == "Q-Learning":
            selected_server = select_server_q_learning(
                vm,
                servers,
                racks,
                scheduler,
            )

        else:
            raise ValueError(f"Unknown scheduler: {scheduler_name}")

        startup_energy = 0.0
        startup_wait_minutes = 0.0
        startup_hotspot_readings = 0

        # If no online server can host the VM, try starting an OFF server.
        if selected_server is None:
            (
                started_server,
                startup_energy,
                startup_wait_minutes,
                startup_hotspot_readings,
            ) = start_server_for_vm(
                vm,
                racks,
                servers,
                power_controller,
                temperature_readings,
                rack_temperature_readings,
                cpu_readings,
                memory_readings,
                used_server_readings,
                hotspot_readings,
                hotspot_server_ids,
                infrastructure_config=infrastructure_config,
                time_step_minutes=time_step_minutes,
            )

            if started_server is not None:
                startup_count += 1
                total_startup_wait_minutes += startup_wait_minutes

                # Startup intervals also consume energy and simulation time.
                total_it_energy += startup_energy
                elapsed_minutes += startup_wait_minutes

                # Retry the same VM using the selected scheduling policy.
                if scheduler_name == "First-Fit":
                    selected_server = select_server_first_fit(
                        vm,
                        servers,
                    )

                else:
                    selected_server = select_server_q_learning(
                        vm,
                        servers,
                        racks,
                        scheduler,
                    )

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



        # Account for one normal VM-arrival interval.
        interval_energy = advance_simulation_interval(
            racks,
            servers,
            power_controller,
            infrastructure_config=infrastructure_config,
            time_step_minutes=time_step_minutes,
        )

        total_it_energy += interval_energy
        elapsed_minutes += time_step_minutes

        # Measure the system at the end of the normal interval.
        (
            server_temperatures,
            rack_temperatures,
            server_cpu,
            server_memory,
            used_servers,
            current_hotspots,
        ) = collect_system_measurements(
            racks,
            servers,
            temperature_readings,
            rack_temperature_readings,
            cpu_readings,
            memory_readings,
            used_server_readings,
            infrastructure_config=infrastructure_config,
        )

        hotspot_readings[0] += len(current_hotspots)

        for server in current_hotspots:
            hotspot_server_ids.add(server.server_id)

        timeseries.append({
            "scheduler": scheduler_name,
            "attempt": index,
            "elapsed_minutes": elapsed_minutes,
            "vm_id": vm.vm_id,
            "placement_status": placement_status,
            "selected_server": selected_server_id,
            "placed_vms_so_far": placed_vms,
            "rejected_vms_so_far": rejected_vms,
            "startup_count": startup_count,
            "startup_wait_minutes": startup_wait_minutes,
            "startup_wait_infrastructure_energy_kwh": startup_energy,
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
            "off_servers": sum(
                1 for server in servers
                if server.power_state == ServerPowerState.OFF
            ),
            "startup_hotspot_server_readings": startup_hotspot_readings,
            "hotspot_server_readings": len(current_hotspots),
            "it_energy_interval_kwh": (
               interval_energy + startup_energy
            ),
        })

    facility_energy = calculate_facility_energy_kwh(
        total_it_energy,
        pue,
    )

    facility_overhead = calculate_facility_overhead_kwh(
        total_it_energy,
        pue,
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
        "hotspot_server_readings": hotspot_readings[0],
        "unique_hotspot_servers": len(hotspot_server_ids),
        "startup_count": startup_count,
        "total_startup_wait_minutes": total_startup_wait_minutes,
        "total_elapsed_minutes": elapsed_minutes,
        "off_servers_at_end": sum(
            1 for server in servers
            if server.power_state == ServerPowerState.OFF
        ),
        "it_energy_kwh": total_it_energy,
        "facility_overhead_energy_kwh": facility_overhead,
        "facility_energy_kwh": facility_energy,
        "pue_assumption": pue,
    }

    return metrics, timeseries



def main():
    """Evaluate both schedulers on the same synthetic workload."""

    args = parse_arguments()

    (
        workload_config,
        infrastructure_config,
        power_state_config,
    ) = build_cli_configs(args)

    validate_policy_compatibility(
        infrastructure_config,
        args.time_step_minutes,
)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_file = (
        output_dir
        / f"scheduler_synthetic_power_states_{args.vms}_vms_metrics.csv"
    )

    timeseries_file = (
        output_dir
        / f"scheduler_synthetic_power_states_{args.vms}_vms_timeseries.csv"
    )

    test_workload = generate_synthetic_workload(workload_config)

    print("\n=== Independent Synthetic Scheduler Evaluation ===")
    print(f"Test workload VMs: {len(test_workload)}")
    print(f"Test seed: {args.seed}")
    print(f"Q-table file: {args.q_table}")
    print(f"Infrastructure racks: {infrastructure_config.rack_count}")
    print(f"Infrastructure servers: {infrastructure_config.server_count}")
    print(f"Server vCPU capacity: {infrastructure_config.server_vcpus}")
    print(f"Server memory capacity: {infrastructure_config.server_memory_gb} GB")
    print(f"Time step: {args.time_step_minutes} minutes")
    print(f"PUE assumption: {args.pue}")

    scheduler = load_trained_scheduler(
        q_table_file=args.q_table,
        infrastructure_config=infrastructure_config,
        seed=args.seed,
    )

    print(f"Loaded Q-table states: {len(scheduler.q_table)}")

    first_fit_metrics, first_fit_timeseries = run_simulation(
        "First-Fit",
        test_workload,
        infrastructure_config=infrastructure_config,
        power_state_config=power_state_config,
        time_step_minutes=args.time_step_minutes,
        pue=args.pue,
    )

    q_learning_metrics, q_learning_timeseries = run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=scheduler,
        infrastructure_config=infrastructure_config,
        power_state_config=power_state_config,
        time_step_minutes=args.time_step_minutes,
        pue=args.pue,
    )

    metrics_df = pd.DataFrame([
        first_fit_metrics,
        q_learning_metrics,
    ])

    timeseries_df = pd.DataFrame(
        first_fit_timeseries + q_learning_timeseries
    )

    metrics_df.to_csv(metrics_file, index=False)
    timeseries_df.to_csv(timeseries_file, index=False)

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
    print(f"Metrics: {metrics_file}")
    print(f"Timeseries: {timeseries_file}")


if __name__ == "__main__":
    main()
