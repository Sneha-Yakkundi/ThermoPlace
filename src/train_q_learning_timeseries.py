
"""Train Q-Learning using chronological Azure CPU workload data."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.azure_adapter import load_azure_workload, row_to_vm
from src.models import VM
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.infrastructure import (
    InfrastructureConfig,
    build_racks,
    flatten_servers,
    advance_thermal_model,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

Q_TABLE_FILE = OUTPUT_DIR / "q_learning_timeseries_warm_table.json"
HISTORY_FILE = OUTPUT_DIR / "q_learning_timeseries_warm_history.csv"

VM_LIMIT = 100
EPISODES = 20
INITIAL_EPSILON = 0.20
MIN_EPSILON = 0.05
EPSILON_DECAY = 0.95


INFRASTRUCTURE_CONFIG = InfrastructureConfig(
    rack_ambient_temperatures_c=(24.0, 30.0),
    rack_inlet_temperatures_c=(25.0, 32.0),
)

START_TIMESTAMP = 0
END_TIMESTAMP = 12900


def load_timeseries_workload(
    max_vms=VM_LIMIT,
    start_timestamp=START_TIMESTAMP,
    end_timestamp=END_TIMESTAMP,
):
    """Load all available CPU readings for the selected Azure VMs."""

    for name, value in (
        ("max_vms", max_vms),
        ("start_timestamp", start_timestamp),
        ("end_timestamp", end_timestamp),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    if max_vms <= 0:
        raise ValueError("max_vms must be greater than zero.")

    if start_timestamp < 0:
        raise ValueError("start_timestamp cannot be negative.")

    if end_timestamp <= start_timestamp:
        raise ValueError("end_timestamp must be greater than start_timestamp.")

    if (end_timestamp - start_timestamp) % 300 != 0:
        raise ValueError(
            "The selected time range must align with 300-second Azure snapshots."
        )

    data, overflow = load_azure_workload(max_vms=max_vms)

    if data.empty:
        raise ValueError("No supported Azure workload records found.")

    # Keep the selected experimental time range.
    data = data[
        data["timestamp"].between(
            start_timestamp,
            end_timestamp,
        )
    ].copy()

    if data.empty:
        raise ValueError("No readings found in the selected time range.")

    # Keep readings in chronological order.
    data = data.sort_values(["timestamp", "vm id"]).reset_index(drop=True)

    # Create one VM object per distinct VM using its first available row.
    first_rows = (
        data.drop_duplicates("vm id", keep="first")
        .sort_values("vm id")
    )

    vm_templates = [
        row_to_vm(row)
        for _, row in first_rows.iterrows()
    ]

    timestamps = sorted(
        data["timestamp"].astype(int).unique().tolist()
    )

    expected_timestamps = list(
        range(start_timestamp, end_timestamp + 1, 300)
    )

    if timestamps != expected_timestamps:
        raise ValueError(
            "Unexpected Azure timestamps. "
            f"Expected {len(expected_timestamps)} snapshots, "
            f"but found {len(timestamps)}."
        )

    print("\n=== Temporal training workload ===")
    print(f"Selected VMs: {len(vm_templates)}")
    print(f"CPU reading records: {len(data):,}")
    print(f"Workload snapshots: {len(timestamps)}")
    print(f"First timestamp: {timestamps[0]} seconds")
    print(f"Last timestamp: {timestamps[-1]} seconds")
    print(f"Overflow records excluded: {len(overflow):,}")

    return data, vm_templates, timestamps




def build_cpu_reading_map(data):
    """Create a timestamp-to-VM CPU reading lookup."""

    reading_map = {}

    for row in data.to_dict("records"):
        timestamp = int(row["timestamp"])
        vm_id = str(row["vm id"])
        cpu = float(row["avg cpu"])

        reading_map.setdefault(timestamp, {})[vm_id] = cpu

    return reading_map


def update_vm_cpu_utilization(
    vms_by_id,
    readings_at_timestamp,
    last_cpu_readings,
    timestamp,
):
    """Update active VMs using new readings or their last observed CPU."""

    for vm_id, vm in vms_by_id.items():

        if not vm.is_active_at(timestamp):
            continue

        if vm_id in readings_at_timestamp:
            cpu = readings_at_timestamp[vm_id]
            last_cpu_readings[vm_id] = cpu
        else:
            # Carry forward the last observed CPU reading.
            # Before the first reading, use the documented 0% assumption.
            cpu = last_cpu_readings.get(vm_id, 0.0)

        vm.cpu_utilization = cpu


def create_episode_infrastructure(infrastructure_config=None):
    """Create fresh racks and servers for one training episode."""

    infra_config = infrastructure_config or INFRASTRUCTURE_CONFIG

    racks = build_racks(infra_config)
    servers = flatten_servers(racks)

    return racks, servers


def remove_departed_vms(vms_by_id, assignments, timestamp):
    """Remove VMs that are no longer active."""

    departed_vm_ids = []

    for vm_id, server in list(assignments.items()):
        vm = vms_by_id[vm_id]

        if not vm.is_active_at(timestamp):
            server.remove_vm(vm_id)
            departed_vm_ids.append(vm_id)

    for vm_id in departed_vm_ids:
        del assignments[vm_id]

    return departed_vm_ids


def get_unassigned_active_vms(vms_by_id, assignments, timestamp):
    """Return active VMs that do not currently have a server assignment."""

    active_vms = []

    for vm_id, vm in vms_by_id.items():
        if vm.is_active_at(timestamp) and vm_id not in assignments:
            active_vms.append(vm)

    # Use a consistent order for both scheduling algorithms.
    active_vms.sort(key=lambda vm: vm.vm_id)

    return active_vms


def get_candidate_server_states(vm, servers, racks, scheduler):
    """Build a Q-Learning state for every server that can host the VM."""

    candidate_states = {}

    for server in servers:
        if server.can_host(vm):
            state = scheduler.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )

            candidate_states[server.server_id] = state

    return candidate_states



def place_vm_with_q_learning(
    vm,
    servers,
    racks,
    scheduler,
    assignments,
    explore=True,
):
    """Choose a feasible server and place the VM."""

    candidate_states = get_candidate_server_states(
        vm,
        servers,
        racks,
        scheduler,
    )

    if not candidate_states:
        return None, -1.0, None

    selected_server = scheduler.choose_server(
        vm,
        servers,
        explore=explore,
        racks=racks,
    )

    if selected_server is None:
        return None, -1.0, None

    selected_state = candidate_states[selected_server.server_id]

    selected_server.place_vm(vm)
    assignments[vm.vm_id] = selected_server

    rack = next(
        rack for rack in racks
        if rack.rack_id == selected_server.rack_id
    )

    reward = 1.0 + scheduler.reward(selected_server, rack)

    return selected_server, reward, selected_state


def update_previous_transition(
    scheduler,
    previous_transition,
    next_state_actions,
    terminal=False,
):
    """Complete the previous Q-Learning transition."""

    if previous_transition is None:
        return

    state, action, reward = previous_transition

    scheduler.update(
        state=state,
        action=action,
        reward=reward,
        next_state=None,
        next_state_actions=next_state_actions,
        terminal=terminal,
    )


def train_timeseries_episode(
    scheduler,
    data,
    vm_templates,
    timestamps,
    episode_number,
    infrastructure_config=None,
):
    """Train one episode using chronological Azure CPU readings."""

    infra_config = infrastructure_config or INFRASTRUCTURE_CONFIG

    vms_by_id = {
        vm.vm_id: VM(
            vm_id=vm.vm_id,
            vcpus=vm.vcpus,
            memory_gb=vm.memory_gb,
            cpu_utilization=0.0,
            created_at=vm.created_at,
            deleted_at=vm.deleted_at,
        )
        for vm in vm_templates
    }

    readings = build_cpu_reading_map(data)
    last_cpu_readings = {}

    racks, servers = create_episode_infrastructure(infra_config)
    assignments = {}

    previous_transition = None

    placed_vm_ids = set()
    rejected_attempts = 0
    total_reward = 0.0
    hotspot_readings = 0
    temperature_readings = []

    for index, timestamp in enumerate(timestamps):

        readings_at_timestamp = readings.get(timestamp, {})

        update_vm_cpu_utilization(
            vms_by_id,
            readings_at_timestamp,
            last_cpu_readings,
            timestamp,
        )

        departed = remove_departed_vms(
            vms_by_id,
            assignments,
            timestamp,
        )

        waiting_vms = get_unassigned_active_vms(
            vms_by_id,
            assignments,
            timestamp,
        )

        for vm in waiting_vms:

            candidate_states = get_candidate_server_states(
                vm,
                servers,
                racks,
                scheduler,
            )

            if previous_transition is not None:
                update_previous_transition(
                    scheduler,
                    previous_transition,
                    candidate_states,
                )
                previous_transition = None

            selected_server, reward, selected_state = (
                place_vm_with_q_learning(
                    vm,
                    servers,
                    racks,
                    scheduler,
                    assignments,
                    explore=True,
                )
            )

            total_reward += reward

            if selected_server is None:
                rejected_attempts += 1
                continue

            placed_vm_ids.add(vm.vm_id)

            previous_transition = (
                selected_state,
                selected_server.server_id,
                reward,
            )

        for vm_id, server in assignments.items():
            vm = vms_by_id[vm_id]
            # Refresh the VM's CPU demand after each new observation.
            # The server holds the same VM object.
            vm.cpu_utilization = last_cpu_readings.get(
                vm_id,
                vm.cpu_utilization,
            )

        for server in servers:
            temperature_readings.append(server.temperature_c)

            if server.temperature_c >= infra_config.hotspot_threshold_c:
                hotspot_readings += 1

        # Advance thermal conditions only between snapshots.
        if index < len(timestamps) - 1:
            next_timestamp = timestamps[index + 1]
            elapsed_minutes = (next_timestamp - timestamp) / 60.0

            advance_thermal_model(
                racks,
                time_step_minutes=elapsed_minutes,
                config=infra_config,
            )

    update_previous_transition(
        scheduler,
        previous_transition,
        {},
        terminal=True,
    )

    total_vms = len(vm_templates)

    return {
        "episode": episode_number,
        "placed_vms": len(placed_vm_ids),
        "rejected_attempts": rejected_attempts,
        "placement_rate_percent": (
            len(placed_vm_ids) / total_vms * 100
            if total_vms else 0.0
        ),
        "total_reward": total_reward,
        "average_temperature_c": (
            sum(temperature_readings) / len(temperature_readings)
            if temperature_readings else 0.0
        ),
        "maximum_temperature_c": (
            max(temperature_readings)
            if temperature_readings else 0.0
        ),
        "hotspot_readings": hotspot_readings,
    }

def distribute_servers(server_count, rack_count):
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
        raise ValueError("There must be at least one server per rack.")

    base, remainder = divmod(server_count, rack_count)

    return tuple(
        base + (1 if index < remainder else 0)
        for index in range(rack_count)
    )

def parse_arguments(argv=None):
    """Parse configurable Azure time-series training parameters."""

    parser = argparse.ArgumentParser(
        description="Train thermal-aware Q-Learning using Azure CPU time-series data."
    )

    # Azure workload
    parser.add_argument("--vms", type=int, default=VM_LIMIT)
    parser.add_argument("--start-timestamp", type=int, default=START_TIMESTAMP)
    parser.add_argument("--end-timestamp", type=int, default=END_TIMESTAMP)

        # Infrastructure
    parser.add_argument("--servers", type=int, default=10)
    parser.add_argument("--racks", type=int, default=2)
    parser.add_argument("--server-vcpus", type=int, default=32)
    parser.add_argument("--server-memory", type=float, default=128.0)

    # Thermal configuration
    parser.add_argument("--ambient-temperatures", type=float, nargs="+", default=None)
    parser.add_argument("--inlet-temperatures", type=float, nargs="+", default=None)
    parser.add_argument("--warm-threshold", type=float, default=28.0)
    parser.add_argument("--hot-threshold", type=float, default=32.0)
    parser.add_argument("--hotspot-threshold", type=float, default=35.0)
    parser.add_argument("--server-heat-gain", type=float, default=0.12)
    parser.add_argument("--server-cooling-rate", type=float, default=0.08)
    parser.add_argument("--rack-heat-gain", type=float, default=0.02)
    parser.add_argument("--rack-cooling-rate", type=float, default=0.08)
    parser.add_argument("--thermal-step-minutes", type=float, default=5.0)

    # Q-Learning
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--discount-factor", type=float, default=0.90)
    parser.add_argument("--epsilon", type=float, default=INITIAL_EPSILON)
    parser.add_argument("--min-epsilon", type=float, default=MIN_EPSILON)
    parser.add_argument("--epsilon-decay", type=float, default=EPSILON_DECAY)
    parser.add_argument("--seed", type=int, default=42)

    # Output
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    return parser.parse_args(argv)



def main(
    max_vms=VM_LIMIT,
    start_timestamp=START_TIMESTAMP,
    end_timestamp=END_TIMESTAMP,
    episodes=EPISODES,
    learning_rate=0.15,
    discount_factor=0.90,
    initial_epsilon=INITIAL_EPSILON,
    min_epsilon=MIN_EPSILON,
    epsilon_decay=EPSILON_DECAY,
    seed=42,
    infrastructure_config=None,
    output_dir=OUTPUT_DIR,
):
    infra_config = infrastructure_config or INFRASTRUCTURE_CONFIG
    output_dir = Path(output_dir)

    if isinstance(max_vms, bool) or not isinstance(max_vms, int) or max_vms <= 0:
        raise ValueError("max_vms must be a positive integer.")

    for name, value in (
        ("start_timestamp", start_timestamp),
        ("end_timestamp", end_timestamp),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    if start_timestamp < 0:
        raise ValueError("start_timestamp cannot be negative.")

    if end_timestamp <= start_timestamp:
        raise ValueError("end_timestamp must be greater than start_timestamp.")

    if (end_timestamp - start_timestamp) % 300 != 0:
        raise ValueError("Timestamp range must align with 300-second snapshots.")

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    for name, value in (
        ("learning_rate", learning_rate),
        ("discount_factor", discount_factor),
        ("initial_epsilon", initial_epsilon),
        ("min_epsilon", min_epsilon),
        ("epsilon_decay", epsilon_decay),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be a finite number between 0 and 1.")

    if learning_rate == 0:
        raise ValueError("learning_rate must be greater than zero.")

    if min_epsilon > initial_epsilon:
        raise ValueError("min_epsilon cannot exceed initial_epsilon.")

    output_dir.mkdir(parents=True, exist_ok=True)

    data, vm_templates, timestamps = load_timeseries_workload(
        max_vms=max_vms,
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
    )

    config = QLearningConfig(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=initial_epsilon,
        warm_temperature_c=infra_config.warm_threshold_c,
        hot_temperature_c=infra_config.hot_threshold_c,
        hotspot_temperature_c=infra_config.hotspot_threshold_c,
    )

    scheduler = QLearningScheduler(config, seed=seed)
    history = []

    print("\nStarting chronological Q-Learning training...")

    for episode in range(1, episodes + 1):

        result = train_timeseries_episode(
            scheduler,
            data,
            vm_templates,
            timestamps,
            episode,
            infrastructure_config=infra_config,
        )

        history.append(result)

        print(
            f"Episode {episode}/{episodes} | "
            f"Placed: {result['placed_vms']}/{len(vm_templates)} | "
            f"Placement: {result['placement_rate_percent']:.2f}% | "
            f"Reward: {result['total_reward']:.2f} | "
            f"Max temperature: "
            f"{result['maximum_temperature_c']:.2f} C"
        )

        scheduler.config.epsilon = max(
            min_epsilon,
            scheduler.config.epsilon * epsilon_decay,
        )

    # Save the new temporal Q-table separately.
    q_table_data = {
        str(state): values
        for state, values in scheduler.q_table.items()
    }

    q_table_file = output_dir / Q_TABLE_FILE.name
    history_file = output_dir / HISTORY_FILE.name

    with open(q_table_file, "w", encoding="utf-8") as file:
        json.dump(q_table_data, file, indent=4)

    pd.DataFrame(history).to_csv(history_file, index=False)

    print("\n=== Temporal training completed ===")
    print(f"Q-table saved: {q_table_file}")
    print(f"Training history saved: {history_file}")

    return history

def build_cli_configs(args):
    """Build workload and infrastructure settings from CLI arguments."""

    servers_per_rack = distribute_servers(args.servers, args.racks)

    default_ambient = (24.0, 30.0)
    default_inlet = (25.0, 32.0)

    ambient_temperatures = (
        tuple(args.ambient_temperatures)
        if args.ambient_temperatures is not None
        else tuple(
            default_ambient[index] if index < 2 else 25.0
            for index in range(args.racks)
        )
    )

    inlet_temperatures = (
        tuple(args.inlet_temperatures)
        if args.inlet_temperatures is not None
        else tuple(
            default_inlet[index] if index < 2 else 25.0
            for index in range(args.racks)
        )
    )

    if len(ambient_temperatures) != args.racks:
        raise ValueError(
            "Provide exactly one ambient temperature per rack."
        )

    if len(inlet_temperatures) != args.racks:
        raise ValueError(
            "Provide exactly one inlet temperature per rack."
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
        thermal_step_minutes=args.thermal_step_minutes,
        rack_ambient_temperatures_c=ambient_temperatures,
        rack_inlet_temperatures_c=inlet_temperatures,
    )

def main_from_cli():
    """Run temporal Q-learning training using command-line arguments."""

    args = parse_arguments()
    infrastructure_config = build_cli_configs(args)

    main(
        max_vms=args.vms,
        start_timestamp=args.start_timestamp,
        end_timestamp=args.end_timestamp,
        episodes=args.episodes,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        initial_epsilon=args.epsilon,
        min_epsilon=args.min_epsilon,
        epsilon_decay=args.epsilon_decay,
        seed=args.seed,
        output_dir=args.output_dir,
        infrastructure_config=infrastructure_config,
    )

if __name__ == "__main__":
    main_from_cli()
