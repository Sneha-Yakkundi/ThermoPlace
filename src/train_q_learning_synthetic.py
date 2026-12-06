
"""Train a Q-Learning scheduler using configurable synthetic VM workloads."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.infrastructure import (
    InfrastructureConfig,
    advance_thermal_model,
    build_racks,
    flatten_servers,
)
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.synthetic_workload import (
    SyntheticWorkloadConfig,
    generate_synthetic_workload,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

Q_TABLE_FILE = OUTPUT_DIR / "q_learning_synthetic_table.json"
HISTORY_FILE = OUTPUT_DIR / "q_learning_synthetic_history.csv"


# Experiment parameters: change these to configure the experiment.
TRAINING_WORKLOAD_CONFIG = SyntheticWorkloadConfig(
    vm_count=250,
    min_vcpus=3,
    max_vcpus=12,
    min_memory_gb=5.5,
    max_memory_gb=48.5,
    min_cpu_utilization=40.0,
    max_cpu_utilization=60.0,
    profile="custom",
    seed=42,
)

INFRASTRUCTURE_CONFIG = InfrastructureConfig(
    servers_per_rack=(32, 32),
    server_vcpus=32,
    server_memory_gb=128.0,
    rack_ambient_temperatures_c=(24.0, 30.0),
    rack_inlet_temperatures_c=(25.0, 32.0),
)

EPISODES = 50
INITIAL_EPSILON = 0.20
MIN_EPSILON = 0.05
EPSILON_DECAY = 0.95


def create_scheduler(
    workload_config=None,
    infrastructure_config=None,
    learning_rate=0.15,
    discount_factor=0.90,
    initial_epsilon=INITIAL_EPSILON,
):
    """Create a Q-Learning scheduler using supplied experiment settings."""

    workload_config = workload_config or TRAINING_WORKLOAD_CONFIG
    infrastructure_config = (
        infrastructure_config or INFRASTRUCTURE_CONFIG
    )

    config = QLearningConfig(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=initial_epsilon,
        warm_temperature_c=infrastructure_config.warm_threshold_c,
        hot_temperature_c=infrastructure_config.hot_threshold_c,
        hotspot_temperature_c=infrastructure_config.hotspot_threshold_c,
    )

    return QLearningScheduler(
        config,
        seed=workload_config.seed,
    )


def place_vm_with_q_learning(vm, servers, racks, scheduler):
    """Select a feasible server, place the VM and calculate its reward."""

    candidate_states = {}

    for server in servers:
        if server.can_host(vm):
            candidate_states[server.server_id] = scheduler.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )

    if not candidate_states:
        return None, None, -1.0

    selected_server = scheduler.choose_server(
        vm,
        servers,
        explore=True,
        racks=racks,
    )

    if selected_server is None:
        return None, None, -1.0

    selected_state = candidate_states[selected_server.server_id]

    if not selected_server.place_vm(vm):
        raise RuntimeError(
            f"Placement unexpectedly failed on {selected_server.server_id}."
        )

    rack = next(
        rack for rack in racks
        if rack.rack_id == selected_server.rack_id
    )

    reward = 1.0 + scheduler.reward(selected_server, rack)

    return selected_server, selected_state, reward


def train_episode(
    scheduler,
    workload,
    episode_number,
    infrastructure_config=None,
):
    """Train the scheduler for one complete synthetic workload episode."""

    infra_config = infrastructure_config or INFRASTRUCTURE_CONFIG

    racks = build_racks(infra_config)
    servers = flatten_servers(racks)

    total_reward = 0.0
    rejected_vms = 0
    temperature_readings = []
    hotspot_readings = 0

    previous_transition = None


    for vm in workload:

        candidate_states = {
            server.server_id: scheduler.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )
            for server in servers
            if server.can_host(vm)
        }

        if previous_transition is not None:
            previous_state, previous_action, previous_reward = (
                previous_transition
            )

            scheduler.update(
                state=previous_state,
                action=previous_action,
                reward=previous_reward,
                next_state=None,
                next_state_actions=candidate_states,
                terminal=False,
            )

            previous_transition = None

        selected_server, selected_state, reward = (
            place_vm_with_q_learning(
                vm,
                servers,
                racks,
                scheduler,
            )
        )

        total_reward += reward

        if selected_server is None:
            rejected_vms += 1
        else:
            previous_transition = (
                selected_state,
                selected_server.server_id,
                reward,
            )

        # Record temperatures for every placement attempt.
        for server in servers:
            temperature_readings.append(server.temperature_c)

            if (
                server.temperature_c
                >= infra_config.hotspot_threshold_c
            ):
                hotspot_readings += 1

        # Every VM attempt advances the same simulated time,
        # whether placement succeeds or fails.
        advance_thermal_model(
            racks,
            time_step_minutes=infra_config.thermal_step_minutes,
            config=infra_config,
        )


    # Complete the final transition.
    if previous_transition is not None:
        previous_state, previous_action, previous_reward = (
            previous_transition
        )

        scheduler.update(
            state=previous_state,
            action=previous_action,
            reward=previous_reward,
            next_state=None,
            next_state_actions={},
            terminal=True,
        )

    placed_vms = len(workload) - rejected_vms

    return {
        "episode": episode_number,
        "total_vms": len(workload),
        "placed_vms": placed_vms,
        "rejected_vms": rejected_vms,
        "placement_rate_percent": (
            placed_vms / len(workload) * 100
            if workload else 0.0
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

def validate_training_parameters(
    episodes,
    learning_rate,
    discount_factor,
    initial_epsilon,
    min_epsilon,
    epsilon_decay,
):
    """Validate synthetic training experiment parameters."""

    if isinstance(episodes, bool) or not isinstance(episodes, int):
        raise ValueError("episodes must be a positive integer.")

    if episodes <= 0:
        raise ValueError("episodes must be a positive integer.")

    probability_parameters = {
        "learning_rate": learning_rate,
        "discount_factor": discount_factor,
        "initial_epsilon": initial_epsilon,
        "min_epsilon": min_epsilon,
        "epsilon_decay": epsilon_decay,
    }

    for name, value in probability_parameters.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number.")

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero.")

    if min_epsilon > initial_epsilon:
        raise ValueError(
            "min_epsilon cannot exceed initial_epsilon."
        )

def distribute_servers(server_count, rack_count):
    """Distribute all servers across racks as evenly as possible."""

    if isinstance(server_count, bool) or not isinstance(server_count, int):
        raise ValueError("server_count must be a positive integer.")

    if isinstance(rack_count, bool) or not isinstance(rack_count, int):
        raise ValueError("rack_count must be an integer of at least two.")

    if server_count <= 0:
        raise ValueError("server_count must be positive.")

    if rack_count < 2:
        raise ValueError("At least two racks are required.")

    if server_count < rack_count:
        raise ValueError("Each rack must contain at least one server.")

    base_count, remainder = divmod(server_count, rack_count)

    return tuple(
        base_count + (1 if index < remainder else 0)
        for index in range(rack_count)
    )

def parse_arguments(argv=None):
    """Parse command-line settings for synthetic Q-Learning training."""

    parser = argparse.ArgumentParser(
        description="Train a thermal-aware Q-Learning VM scheduler."
    )

    # Workload configuration
    parser.add_argument(
        "--vms",
        type=int,
        default=TRAINING_WORKLOAD_CONFIG.vm_count,
    )
    parser.add_argument(
        "--min-vcpus",
        type=int,
        default=TRAINING_WORKLOAD_CONFIG.min_vcpus,
    )
    parser.add_argument(
        "--max-vcpus",
        type=int,
        default=TRAINING_WORKLOAD_CONFIG.max_vcpus,
    )
    parser.add_argument(
        "--min-memory-gb",
        type=float,
        default=TRAINING_WORKLOAD_CONFIG.min_memory_gb,
    )
    parser.add_argument(
        "--max-memory-gb",
        type=float,
        default=TRAINING_WORKLOAD_CONFIG.max_memory_gb,
    )
    parser.add_argument(
        "--min-cpu-utilization",
        type=float,
        default=TRAINING_WORKLOAD_CONFIG.min_cpu_utilization,
    )
    parser.add_argument(
        "--max-cpu-utilization",
        type=float,
        default=TRAINING_WORKLOAD_CONFIG.max_cpu_utilization,
    )
    parser.add_argument(
        "--profile",
        choices=["low", "medium", "high", "custom"],
        default=TRAINING_WORKLOAD_CONFIG.profile,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=TRAINING_WORKLOAD_CONFIG.seed,
    )

    # Infrastructure configuration
    parser.add_argument(
        "--servers",
        type=int,
        default=INFRASTRUCTURE_CONFIG.server_count,
    )
    parser.add_argument(
        "--racks",
        type=int,
        default=INFRASTRUCTURE_CONFIG.rack_count,
    )
    parser.add_argument(
        "--server-vcpus",
        type=int,
        default=INFRASTRUCTURE_CONFIG.server_vcpus,
    )
    parser.add_argument(
        "--server-memory",
        type=float,
        default=INFRASTRUCTURE_CONFIG.server_memory_gb,
    )

    # Q-Learning configuration
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--discount-factor", type=float, default=0.90)
    parser.add_argument("--epsilon", type=float, default=INITIAL_EPSILON)
    parser.add_argument("--min-epsilon", type=float, default=MIN_EPSILON)
    parser.add_argument("--epsilon-decay", type=float, default=EPSILON_DECAY)

    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    return parser.parse_args(argv)

def build_cli_configs(args):
    """Build workload and infrastructure configurations from CLI arguments."""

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

    # Preserve the original two-rack experimental temperatures.
    # Additional racks receive the default 25°C ambient and inlet.
    ambient_temperatures = (24.0, 30.0) + (25.0,) * (
        args.racks - 2
    )
    inlet_temperatures = (25.0, 32.0) + (25.0,) * (
        args.racks - 2
    )

    infrastructure_config = InfrastructureConfig(
        servers_per_rack=servers_per_rack,
        server_vcpus=args.server_vcpus,
        server_memory_gb=args.server_memory,
        rack_ambient_temperatures_c=ambient_temperatures,
        rack_inlet_temperatures_c=inlet_temperatures,
    )

    return workload_config, infrastructure_config

def main(
    workload_config=None,
    infrastructure_config=None,
    episodes=EPISODES,
    learning_rate=0.15,
    discount_factor=0.90,
    initial_epsilon=INITIAL_EPSILON,
    min_epsilon=MIN_EPSILON,
    epsilon_decay=EPSILON_DECAY,
    output_dir=None,
):
    """Run configurable synthetic Q-Learning training and save results."""

    validate_training_parameters(
        episodes,
        learning_rate,
        discount_factor,
        initial_epsilon,
        min_epsilon,
        epsilon_decay,
    )

    workload_config = (
        workload_config
        if workload_config is not None
        else TRAINING_WORKLOAD_CONFIG
    )

    infrastructure_config = (
        infrastructure_config
        if infrastructure_config is not None
        else INFRASTRUCTURE_CONFIG
    )

    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    q_table_file = output_dir / "q_learning_synthetic_table.json"
    history_file = output_dir / "q_learning_synthetic_history.csv"

    workload = generate_synthetic_workload(workload_config)

    scheduler = create_scheduler(
        workload_config=workload_config,
        infrastructure_config=infrastructure_config,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        initial_epsilon=initial_epsilon,
    )

    history = []

    print("\n=== Synthetic Q-Learning Training ===")
    print(f"Training VMs: {len(workload)}")
    print(f"Training episodes: {episodes}")
    print(f"Infrastructure racks: {infrastructure_config.rack_count}")
    print(f"Infrastructure servers: {infrastructure_config.server_count}")
    print(
        f"Total vCPU capacity: "
        f"{infrastructure_config.total_vcpu_capacity}"
    )
    print(
        "Total memory capacity: "
        f"{infrastructure_config.total_memory_capacity_gb:.2f} GB"
    )

    for episode in range(1, episodes + 1):

        result = train_episode(
            scheduler,
            workload,
            episode,
            infrastructure_config=infrastructure_config,
        )

        history.append(result)

        print(
            f"Episode {episode}/{episodes} | "
            f"Placed: {result['placed_vms']}/{len(workload)} | "
            f"Reward: {result['total_reward']:.2f} | "
            f"Maximum temperature: "
            f"{result['maximum_temperature_c']:.2f} C"
        )

        scheduler.config.epsilon = max(
            min_epsilon,
            scheduler.config.epsilon * epsilon_decay,
        )

    q_table_data = {
        str(state): values
        for state, values in scheduler.q_table.items()
    }

    with open(q_table_file, "w", encoding="utf-8") as file:
        json.dump(q_table_data, file, indent=4)

    pd.DataFrame(history).to_csv(history_file, index=False)

    print("\n=== Synthetic Training Completed ===")
    print(f"Q-table states: {len(scheduler.q_table)}")
    print(f"Q-table saved: {q_table_file}")
    print(f"Training history saved: {history_file}")

def main_from_cli():
    """Run synthetic training using command-line configuration."""

    args = parse_arguments()

    workload_config, infrastructure_config = build_cli_configs(args)

    main(
        workload_config=workload_config,
        infrastructure_config=infrastructure_config,
        episodes=args.episodes,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        initial_epsilon=args.epsilon,
        min_epsilon=args.min_epsilon,
        epsilon_decay=args.epsilon_decay,
        output_dir=args.output_dir,
    )

if __name__ == "__main__":
    main_from_cli()
