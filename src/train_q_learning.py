
"""Train and evaluate the ThermoPlace Q-Learning scheduler."""

import argparse
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.azure_adapter import load_azure_workload, row_to_vm
from src.models import Rack, Server, VM
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.infrastructure import (
    InfrastructureConfig,
    build_racks as build_infrastructure_racks,
    flatten_servers,
    advance_thermal_model,
)


# Project paths
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

Q_TABLE_FILE = OUTPUT_DIR / "q_learning_table.json"
HISTORY_FILE = OUTPUT_DIR / "q_learning_training_history.csv"

# Original Azure training defaults
MAX_VMS = 100
INFRASTRUCTURE_CONFIG = InfrastructureConfig()

EPISODES = 20
INITIAL_EPSILON = 0.20
MIN_EPSILON = 0.05
EPSILON_DECAY = 0.95

SEED = 42


def distribute_servers(server_count, rack_count):
    """Distribute servers evenly across at least two racks."""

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
    """Parse configurable Azure Q-Learning training parameters."""

    parser = argparse.ArgumentParser(
        description="Train the thermal-aware Q-Learning VM scheduler."
    )

    parser.add_argument("--vms", type=int, default=MAX_VMS)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)

    parser.add_argument("--servers", type=int, default=10)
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

    parser.add_argument("--learning-rate", type=float, default=0.15)
    parser.add_argument("--discount-factor", type=float, default=0.90)
    parser.add_argument("--epsilon", type=float, default=INITIAL_EPSILON)
    parser.add_argument("--min-epsilon", type=float, default=MIN_EPSILON)
    parser.add_argument("--epsilon-decay", type=float, default=EPSILON_DECAY)

    parser.add_argument("--temperature-weight", type=float, default=0.50)
    parser.add_argument("--utilization-weight", type=float, default=0.30)
    parser.add_argument("--balance-weight", type=float, default=0.20)
    parser.add_argument("--fragmentation-weight", type=float, default=0.20)
    parser.add_argument("--consolidation-weight", type=float, default=0.0)

    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    return parser.parse_args(argv)


def build_cli_configs(args):
    """Build infrastructure configuration from CLI arguments."""

    servers_per_rack = distribute_servers(args.servers, args.racks)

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


def validate_training_parameters(
    vms,
    episodes,
    seed,
    learning_rate,
    discount_factor,
    initial_epsilon,
    min_epsilon,
    epsilon_decay,
):
    """Validate Azure workload and training parameters."""

    for name, value in (
        ("vms", vms),
        ("episodes", episodes),
        ("seed", seed),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    if vms <= 0:
        raise ValueError("vms must be positive.")

    if episodes <= 0:
        raise ValueError("episodes must be positive.")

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
        raise ValueError("min_epsilon cannot exceed initial_epsilon.")




def load_initial_vms(max_vms=MAX_VMS, infrastructure_config=None):
    """Load one initial VM record per distinct Azure VM."""

    infrastructure_config = (
        infrastructure_config
        if infrastructure_config is not None
        else INFRASTRUCTURE_CONFIG
    )

    if isinstance(max_vms, bool) or not isinstance(max_vms, int) or max_vms <= 0:
        raise ValueError("max_vms must be a positive integer.")

    data, overflow = load_azure_workload(max_vms=max_vms)

    if data.empty:
        raise ValueError("No supported Azure workload records were loaded.")

    data = data.sort_values(["timestamp", "vm id"])

    first_rows = (
        data.drop_duplicates("vm id", keep="first")
        .sort_values("vm id")
    )

    vms = [
        row_to_vm(row)
        for _, row in first_rows.iterrows()
    ]

    print("=== Training workload ===")
    print(f"VMs selected: {len(vms)}")
    print(f"Overflow rows excluded: {len(overflow)}")
    print(f"Servers per episode: {infrastructure_config.server_count}")

    return vms



def train_episode(
    scheduler: QLearningScheduler,
    original_vms: list[VM],
    episode_rng: random.Random,
    infrastructure_config: InfrastructureConfig | None = None,
) -> dict:
    """Run one episode using fresh VMs and fresh servers."""

    if not original_vms:
        raise ValueError("At least one VM is required.")

    infrastructure_config = (
        infrastructure_config
        if infrastructure_config is not None
        else INFRASTRUCTURE_CONFIG
    )

    vms = [
        VM(
            vm_id=vm.vm_id,
            vcpus=vm.vcpus,
            memory_gb=vm.memory_gb,
            cpu_utilization=vm.cpu_utilization,
            created_at=vm.created_at,
            deleted_at=vm.deleted_at,
        )
        for vm in original_vms
    ]

    episode_rng.shuffle(vms)
    racks = build_infrastructure_racks(infrastructure_config)
    servers = flatten_servers(racks)
    placed_count = 0
    rejected_count = 0
    total_reward = 0.0

    previous_state = None
    previous_action = None
    previous_reward = None

    for vm in vms:
        # Find feasible servers and calculate each candidate's state.
        feasible_servers = [
            server for server in servers if server.can_host(vm)
        ]

        candidate_states = {
            server.server_id: scheduler.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )
            for server in feasible_servers
        }

        # Complete the previous transition using candidate-specific
        # states for the available next actions.
        if previous_state is not None:
            scheduler.update(
                state=previous_state,
                action=previous_action,
                reward=previous_reward,
                next_state=None,
                next_state_actions=candidate_states,
            )

        if feasible_servers:
            selected_server = scheduler.choose_server(
                vm,
                servers,
                explore=True,
                racks=racks,
            )

            selected_server_was_unused = (
                selected_server is not None and not selected_server.vms
            )

            if selected_server is not None and selected_server.place_vm(vm):
                placed_count += 1


                # Reward the placement using updated temperature.
                selected_rack = next(
                    rack for rack in racks
                    if rack.rack_id == selected_server.rack_id
                )

                current_reward = 1.0 + scheduler.reward(
                    selected_server,
                    selected_rack,
                )

                # Penalize activating an additional server.
                if selected_server_was_unused:
                    current_reward -= scheduler.config.consolidation_weight
                current_action = selected_server.server_id
                current_state = candidate_states[
                    selected_server.server_id
                ]
            else:
                rejected_count += 1
                current_reward = -1.0
                current_action = None

            # Advance the thermal model after a rejected placement.
            advance_thermal_model(
                racks,
                time_step_minutes=infrastructure_config.thermal_step_minutes,
                config=infrastructure_config,
            )
        else:
            rejected_count += 1
            current_reward = -1.0
            current_action = None

            # A rejected scheduling decision also advances time.
            advance_thermal_model(
                racks,
                time_step_minutes=infrastructure_config.thermal_step_minutes,
                config=infrastructure_config,
            )

        total_reward += current_reward

        # Only successful placements create state-action pairs.
        if current_action is not None:
            previous_state = current_state
            previous_action = current_action
            previous_reward = current_reward
        else:
            previous_state = None
            previous_action = None
            previous_reward = None


    # Complete the final successful placement as a terminal transition.
    if previous_state is not None:
        scheduler.update(
            state=previous_state,
            action=previous_action,
            reward=previous_reward,
            next_state=None,
            terminal=True,
        )

    # Always return episode results, even if the final VM was rejected.
    return {
        "placed": placed_count,
        "rejected": rejected_count,
        "success_percent": 100.0 * placed_count / len(vms),
        "total_reward": total_reward,
        "average_temperature_c": sum(
            server.temperature_c for server in servers
        ) / len(servers),
        "maximum_temperature_c": max(
            server.temperature_c for server in servers
        ),
        "hotspot_server_count": sum(
            server.temperature_c >= infrastructure_config.hotspot_threshold_c
            for server in servers
        ),
    }


def evaluate_scheduler(
    scheduler: QLearningScheduler,
    original_vms: list[VM],
    infrastructure_config: InfrastructureConfig | None = None,
) -> dict:
    """Evaluate the learned policy without exploration."""

    if not original_vms:
        raise ValueError("At least one VM is required.")

    infrastructure_config = (
        infrastructure_config
        if infrastructure_config is not None
        else INFRASTRUCTURE_CONFIG
    )

    racks = build_infrastructure_racks(infrastructure_config)
    servers = flatten_servers(racks)

    placed_count = 0
    rejected_count = 0

    for original_vm in original_vms:
        # Use fresh VM objects for evaluation.
        vm = VM(
            vm_id=original_vm.vm_id,
            vcpus=original_vm.vcpus,
            memory_gb=original_vm.memory_gb,
            cpu_utilization=original_vm.cpu_utilization,
            created_at=original_vm.created_at,
            deleted_at=original_vm.deleted_at,
        )

        selected_server = scheduler.choose_server(
            vm,
            servers,
            explore=False,
            racks=racks,
        )

        if selected_server is not None and selected_server.place_vm(vm):
            placed_count += 1
        else:
            rejected_count += 1

        # Advance the rack and server thermal models.
        advance_thermal_model(
            racks,
            time_step_minutes=infrastructure_config.thermal_step_minutes,
            config=infrastructure_config,
        )

    return {
        "placed": placed_count,
        "rejected": rejected_count,
        "success_percent": 100.0 * placed_count / len(original_vms),
        "average_temperature_c": sum(
            server.temperature_c for server in servers
        ) / len(servers),
        "max_cpu_utilization_percent": max(
            server.cpu_utilization for server in servers
        ),
    }


def main(
    max_vms=MAX_VMS,
    episodes=EPISODES,
    seed=SEED,
    infrastructure_config=None,
    learning_rate=0.15,
    discount_factor=0.90,
    initial_epsilon=INITIAL_EPSILON,
    min_epsilon=MIN_EPSILON,
    epsilon_decay=EPSILON_DECAY,
    temperature_weight=0.50,
    utilization_weight=0.30,
    balance_weight=0.20,
    fragmentation_weight=0.20,
    consolidation_weight=0.0,
    output_dir=OUTPUT_DIR,
) -> None:
    """Train, save, and evaluate the Azure Q-Learning scheduler."""

    validate_training_parameters(
        vms=max_vms,
        episodes=episodes,
        seed=seed,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        initial_epsilon=initial_epsilon,
        min_epsilon=min_epsilon,
        epsilon_decay=epsilon_decay,
    )

    infrastructure_config = (
        infrastructure_config
        if infrastructure_config is not None
        else INFRASTRUCTURE_CONFIG
    )

    config = QLearningConfig(
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=initial_epsilon,
        temperature_weight=temperature_weight,
        utilization_weight=utilization_weight,
        balance_weight=balance_weight,
        fragmentation_weight=fragmentation_weight,
        consolidation_weight=consolidation_weight,
        warm_temperature_c=infrastructure_config.warm_threshold_c,
        hot_temperature_c=infrastructure_config.hot_threshold_c,
        hotspot_temperature_c=infrastructure_config.hotspot_threshold_c,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q_table_file = output_dir / "q_learning_table.json"
    history_file = output_dir / "q_learning_training_history.csv"

    original_vms = load_initial_vms(
        max_vms=max_vms,
        infrastructure_config=infrastructure_config,
    )


    scheduler = QLearningScheduler(config=config, seed=seed)
    episode_rng = random.Random(seed)
    history = []

    print("\n=== Q-Learning training ===")
    print(f"Training VMs: {len(original_vms)}")
    print(f"Episodes: {episodes}")
    print(f"Random seed: {seed}")
    print(f"Servers: {infrastructure_config.server_count}")
    print(f"Racks: {infrastructure_config.rack_count}")

    for episode in range(1, episodes + 1):
        result = train_episode(
            scheduler,
            original_vms,
            episode_rng,
            infrastructure_config=infrastructure_config,
        )

        history.append({
            "episode": episode,
            "epsilon": scheduler.config.epsilon,
            **result,
        })

        print(
            f"Episode {episode:02d}/{episodes} | "
            f"Placed: {result['placed']} | "
            f"Rejected: {result['rejected']} | "
            f"Success: {result['success_percent']:.2f}% | "
            f"Reward: {result['total_reward']:.3f} | "
            f"Avg Temp: {result['average_temperature_c']:.2f} C | "
            f"Max Temp: {result['maximum_temperature_c']:.2f} C | "
            f"Hotspots: {result['hotspot_server_count']}"
        )

        scheduler.config.epsilon = max(
            min_epsilon,
            scheduler.config.epsilon * epsilon_decay,
        )

    # Save training history.
    history_df = pd.DataFrame(history)
    history_df.to_csv(history_file, index=False)

    # Save the learned Q-table using the existing serialization format.
    serializable_q_table = {
        ",".join(map(str, state)): actions
        for state, actions in scheduler.q_table.items()
    }

    with open(q_table_file, "w", encoding="utf-8") as file:
        json.dump(serializable_q_table, file, indent=4)

    # Save the exact infrastructure and training configuration.
    metadata_file = output_dir / "q_learning_table_config.json"
    training_metadata = {
        "schema_version": 1,
        "infrastructure": asdict(infrastructure_config),
        "training": {
            "vm_count": len(original_vms),
            "episodes": episodes,
            "seed": seed,
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "initial_epsilon": initial_epsilon,
            "minimum_epsilon": min_epsilon,
            "epsilon_decay": epsilon_decay,
            "temperature_weight": temperature_weight,
            "utilization_weight": utilization_weight,
            "balance_weight": balance_weight,
            "fragmentation_weight": fragmentation_weight,
            "consolidation_weight": consolidation_weight,
        },
    }

    with metadata_file.open("w", encoding="utf-8") as file:
        json.dump(training_metadata, file, indent=4)

    # Evaluate the learned policy without exploration.
    evaluation = evaluate_scheduler(
        scheduler,
        original_vms,
        infrastructure_config=infrastructure_config,
    )

    print("\n=== Greedy evaluation ===")
    print(f"Placed VMs: {evaluation['placed']}")
    print(f"Rejected VMs: {evaluation['rejected']}")
    print(f"Placement success: {evaluation['success_percent']:.2f}%")
    print(
        "Average final modeled temperature: "
        f"{evaluation['average_temperature_c']:.2f} C"
    )
    print(
        "Maximum CPU utilization: "
        f"{evaluation['max_cpu_utilization_percent']:.2f}%"
    )

    print("\n=== Saved files ===")
    print(f"Q-table: {q_table_file}")
    print(f"Training configuration: {metadata_file}")
    print(f"Training history: {history_file}")


def main_from_cli():
    """Run training using command-line configuration."""

    args = parse_arguments()
    infrastructure_config = build_cli_configs(args)

    main(
        max_vms=args.vms,
        episodes=args.episodes,
        seed=args.seed,
        infrastructure_config=infrastructure_config,
        learning_rate=args.learning_rate,
        discount_factor=args.discount_factor,
        initial_epsilon=args.epsilon,
        min_epsilon=args.min_epsilon,
        epsilon_decay=args.epsilon_decay,
        temperature_weight=args.temperature_weight,
        utilization_weight=args.utilization_weight,
        balance_weight=args.balance_weight,
        fragmentation_weight=args.fragmentation_weight,
        consolidation_weight=args.consolidation_weight,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main_from_cli()
