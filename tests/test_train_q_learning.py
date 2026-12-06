
import pytest

from src.train_q_learning import (
    build_cli_configs,
    distribute_servers,
    evaluate_scheduler,
    parse_arguments,
    train_episode,
)


def test_cli_defaults_preserve_original_training_settings():
    args = parse_arguments([])

    assert args.vms == 100
    assert args.episodes == 20
    assert args.seed == 42
    assert args.servers == 10
    assert args.racks == 2
    assert args.thermal_step == 5.0
    assert args.learning_rate == 0.15
    assert args.discount_factor == 0.90
    assert args.epsilon == 0.20
    assert args.min_epsilon == 0.05
    assert args.epsilon_decay == 0.95
    assert args.consolidation_weight == 0.0


def test_distribute_servers_balances_server_counts():
    assert distribute_servers(10, 2) == (5, 5)
    assert distribute_servers(7, 3) == (3, 2, 2)
    assert distribute_servers(8, 3) == (3, 3, 2)


@pytest.mark.parametrize(
    "server_count,rack_count",
    [
        (0, 2),
        (2, 1),
        (2, 3),
        (-1, 2),
        (True, 2),
        (4, True),
    ],
)
def test_distribute_servers_rejects_invalid_counts(
    server_count,
    rack_count,
):
    with pytest.raises(ValueError):
        distribute_servers(server_count, rack_count)


def test_build_cli_configs_preserves_custom_infrastructure():
    args = parse_arguments([
        "--vms", "250",
        "--episodes", "40",
        "--seed", "2026",
        "--servers", "12",
        "--racks", "3",
        "--server-vcpus", "16",
        "--server-memory", "64",
        "--ambient-temperature", "24",
        "--inlet-temperature", "27",
        "--warm-threshold", "29",
        "--hot-threshold", "33",
        "--hotspot-threshold", "36",
        "--thermal-step", "10",
    ])

    infrastructure = build_cli_configs(args)

    assert infrastructure.servers_per_rack == (4, 4, 4)
    assert infrastructure.server_vcpus == 16
    assert infrastructure.server_memory_gb == 64.0
    assert infrastructure.rack_ambient_temperatures_c == (24.0,) * 3
    assert infrastructure.rack_inlet_temperatures_c == (27.0,) * 3
    assert infrastructure.warm_threshold_c == 29.0
    assert infrastructure.hot_threshold_c == 33.0
    assert infrastructure.hotspot_threshold_c == 36.0
    assert infrastructure.thermal_step_minutes == 10.0



def test_cli_accepts_custom_consolidation_weight():
    args = parse_arguments(["--consolidation-weight", "2.5"])

    assert args.consolidation_weight == 2.5


def test_consolidation_penalty_is_applied_once_per_activated_server(
    monkeypatch,
):
    import random

    from src.infrastructure import InfrastructureConfig
    from src.models import VM
    from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
    from src.train_q_learning import train_episode

    infrastructure = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=8,
        server_memory_gb=16.0,
    )

    workload = [
        VM(
            vm_id="vm-1",
            vcpus=1,
            memory_gb=1.0,
            cpu_utilization=10.0,
        ),
        VM(
            vm_id="vm-2",
            vcpus=1,
            memory_gb=1.0,
            cpu_utilization=10.0,
        ),
    ]

    def run_episode(consolidation_weight):
        scheduler = QLearningScheduler(
            config=QLearningConfig(
                epsilon=0.0,
                consolidation_weight=consolidation_weight,
            ),
            seed=42,
        )

        # Always select the first feasible server so both VMs use
        # the same server and only one activation occurs.
        monkeypatch.setattr(
            scheduler,
            "choose_server",
            lambda vm, servers, explore=True, racks=None: next(
                server for server in servers if server.can_host(vm)
            ),
        )

        return train_episode(
            scheduler,
            workload,
            random.Random(42),
            infrastructure_config=infrastructure,
        )

    baseline = run_episode(0.0)
    penalized = run_episode(2.5)

    assert baseline["placed"] == 2
    assert penalized["placed"] == 2
    assert baseline["rejected"] == 0
    assert penalized["rejected"] == 0
    assert baseline["total_reward"] - penalized["total_reward"] == pytest.approx(
        2.5
    )

def test_train_episode_rejects_empty_vm_list():
    from src.q_learning_scheduler import QLearningScheduler

    scheduler = QLearningScheduler()

    with pytest.raises(
        ValueError,
        match="At least one VM is required.",
    ):
        train_episode(
            scheduler,
            [],
            __import__("random").Random(42),
        )


def test_evaluate_scheduler_rejects_empty_vm_list():
    from src.q_learning_scheduler import QLearningScheduler

    scheduler = QLearningScheduler()

    with pytest.raises(
        ValueError,
        match="At least one VM is required.",
    ):
        evaluate_scheduler(
            scheduler,
            [],
        )