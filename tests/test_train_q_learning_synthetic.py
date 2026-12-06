
import src.train_q_learning_synthetic as trainer

from src.infrastructure import InfrastructureConfig
from src.models import VM
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler


def small_infrastructure():
    return InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=2,
        server_memory_gb=4.0,
        rack_ambient_temperatures_c=(24.0, 30.0),
        rack_inlet_temperatures_c=(25.0, 32.0),
    )


def small_workload():
    return [
        VM(
            vm_id=f"test-vm-{index}",
            vcpus=2,
            memory_gb=1.0,
            cpu_utilization=50.0,
        )
        for index in range(3)
    ]


def test_every_vm_attempt_advances_thermal_model(monkeypatch):
    monkeypatch.setattr(
        trainer,
        "INFRASTRUCTURE_CONFIG",
        small_infrastructure(),
    )

    advance_calls = []

    def fake_advance(racks, time_step_minutes, config):
        advance_calls.append(time_step_minutes)

    monkeypatch.setattr(
        trainer,
        "advance_thermal_model",
        fake_advance,
    )

    scheduler = QLearningScheduler(
        QLearningConfig(epsilon=0.0),
        seed=42,
    )

    result = trainer.train_episode(
        scheduler,
        small_workload(),
        episode_number=1,
    )

    assert len(advance_calls) == 3
    assert result["placed_vms"] == 2
    assert result["rejected_vms"] == 1


def test_each_episode_creates_fresh_infrastructure(monkeypatch):
    monkeypatch.setattr(
        trainer,
        "INFRASTRUCTURE_CONFIG",
        small_infrastructure(),
    )

    created_racks = []
    original_build_racks = trainer.build_racks

    def tracking_build_racks(config):
        racks = original_build_racks(config)
        created_racks.append(racks)
        return racks

    monkeypatch.setattr(
        trainer,
        "build_racks",
        tracking_build_racks,
    )

    monkeypatch.setattr(
        trainer,
        "advance_thermal_model",
        lambda *args, **kwargs: None,
    )

    scheduler = QLearningScheduler(
        QLearningConfig(epsilon=0.0),
        seed=42,
    )

    workload = small_workload()

    trainer.train_episode(scheduler, workload, episode_number=1)
    trainer.train_episode(scheduler, workload, episode_number=2)

    assert len(created_racks) == 2
    assert created_racks[0] is not created_racks[1]
    assert created_racks[0][0] is not created_racks[1][0]


def test_training_updates_q_table(monkeypatch):
    monkeypatch.setattr(
        trainer,
        "INFRASTRUCTURE_CONFIG",
        small_infrastructure(),
    )

    monkeypatch.setattr(
        trainer,
        "advance_thermal_model",
        lambda *args, **kwargs: None,
    )

    scheduler = QLearningScheduler(
        QLearningConfig(epsilon=0.0),
        seed=42,
    )

    trainer.train_episode(
        scheduler,
        small_workload(),
        episode_number=1,
    )

    assert len(scheduler.q_table) > 0

def test_episode_uses_explicit_infrastructure_configuration(monkeypatch):
    custom_config = InfrastructureConfig(
        servers_per_rack=(2, 3, 4),
        server_vcpus=16,
        server_memory_gb=64.0,
        rack_ambient_temperatures_c=(22.0, 25.0, 28.0),
        rack_inlet_temperatures_c=(23.0, 26.0, 29.0),
    )

    monkeypatch.setattr(
        trainer,
        "advance_thermal_model",
        lambda *args, **kwargs: None,
    )

    scheduler = QLearningScheduler(
        QLearningConfig(epsilon=0.0),
        seed=42,
    )

    result = trainer.train_episode(
        scheduler,
        small_workload(),
        episode_number=1,
        infrastructure_config=custom_config,
    )

    assert result["placed_vms"] == 3

def test_main_uses_custom_experiment_configuration(
    monkeypatch,
    tmp_path,
):
    custom_workload_config = trainer.SyntheticWorkloadConfig(
        vm_count=3,
        min_vcpus=1,
        max_vcpus=2,
        min_memory_gb=1.0,
        max_memory_gb=2.0,
        min_cpu_utilization=20.0,
        max_cpu_utilization=40.0,
        profile="custom",
        seed=123,
    )

    custom_infrastructure = small_infrastructure()

    trainer.main(
        workload_config=custom_workload_config,
        infrastructure_config=custom_infrastructure,
        episodes=2,
        learning_rate=0.10,
        discount_factor=0.80,
        initial_epsilon=0.15,
        min_epsilon=0.05,
        epsilon_decay=0.90,
        output_dir=tmp_path,
    )

    assert (
        tmp_path / "q_learning_synthetic_table.json"
    ).exists()

    assert (
        tmp_path / "q_learning_synthetic_history.csv"
    ).exists()

    history = trainer.pd.read_csv(
        tmp_path / "q_learning_synthetic_history.csv"
    )

    assert len(history) == 2
    assert history["total_vms"].tolist() == [3, 3]


import pytest


@pytest.mark.parametrize(
    "episodes",
    [0, -1, 1.5, True],
)
def test_main_rejects_invalid_episode_count(episodes, tmp_path):
    with pytest.raises(ValueError):
        trainer.main(
            episodes=episodes,
            output_dir=tmp_path,
        )


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("learning_rate", 0),
        ("learning_rate", float("nan")),
        ("discount_factor", 1.5),
        ("initial_epsilon", -0.1),
        ("min_epsilon", 0.3),
        ("epsilon_decay", float("inf")),
    ],
)
def test_main_rejects_invalid_learning_parameters(
    parameter,
    value,
    tmp_path,
):
    with pytest.raises(ValueError):
        trainer.main(
            episodes=1,
            output_dir=tmp_path,
            **{parameter: value},
        )


def test_parse_arguments_uses_default_values(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train_q_learning_synthetic"])

    args = trainer.parse_arguments([])

    assert args.vms == 250
    assert args.servers == 64
    assert args.racks == 2
    assert args.episodes == 50
    assert args.seed == 42


def test_parse_arguments_accepts_custom_values(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_q_learning_synthetic",
            "--vms", "300",
            "--servers", "75",
            "--racks", "3",
            "--episodes", "10",
            "--learning-rate", "0.12",
            "--discount-factor", "0.85",
            "--epsilon", "0.25",
            "--min-epsilon", "0.03",
            "--epsilon-decay", "0.90",
            "--seed", "123",
            "--output-dir", str(tmp_path),
        ],
    )

    args = trainer.parse_arguments()

    assert args.vms == 300
    assert args.servers == 75
    assert args.racks == 3
    assert args.episodes == 10
    assert args.learning_rate == 0.12
    assert args.discount_factor == 0.85
    assert args.epsilon == 0.25
    assert args.min_epsilon == 0.03
    assert args.epsilon_decay == 0.90
    assert args.seed == 123
    assert args.output_dir == tmp_path

@pytest.mark.parametrize(
    "server_count,rack_count,expected",
    [
        (64, 2, (32, 32)),
        (75, 3, (25, 25, 25)),
        (70, 3, (24, 23, 23)),
        (11, 4, (3, 3, 3, 2)),
    ],
)
def test_distribute_servers(server_count, rack_count, expected):
    result = trainer.distribute_servers(server_count, rack_count)

    assert result == expected
    assert sum(result) == server_count
    assert len(result) == rack_count
    assert all(count > 0 for count in result)


@pytest.mark.parametrize(
    "server_count,rack_count",
    [
        (0, 2),
        (-1, 2),
        (1, 2),
        (4, 1),
        (4, 0),
        (True, 2),
        (4, False),
    ],
)
def test_distribute_servers_rejects_invalid_values(
    server_count,
    rack_count,
):
    with pytest.raises(ValueError):
        trainer.distribute_servers(server_count, rack_count)

def test_build_cli_configs_preserves_default_experiment():
    args = trainer.parse_arguments([])

    workload_config, infrastructure_config = (
        trainer.build_cli_configs(args)
    )

    assert workload_config == trainer.TRAINING_WORKLOAD_CONFIG
    assert infrastructure_config.servers_per_rack == (32, 32)
    assert infrastructure_config.server_vcpus == 32
    assert infrastructure_config.server_memory_gb == 128.0
    assert infrastructure_config.rack_ambient_temperatures_c == (
        24.0, 30.0
    )
    assert infrastructure_config.rack_inlet_temperatures_c == (
        25.0, 32.0
    )


def test_build_cli_configs_supports_custom_workload_and_infrastructure(
    monkeypatch,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "train_q_learning_synthetic",
            "--vms", "275",
            "--min-vcpus", "3",
            "--max-vcpus", "15",
            "--min-memory-gb", "5.5",
            "--max-memory-gb", "55.5",
            "--min-cpu-utilization", "33",
            "--max-cpu-utilization", "77",
            "--profile", "custom",
            "--seed", "2026",
            "--servers", "70",
            "--racks", "3",
            "--server-vcpus", "48",
            "--server-memory", "192",
        ],
    )

    args = trainer.parse_arguments()
    workload_config, infrastructure_config = (
        trainer.build_cli_configs(args)
    )

    assert workload_config.vm_count == 275
    assert workload_config.min_vcpus == 3
    assert workload_config.max_vcpus == 15
    assert workload_config.min_memory_gb == 5.5
    assert workload_config.max_memory_gb == 55.5
    assert workload_config.min_cpu_utilization == 33
    assert workload_config.max_cpu_utilization == 77
    assert workload_config.seed == 2026

    assert infrastructure_config.servers_per_rack == (24, 23, 23)
    assert infrastructure_config.server_count == 70
    assert infrastructure_config.rack_count == 3
    assert infrastructure_config.server_vcpus == 48
    assert infrastructure_config.server_memory_gb == 192
    assert infrastructure_config.rack_ambient_temperatures_c == (
        24.0, 30.0, 25.0
    )
    assert infrastructure_config.rack_inlet_temperatures_c == (
        25.0, 32.0, 25.0
    )
