import pytest

import src.train_q_learning_synthetic_fragmentation as trainer


def test_parse_arguments_defaults():
    args = trainer.parse_arguments([])

    assert args.vms == 250
    assert args.min_vcpus == 3
    assert args.max_vcpus == 12
    assert args.min_memory_gb == 5.5
    assert args.max_memory_gb == 48.5
    assert args.min_cpu_utilization == 40.0
    assert args.max_cpu_utilization == 60.0
    assert args.profile == "custom"
    assert args.seed == 42
    assert args.servers == 64
    assert args.racks == 2
    assert args.episodes == 50


def test_parse_arguments_custom_values(tmp_path):
    args = trainer.parse_arguments(
        [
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
            "--episodes", "10",
            "--learning-rate", "0.12",
            "--discount-factor", "0.85",
            "--epsilon", "0.25",
            "--min-epsilon", "0.03",
            "--epsilon-decay", "0.90",
            "--output-dir", str(tmp_path),
        ]
    )

    assert args.vms == 275
    assert args.min_vcpus == 3
    assert args.max_vcpus == 15
    assert args.min_memory_gb == 5.5
    assert args.max_memory_gb == 55.5
    assert args.min_cpu_utilization == 33
    assert args.max_cpu_utilization == 77
    assert args.seed == 2026
    assert args.servers == 70
    assert args.racks == 3
    assert args.server_vcpus == 48
    assert args.server_memory == 192
    assert args.episodes == 10
    assert args.learning_rate == 0.12
    assert args.discount_factor == 0.85
    assert args.epsilon == 0.25
    assert args.min_epsilon == 0.03
    assert args.epsilon_decay == 0.90
    assert args.output_dir == tmp_path


@pytest.mark.parametrize(
    "server_count,rack_count,expected",
    [
        (64, 2, (32, 32)),
        (70, 3, (24, 23, 23)),
        (75, 3, (25, 25, 25)),
        (11, 4, (3, 3, 3, 2)),
    ],
)
def test_distribute_servers(server_count, rack_count, expected):
    assert trainer.distribute_servers(server_count, rack_count) == expected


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


def test_build_cli_configs_supports_custom_workload_and_infrastructure():
    args = trainer.parse_arguments(
        [
            "--vms", "275",
            "--min-vcpus", "3",
            "--max-vcpus", "15",
            "--min-memory-gb", "5.5",
            "--max-memory-gb", "55.5",
            "--min-cpu-utilization", "33",
            "--max-cpu-utilization", "77",
            "--seed", "2026",
            "--servers", "70",
            "--racks", "3",
            "--server-vcpus", "48",
            "--server-memory", "192",
        ]
    )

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
    assert infrastructure_config.server_vcpus == 48
    assert infrastructure_config.server_memory_gb == 192
    assert infrastructure_config.rack_ambient_temperatures_c == (
        24.0, 30.0, 25.0
    )
    assert infrastructure_config.rack_inlet_temperatures_c == (
        25.0, 32.0, 25.0
    )

@pytest.mark.parametrize(
    "episodes",
    [0, -1, 1.5, True],
)
def test_validate_training_parameters_rejects_invalid_episodes(episodes):
    with pytest.raises(ValueError):
        trainer.validate_training_parameters(
            episodes=episodes,
            learning_rate=0.15,
            discount_factor=0.90,
            initial_epsilon=0.20,
            min_epsilon=0.05,
            epsilon_decay=0.95,
        )


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("learning_rate", 0),
        ("learning_rate", float("nan")),
        ("learning_rate", float("inf")),
        ("discount_factor", -0.1),
        ("discount_factor", 1.1),
        ("initial_epsilon", float("nan")),
        ("initial_epsilon", -0.1),
        ("min_epsilon", 1.1),
        ("epsilon_decay", float("inf")),
        ("epsilon_decay", True),
    ],
)
def test_validate_training_parameters_rejects_invalid_values(
    parameter,
    value,
):
    parameters = {
        "episodes": 2,
        "learning_rate": 0.15,
        "discount_factor": 0.90,
        "initial_epsilon": 0.20,
        "min_epsilon": 0.05,
        "epsilon_decay": 0.95,
    }

    parameters[parameter] = value

    with pytest.raises(ValueError):
        trainer.validate_training_parameters(**parameters)


def test_validate_training_parameters_rejects_minimum_epsilon_above_initial():
    with pytest.raises(ValueError, match="min_epsilon"):
        trainer.validate_training_parameters(
            episodes=2,
            learning_rate=0.15,
            discount_factor=0.90,
            initial_epsilon=0.10,
            min_epsilon=0.20,
            epsilon_decay=0.95,
        )


def test_validate_training_parameters_accepts_valid_values():
    result = trainer.validate_training_parameters(
        episodes=5,
        learning_rate=0.15,
        discount_factor=0.90,
        initial_epsilon=0.20,
        min_epsilon=0.05,
        epsilon_decay=0.95,
    )

    assert result is None

def test_create_scheduler_uses_workload_seed_and_infrastructure_thresholds():
    from src.infrastructure import InfrastructureConfig
    from src.synthetic_workload import SyntheticWorkloadConfig

    workload_config = SyntheticWorkloadConfig(
        vm_count=5,
        min_vcpus=2,
        max_vcpus=6,
        min_memory_gb=3.5,
        max_memory_gb=12.5,
        min_cpu_utilization=33,
        max_cpu_utilization=77,
        profile="custom",
        seed=2026,
    )

    infrastructure_config = InfrastructureConfig(
        servers_per_rack=(2, 2),
        server_vcpus=16,
        server_memory_gb=64.0,
        warm_threshold_c=27.0,
        hot_threshold_c=33.0,
        hotspot_threshold_c=37.0,
    )

    scheduler = trainer.create_scheduler(
        workload_config=workload_config,
        infrastructure_config=infrastructure_config,
        learning_rate=0.12,
        discount_factor=0.85,
        initial_epsilon=0.25,
    )

    assert scheduler.config.learning_rate == 0.12
    assert scheduler.config.discount_factor == 0.85
    assert scheduler.config.epsilon == 0.25
    assert scheduler.config.warm_temperature_c == 27.0
    assert scheduler.config.hot_temperature_c == 33.0
    assert scheduler.config.hotspot_temperature_c == 37.0
    assert scheduler.rng.random() == trainer.create_scheduler(
        workload_config=workload_config,
        infrastructure_config=infrastructure_config,
        learning_rate=0.12,
        discount_factor=0.85,
        initial_epsilon=0.25,
    ).rng.random()

def test_train_episode_uses_custom_infrastructure_and_advances_thermal_model(
    monkeypatch,
):
    from src.infrastructure import InfrastructureConfig
    from src.models import VM

    infrastructure_config = InfrastructureConfig(
        servers_per_rack=(2, 2),
        server_vcpus=16,
        server_memory_gb=64.0,
        thermal_step_minutes=7.0,
        warm_threshold_c=27.0,
        hot_threshold_c=33.0,
        hotspot_threshold_c=37.0,
    )

    workload = [
        VM(
            vm_id=f"vm-{index}",
            vcpus=2,
            memory_gb=4.0,
            cpu_utilization=33.0,
        )
        for index in range(3)
    ]

    recorded_steps = []

    original_advance = trainer.advance_thermal_model

    def track_thermal_advance(racks, time_step_minutes, config):
        recorded_steps.append(time_step_minutes)
        assert config is infrastructure_config
        return original_advance(
            racks,
            time_step_minutes=time_step_minutes,
            config=config,
        )

    monkeypatch.setattr(
        trainer,
        "advance_thermal_model",
        track_thermal_advance,
    )

    scheduler = trainer.create_scheduler(
        infrastructure_config=infrastructure_config,
    )

    result = trainer.train_episode(
        scheduler,
        workload,
        episode_number=1,
        infrastructure_config=infrastructure_config,
    )

    assert recorded_steps == [7.0, 7.0, 7.0]
    assert result["total_vms"] == 3
    assert result["placed_vms"] + result["rejected_vms"] == 3
    assert 0.0 <= result["placement_rate_percent"] <= 100.0
    assert result["maximum_temperature_c"] >= 0.0

def test_main_saves_q_table_and_history_with_custom_configuration(
    tmp_path,
):
    from src.infrastructure import InfrastructureConfig
    from src.synthetic_workload import SyntheticWorkloadConfig

    workload_config = SyntheticWorkloadConfig(
        vm_count=8,
        min_vcpus=2,
        max_vcpus=4,
        min_memory_gb=3.5,
        max_memory_gb=8.5,
        min_cpu_utilization=33.0,
        max_cpu_utilization=77.0,
        profile="custom",
        seed=2026,
    )

    infrastructure_config = InfrastructureConfig(
        servers_per_rack=(3, 3),
        server_vcpus=16,
        server_memory_gb=64.0,
    )

    history = trainer.main(
        workload_config=workload_config,
        infrastructure_config=infrastructure_config,
        episodes=2,
        learning_rate=0.12,
        discount_factor=0.85,
        initial_epsilon=0.20,
        min_epsilon=0.05,
        epsilon_decay=0.90,
        output_dir=tmp_path,
    )

    q_table_file = (
        tmp_path / "q_learning_synthetic_fragmentation_table.json"
    )
    history_file = (
        tmp_path / "q_learning_synthetic_fragmentation_history.csv"
    )

    assert len(history) == 2
    assert [row["episode"] for row in history] == [1, 2]

    for row in history:
        assert row["total_vms"] == 8
        assert row["placed_vms"] + row["rejected_vms"] == 8

    assert q_table_file.is_file()
    assert history_file.is_file()

    import json
    import pandas as pd

    with open(q_table_file, encoding="utf-8") as file:
        q_table = json.load(file)

    saved_history = pd.read_csv(history_file)

    assert isinstance(q_table, dict)
    assert len(saved_history) == 2
    assert saved_history["episode"].tolist() == [1, 2]