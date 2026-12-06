import pytest

import src.train_q_learning_timeseries as trainer

import pandas as pd

@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_vms": 0},
        {"max_vms": -1},
        {"max_vms": True},
        {"max_vms": 10.5},
        {"start_timestamp": -300},
        {"start_timestamp": True},
        {"end_timestamp": 0},
        {"end_timestamp": 301},
    ],
)
def test_load_timeseries_workload_rejects_invalid_parameters(
    monkeypatch,
    kwargs,
):
    def unexpected_loader_call(**kwargs):
        pytest.fail("Azure loader should not be called for invalid parameters.")

    monkeypatch.setattr(
        trainer,
        "load_azure_workload",
        unexpected_loader_call,
    )

    with pytest.raises(ValueError):
        trainer.load_timeseries_workload(**kwargs)


@pytest.mark.parametrize(
    "server_count,rack_count,expected",
    [
        (10, 3, (4, 3, 3)),
        (6, 3, (2, 2, 2)),
        (5, 2, (3, 2)),
        (2, 2, (1, 1)),
    ],
)
def test_distribute_servers(server_count, rack_count, expected):
    assert trainer.distribute_servers(server_count, rack_count) == expected


@pytest.mark.parametrize(
    "server_count,rack_count",
    [
        (0, 2),
        (-1, 2),
        (True, 2),
        (2.5, 2),
        (5, 1),
        (5, True),
        (2, 3),
    ],
)
def test_distribute_servers_rejects_invalid_counts(
    server_count,
    rack_count,
):
    with pytest.raises(ValueError):
        trainer.distribute_servers(server_count, rack_count)


def test_parse_arguments_defaults():
    args = trainer.parse_arguments([])

    assert args.vms == trainer.VM_LIMIT
    assert args.start_timestamp == trainer.START_TIMESTAMP
    assert args.end_timestamp == trainer.END_TIMESTAMP
    assert args.episodes == trainer.EPISODES
    assert args.seed == 42


def test_parse_arguments_custom_values():
    args = trainer.parse_arguments(
        [
            "--vms", "25",
            "--start-timestamp", "300",
            "--end-timestamp", "900",
            "--servers", "6",
            "--racks", "3",
            "--server-vcpus", "16",
            "--server-memory", "64",
            "--episodes", "5",
            "--seed", "2026",
        ]
    )

    assert args.vms == 25
    assert args.start_timestamp == 300
    assert args.end_timestamp == 900
    assert args.servers == 6
    assert args.racks == 3
    assert args.server_vcpus == 16
    assert args.server_memory == 64
    assert args.episodes == 5
    assert args.seed == 2026

def test_build_cli_configs_uses_custom_infrastructure():
    args = trainer.parse_arguments(
        [
            "--servers", "10",
            "--racks", "3",
            "--server-vcpus", "16",
            "--server-memory", "64",
        ]
    )

    config = trainer.build_cli_configs(args)

    assert config.servers_per_rack == (4, 3, 3)
    assert config.server_vcpus == 16
    assert config.server_memory_gb == 64.0
    assert config.rack_ambient_temperatures_c == (24.0, 30.0, 25.0)
    assert config.rack_inlet_temperatures_c == (25.0, 32.0, 25.0)


def test_build_cli_configs_supports_custom_two_rack_server_count():
    args = trainer.parse_arguments(
        [
            "--servers", "8",
            "--racks", "2",
            "--server-vcpus", "64",
            "--server-memory", "256",
        ]
    )

    config = trainer.build_cli_configs(args)

    assert config.servers_per_rack == (4, 4)
    assert config.server_vcpus == 64
    assert config.server_memory_gb == 256.0


def test_create_episode_infrastructure_uses_supplied_config():
    from src.infrastructure import InfrastructureConfig

    config = InfrastructureConfig(
        servers_per_rack=(2, 1, 1),
        server_vcpus=16,
        server_memory_gb=64.0,
    )

    racks, servers = trainer.create_episode_infrastructure(config)

    assert len(racks) == 3
    assert len(servers) == 4
    assert [len(rack.servers) for rack in racks] == [2, 1, 1]
    assert all(server.total_vcpus == 16 for server in servers)
    assert all(server.total_memory_gb == 64.0 for server in servers)

def test_load_timeseries_workload_sorts_chronological_data(monkeypatch):
    data = pd.DataFrame(
        [
            {"timestamp": 300, "vm id": "vm-2", "cpu utilization": 40.0},
            {"timestamp": 0, "vm id": "vm-1", "cpu utilization": 30.0},
            {"timestamp": 600, "vm id": "vm-1", "cpu utilization": 50.0},
            {"timestamp": 300, "vm id": "vm-1", "cpu utilization": 35.0},
            {"timestamp": 0, "vm id": "vm-2", "cpu utilization": 25.0},
            {"timestamp": 600, "vm id": "vm-2", "cpu utilization": 45.0},
        ]
    )

    monkeypatch.setattr(
        trainer,
        "load_azure_workload",
        lambda max_vms: (data.copy(), []),
    )

    monkeypatch.setattr(
        trainer,
        "row_to_vm",
        lambda row: row["vm id"],
    )

    loaded_data, vm_templates, timestamps = (
        trainer.load_timeseries_workload(
            max_vms=2,
            start_timestamp=0,
            end_timestamp=600,
        )
    )

    assert timestamps == [0, 300, 600]
    assert loaded_data["timestamp"].tolist() == [0, 0, 300, 300, 600, 600]
    assert vm_templates == ["vm-1", "vm-2"]


def test_load_timeseries_workload_rejects_missing_snapshot(monkeypatch):
    data = pd.DataFrame(
        [
            {"timestamp": 0, "vm id": "vm-1", "cpu utilization": 30.0},
            {"timestamp": 600, "vm id": "vm-1", "cpu utilization": 50.0},
        ]
    )

    monkeypatch.setattr(
        trainer,
        "load_azure_workload",
        lambda max_vms: (data.copy(), []),
    )

    monkeypatch.setattr(
        trainer,
        "row_to_vm",
        lambda row: row["vm id"],
    )

    with pytest.raises(ValueError, match="Unexpected Azure timestamps"):
        trainer.load_timeseries_workload(
            max_vms=1,
            start_timestamp=0,
            end_timestamp=600,
        )

def test_train_episode_advances_thermal_model_by_actual_elapsed_time(
    monkeypatch,
):
    from src.infrastructure import InfrastructureConfig
    from src.models import VM
    from src.q_learning_scheduler import QLearningConfig, QLearningScheduler

    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=8,
        server_memory_gb=16.0,
    )

    vm = VM(
        vm_id="timing-test-vm",
        vcpus=1,
        memory_gb=1.0,
        cpu_utilization=30.0,
    )

    advance_calls = []

    monkeypatch.setattr(
        trainer,
        "advance_thermal_model",
        lambda racks, time_step_minutes, config: (
            advance_calls.append(time_step_minutes)
        ),
    )

    scheduler = QLearningScheduler(
        QLearningConfig(epsilon=0.0),
        seed=42,
    )

    trainer.train_timeseries_episode(
        scheduler=scheduler,
        data=pd.DataFrame(
            [
                {"timestamp": 0, "vm id": "timing-test-vm",
                 "avg cpu": 30.0},
                {"timestamp": 300, "vm id": "timing-test-vm",
                 "avg cpu": 40.0},
                {"timestamp": 900, "vm id": "timing-test-vm",
                 "avg cpu": 50.0},
                {"timestamp": 1200, "vm id": "timing-test-vm",
                 "avg cpu": 60.0},
            ]
        ),
        vm_templates=[vm],
        timestamps=[0, 300, 900, 1200],
        episode_number=1,
        infrastructure_config=config,
    )

    assert advance_calls == [5.0, 10.0, 5.0]

@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_vms": 0},
        {"max_vms": True},
        {"start_timestamp": -300},
        {"start_timestamp": 1.5},
        {"end_timestamp": 0},
        {"end_timestamp": 301},
        {"episodes": 0},
        {"episodes": True},
        {"seed": 1.5},
        {"seed": True},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"discount_factor": float("inf")},
        {"initial_epsilon": -0.1},
        {"min_epsilon": 1.1},
        {"epsilon_decay": float("nan")},
        {"initial_epsilon": 0.1, "min_epsilon": 0.2},
    ],
)
def test_main_rejects_invalid_parameters(tmp_path, kwargs):
    with pytest.raises(ValueError):
        trainer.main(output_dir=tmp_path, **kwargs)