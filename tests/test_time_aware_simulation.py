import pytest

import pandas as pd
from src.time_aware_simulation import main
from pathlib import Path
from src.infrastructure import InfrastructureConfig
from src.models import Rack, Server
import src.time_aware_simulation as simulation_module
from src.time_aware_simulation import (
    advance_thermal_model_for_interval,
    build_cli_configs,
    build_infrastructure,
    distribute_servers,
    parse_arguments,
)


@pytest.mark.parametrize(
    "elapsed_seconds,expected_minutes",
    [
        (300, 5.0),
        (600, 10.0),
        (900, 15.0),
        (1200, 20.0),
    ],
)
def test_thermal_model_uses_actual_elapsed_time(
    monkeypatch,
    elapsed_seconds,
    expected_minutes,
):
    rack = Rack("rack-1")
    server = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=32,
        total_memory_gb=128.0,
    )
    rack.add_server(server)

    rack_steps = []
    server_steps = []

    original_rack_update = rack.update_inlet_temperature
    original_server_update = server.update_temperature

    def track_rack_update(time_step_minutes=5, **kwargs):
        rack_steps.append(time_step_minutes)
        return original_rack_update(
            time_step_minutes=time_step_minutes,
            **kwargs,
        )

    def track_server_update(time_step_minutes=5, **kwargs):
        server_steps.append(time_step_minutes)
        return original_server_update(
            time_step_minutes=time_step_minutes,
            **kwargs,
        )

    monkeypatch.setattr(
        rack,
        "update_inlet_temperature",
        track_rack_update,
    )
    monkeypatch.setattr(
        server,
        "update_temperature",
        track_server_update,
    )

    advance_thermal_model_for_interval(
        [rack],
        elapsed_seconds,
    )

    assert rack_steps == [expected_minutes]
    assert server_steps == [expected_minutes]


@pytest.mark.parametrize(
    "elapsed_seconds",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "300",
        None,
    ],
)
def test_thermal_model_rejects_invalid_elapsed_time(elapsed_seconds):
    with pytest.raises(ValueError):
        advance_thermal_model_for_interval(
            [],
            elapsed_seconds,
        )

@pytest.mark.parametrize(
    "server_count,rack_count,expected",
    [
        (40, 2, (20, 20)),
        (12, 3, (4, 4, 4)),
        (7, 3, (3, 2, 2)),
        (10, 4, (3, 3, 2, 2)),
    ],
)
def test_distribute_servers(server_count, rack_count, expected):
    assert distribute_servers(server_count, rack_count) == expected


@pytest.mark.parametrize(
    "server_count,rack_count",
    [
        (0, 2),
        (-1, 2),
        (True, 2),
        (4, 1),
        (4, 0),
        (True, 2),
        (2, 3),
    ],
)
def test_distribute_servers_rejects_invalid_values(
    server_count,
    rack_count,
):
    with pytest.raises(ValueError):
        distribute_servers(server_count, rack_count)

def test_parse_arguments_defaults():
    args = parse_arguments([])

    assert args.vms == 500
    assert args.servers == 40
    assert args.racks == 2
    assert args.server_vcpus == 32
    assert args.server_memory == 128.0
    assert args.ambient_temperature == 25.0
    assert args.inlet_temperature == 25.0
    assert args.warm_threshold == 28.0
    assert args.hot_threshold == 32.0
    assert args.hotspot_threshold == 35.0
    assert args.thermal_step == 5.0
    assert args.output_file == "first_fit_timeseries.csv"


def test_parse_arguments_custom_values():
    args = parse_arguments(
        [
            "--vms", "250",
            "--servers", "15",
            "--racks", "4",
            "--server-vcpus", "24",
            "--server-memory", "96",
            "--ambient-temperature", "24",
            "--inlet-temperature", "28",
            "--warm-threshold", "30",
            "--hot-threshold", "34",
            "--hotspot-threshold", "38",
            "--server-heat-gain", "0.15",
            "--server-cooling-rate", "0.06",
            "--rack-heat-gain", "0.03",
            "--rack-cooling-rate", "0.07",
            "--thermal-step", "10",
            "--output-dir", "outputs/custom_test",
            "--output-file", "custom.csv",
        ]
    )

    assert args.vms == 250
    assert args.servers == 15
    assert args.racks == 4
    assert args.server_vcpus == 24
    assert args.server_memory == 96.0
    assert args.ambient_temperature == 24.0
    assert args.inlet_temperature == 28.0
    assert args.warm_threshold == 30.0
    assert args.hot_threshold == 34.0
    assert args.hotspot_threshold == 38.0
    assert args.server_heat_gain == 0.15
    assert args.server_cooling_rate == 0.06
    assert args.rack_heat_gain == 0.03
    assert args.rack_cooling_rate == 0.07
    assert args.thermal_step == 10.0
    assert args.output_dir == Path("outputs/custom_test")
    assert args.output_file == "custom.csv"

def test_build_cli_configs_preserves_default_infrastructure():
    args = parse_arguments([])
    config = build_cli_configs(args)

    assert config.servers_per_rack == (20, 20)
    assert config.server_vcpus == 32
    assert config.server_memory_gb == 128.0
    assert config.rack_ambient_temperatures_c == (25.0, 25.0)
    assert config.rack_inlet_temperatures_c == (25.0, 25.0)
    assert config.warm_threshold_c == 28.0
    assert config.hot_threshold_c == 32.0
    assert config.hotspot_threshold_c == 35.0


def test_build_cli_configs_supports_custom_infrastructure():
    args = parse_arguments(
        [
            "--servers", "7",
            "--racks", "3",
            "--server-vcpus", "16",
            "--server-memory", "64",
            "--ambient-temperature", "24",
            "--inlet-temperature", "27",
            "--warm-threshold", "29",
            "--hot-threshold", "33",
            "--hotspot-threshold", "36",
            "--thermal-step", "10",
        ]
    )

    config = build_cli_configs(args)

    assert config.servers_per_rack == (3, 2, 2)
    assert config.server_vcpus == 16
    assert config.server_memory_gb == 64.0
    assert config.rack_ambient_temperatures_c == (24.0, 24.0, 24.0)
    assert config.rack_inlet_temperatures_c == (27.0, 27.0, 27.0)
    assert config.warm_threshold_c == 29.0
    assert config.hot_threshold_c == 33.0
    assert config.hotspot_threshold_c == 36.0
    assert config.thermal_step_minutes == 10.0

def test_build_infrastructure_creates_configured_multi_rack_topology():
    config = InfrastructureConfig(
        servers_per_rack=(3, 2, 2),
        server_vcpus=16,
        server_memory_gb=64.0,
        rack_ambient_temperatures_c=(24.0, 25.0, 26.0),
        rack_inlet_temperatures_c=(27.0, 28.0, 29.0),
    )

    racks = build_infrastructure(config)

    assert len(racks) == 3
    assert [len(rack.servers) for rack in racks] == [3, 2, 2]

    for rack in racks:
        for server in rack.servers:
            assert server.rack_id == rack.rack_id
            assert server.total_vcpus == 16
            assert server.total_memory_gb == 64.0

def test_thermal_interval_forwards_custom_infrastructure_config(monkeypatch):
    config = InfrastructureConfig(
        servers_per_rack=(2, 2),
        server_heat_gain_c=0.21,
        server_cooling_rate=0.04,
        rack_heat_gain_c=0.03,
        rack_cooling_rate=0.05,
        thermal_step_minutes=10.0,
    )

    captured = {}

    def fake_advance_thermal_model(racks, time_step_minutes, config):
        captured["racks"] = racks
        captured["time_step_minutes"] = time_step_minutes
        captured["config"] = config

    monkeypatch.setattr(
        simulation_module,
        "advance_thermal_model",
        fake_advance_thermal_model,
    )

    racks = []

    advance_thermal_model_for_interval(
        racks,
        elapsed_seconds=600,
        config=config,
    )

    assert captured["racks"] is racks
    assert captured["time_step_minutes"] == 10.0
    assert captured["config"] is config
    assert captured["config"].server_heat_gain_c == 0.21
    assert captured["config"].server_cooling_rate == 0.04
    assert captured["config"].rack_heat_gain_c == 0.03
    assert captured["config"].rack_cooling_rate == 0.05

def test_main_uses_custom_infrastructure_and_saves_timeseries(
    monkeypatch,
    tmp_path,
):
    data = pd.DataFrame([
        {
            "timestamp": 0,
            "avg cpu": 20.0,
            "timestamp vm created": 0,
            "timestamp vm deleted": 600,
            "vm id": "vm-1",
            "vm virtual core count bucket": 2,
            "vm memory (gb) bucket": 2,
        },
        {
            "timestamp": 300,
            "avg cpu": 40.0,
            "timestamp vm created": 0,
            "timestamp vm deleted": 600,
            "vm id": "vm-1",
            "vm virtual core count bucket": 2,
            "vm memory (gb) bucket": 2,
        },
    ])

    overflow = pd.DataFrame()

    monkeypatch.setattr(
        simulation_module,
        "load_azure_workload",
        lambda max_vms: (data, overflow),
    )

    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=16,
        server_memory_gb=64.0,
        rack_ambient_temperatures_c=(24.0, 26.0),
        rack_inlet_temperatures_c=(25.0, 27.0),
    )

    results = main(
        max_vms=1,
        infrastructure_config=config,
        output_dir=tmp_path,
        output_file="integration_test.csv",
    )

    output_path = tmp_path / "integration_test.csv"
    saved_results = pd.read_csv(output_path)

    assert output_path.exists()
    assert len(results) == 4
    assert len(saved_results) == 4

    assert "rack_id" in results.columns
    assert results["rack_id"].nunique() == 2
    assert results["server_id"].nunique() == 2

    assert set(results["timestamp"]) == {0, 300}
    assert results["total_placed_vms"].max() == 1

    assert list(saved_results.columns) == list(results.columns)