
import pytest

from src import compare_schedulers_synthetic_power_states as experiment
from src.infrastructure import InfrastructureConfig
from src.models import Server, ServerPowerState, VM


def test_clone_workload_preserves_attributes_and_creates_independent_vms():
    original = VM(
        "VM1",
        4,
        8.5,
        cpu_utilization=45.0,
        created_at=10,
        deleted_at=100,
    )

    cloned = experiment.clone_workload([original])

    assert len(cloned) == 1
    assert cloned[0] == original
    assert cloned[0] is not original

    cloned[0].cpu_utilization = 70.0
    assert original.cpu_utilization == 45.0


def test_first_fit_selects_first_feasible_server():
    vm = VM("VM1", 4, 8)

    first = Server(
        "S1", "R1",
        total_vcpus=2,
        total_memory_gb=8,
    )
    second = Server(
        "S2", "R1",
        total_vcpus=8,
        total_memory_gb=16,
    )
    third = Server(
        "S3", "R1",
        total_vcpus=8,
        total_memory_gb=16,
    )

    assert experiment.select_server_first_fit(
        vm, [first, second, third]
    ) is second


def test_first_fit_returns_none_when_no_server_can_host_vm():
    vm = VM("VM1", 16, 64)

    servers = [
        Server(
            "S1", "R1",
            total_vcpus=4,
            total_memory_gb=16,
        ),
        Server(
            "S2", "R1",
            total_vcpus=8,
            total_memory_gb=32,
        ),
    ]

    assert experiment.select_server_first_fit(vm, servers) is None


def test_power_state_experiment_uses_renamed_startup_energy_column(
    monkeypatch,
):
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=8,
        server_memory_gb=16,
        rack_ambient_temperatures_c=(25.0, 25.0),
        rack_inlet_temperatures_c=(25.0, 25.0),
    )

    monkeypatch.setattr(experiment, "INFRASTRUCTURE_CONFIG", config)
    monkeypatch.setattr(experiment, "TIME_STEP_MINUTES", 5.0)
    monkeypatch.setattr(
        experiment,
        "POWER_STATE_CONFIG",
        experiment.PowerStateConfig(
            idle_timeout_minutes=5.0,
            startup_delay_minutes=5.0,
        ),
    )

    workload = [VM("VM1", 2, 4)]

    racks = experiment.build_racks(config)
    servers = experiment.flatten_servers(racks)

    for server in servers:
        server.transition_power_state(ServerPowerState.OFF)

    monkeypatch.setattr(
        experiment,
        "build_racks",
        lambda _: racks,
    )

    metrics, timeseries = experiment.run_simulation(
        "First-Fit",
        workload,
    )

    assert metrics["placed_vms"] == 1
    assert metrics["startup_count"] == 1
    assert metrics["total_startup_wait_minutes"] == 5.0

    assert len(timeseries) == 1
    assert "startup_wait_infrastructure_energy_kwh" in timeseries[0]
    assert "startup_energy_kwh" not in timeseries[0]

    assert timeseries[0]["startup_wait_minutes"] == 5.0
    assert timeseries[0]["startup_wait_infrastructure_energy_kwh"] > 0

    assert metrics["it_energy_kwh"] == pytest.approx(
        sum(row["it_energy_interval_kwh"] for row in timeseries)
    )


def test_policy_compatibility_accepts_training_infrastructure():
    config = experiment.INFRASTRUCTURE_CONFIG

    experiment.validate_policy_compatibility(
        config,
        config.thermal_step_minutes,
    )


def test_policy_compatibility_rejects_different_server_count():
    config = experiment.INFRASTRUCTURE_CONFIG

    changed_config = InfrastructureConfig(
        servers_per_rack=(31, 32),
        server_vcpus=config.server_vcpus,
        server_memory_gb=config.server_memory_gb,
        warm_threshold_c=config.warm_threshold_c,
        hot_threshold_c=config.hot_threshold_c,
        hotspot_threshold_c=config.hotspot_threshold_c,
        server_heat_gain_c=config.server_heat_gain_c,
        server_cooling_rate=config.server_cooling_rate,
        rack_heat_gain_c=config.rack_heat_gain_c,
        rack_cooling_rate=config.rack_cooling_rate,
        thermal_step_minutes=config.thermal_step_minutes,
        rack_ambient_temperatures_c=config.rack_ambient_temperatures_c,
        rack_inlet_temperatures_c=config.rack_inlet_temperatures_c,
    )

    with pytest.raises(ValueError, match="incompatible"):
        experiment.validate_policy_compatibility(
            changed_config,
            config.thermal_step_minutes,
        )


def test_policy_compatibility_rejects_changed_rack_temperatures():
    config = experiment.INFRASTRUCTURE_CONFIG

    changed_config = InfrastructureConfig(
        servers_per_rack=config.servers_per_rack,
        server_vcpus=config.server_vcpus,
        server_memory_gb=config.server_memory_gb,
        warm_threshold_c=config.warm_threshold_c,
        hot_threshold_c=config.hot_threshold_c,
        hotspot_threshold_c=config.hotspot_threshold_c,
        server_heat_gain_c=config.server_heat_gain_c,
        server_cooling_rate=config.server_cooling_rate,
        rack_heat_gain_c=config.rack_heat_gain_c,
        rack_cooling_rate=config.rack_cooling_rate,
        thermal_step_minutes=config.thermal_step_minutes,
        rack_ambient_temperatures_c=(25.0, 30.0),
        rack_inlet_temperatures_c=config.rack_inlet_temperatures_c,
    )

    with pytest.raises(ValueError, match="incompatible"):
        experiment.validate_policy_compatibility(
            changed_config,
            config.thermal_step_minutes,
        )


def test_policy_compatibility_rejects_different_time_step():
    config = experiment.INFRASTRUCTURE_CONFIG

    with pytest.raises(ValueError, match="time step"):
        experiment.validate_policy_compatibility(
            config,
            config.thermal_step_minutes + 1.0,
        )

def test_startup_delay_not_divisible_by_time_step_is_exact(
    monkeypatch,
):
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=8,
        server_memory_gb=16,
        rack_ambient_temperatures_c=(25.0, 25.0),
        rack_inlet_temperatures_c=(25.0, 25.0),
    )

    monkeypatch.setattr(experiment, "INFRASTRUCTURE_CONFIG", config)
    monkeypatch.setattr(experiment, "TIME_STEP_MINUTES", 5.0)
    monkeypatch.setattr(
        experiment,
        "POWER_STATE_CONFIG",
        experiment.PowerStateConfig(
            idle_timeout_minutes=10.0,
            startup_delay_minutes=7.0,
        ),
    )

    racks = experiment.build_racks(config)

    for server in experiment.flatten_servers(racks):
        server.transition_power_state(ServerPowerState.OFF)

    monkeypatch.setattr(
        experiment,
        "build_racks",
        lambda _: racks,
    )

    metrics, timeseries = experiment.run_simulation(
        "First-Fit",
        [VM("VM1", 2, 4)],
    )

    assert metrics["placed_vms"] == 1
    assert metrics["startup_count"] == 1
    assert metrics["total_startup_wait_minutes"] == pytest.approx(7.0)
    assert metrics["total_elapsed_minutes"] == pytest.approx(12.0)

    assert timeseries[0]["startup_wait_minutes"] == pytest.approx(7.0)
    assert timeseries[0]["elapsed_minutes"] == pytest.approx(12.0)

    assert metrics["it_energy_kwh"] == pytest.approx(
        sum(row["it_energy_interval_kwh"] for row in timeseries)
    )