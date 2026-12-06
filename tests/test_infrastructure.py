
import pytest

from src.infrastructure import (
    InfrastructureConfig,
    advance_thermal_model,
    build_racks,
    flatten_servers,
    print_infrastructure_summary,
)
from src.models import ServerPowerState, VM


def test_default_infrastructure_configuration():
    config = InfrastructureConfig()

    assert config.rack_count == 2
    assert config.server_count == 10
    assert config.total_vcpu_capacity == 320
    assert config.total_memory_capacity_gb == 1280.0
    assert config.rack_ambient_temperatures_c == (25.0, 25.0)
    assert config.rack_inlet_temperatures_c == (25.0, 25.0)


def test_custom_infrastructure_capacity_calculations():
    config = InfrastructureConfig(
        servers_per_rack=(2, 3, 4),
        server_vcpus=48,
        server_memory_gb=192.0,
    )

    assert config.rack_count == 3
    assert config.server_count == 9
    assert config.total_vcpu_capacity == 432
    assert config.total_memory_capacity_gb == 1728.0


def test_configuration_rejects_fewer_than_two_racks():
    with pytest.raises(ValueError, match="At least two racks"):
        InfrastructureConfig(servers_per_rack=(5,))


@pytest.mark.parametrize(
    "servers_per_rack",
    [(0, 2), (2, 0), (-1, 3)],
)
def test_configuration_rejects_empty_or_negative_rack_capacity(
    servers_per_rack,
):
    with pytest.raises(ValueError, match="Each rack must contain"):
        InfrastructureConfig(servers_per_rack=servers_per_rack)


def test_configuration_rejects_ambient_temperature_count_mismatch():
    with pytest.raises(ValueError, match="one ambient temperature"):
        InfrastructureConfig(
            servers_per_rack=(2, 2, 2),
            rack_ambient_temperatures_c=(25.0, 26.0),
        )


def test_configuration_rejects_inlet_temperature_count_mismatch():
    with pytest.raises(ValueError, match="one inlet temperature"):
        InfrastructureConfig(
            servers_per_rack=(2, 2),
            rack_inlet_temperatures_c=(25.0,),
        )


def test_configuration_rejects_inlet_below_ambient():
    with pytest.raises(ValueError, match="cannot be below ambient"):
        InfrastructureConfig(
            rack_ambient_temperatures_c=(25.0, 30.0),
            rack_inlet_temperatures_c=(25.0, 29.0),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"server_vcpus": 0},
        {"server_vcpus": -1},
        {"server_memory_gb": 0},
        {"server_memory_gb": -1},
    ],
)
def test_configuration_rejects_nonpositive_server_capacity(kwargs):
    with pytest.raises(ValueError, match="capacities must be positive"):
        InfrastructureConfig(**kwargs)


def test_configuration_rejects_invalid_temperature_threshold_order():
    with pytest.raises(ValueError, match="Warm threshold"):
        InfrastructureConfig(
            warm_threshold_c=32,
            hot_threshold_c=32,
        )

    with pytest.raises(ValueError, match="Hot threshold"):
        InfrastructureConfig(
            hot_threshold_c=35,
            hotspot_threshold_c=35,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"server_heat_gain_c": -0.01},
        {"rack_heat_gain_c": -0.01},
    ],
)
def test_configuration_rejects_negative_heat_gain(kwargs):
    with pytest.raises(ValueError, match="cannot be negative"):
        InfrastructureConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"server_cooling_rate": -0.01},
        {"server_cooling_rate": 1.01},
        {"rack_cooling_rate": -0.01},
        {"rack_cooling_rate": 1.01},
    ],
)
def test_configuration_rejects_invalid_cooling_rate(kwargs):
    with pytest.raises(ValueError):
        InfrastructureConfig(**kwargs)


def test_configuration_rejects_nonpositive_thermal_step():
    with pytest.raises(ValueError, match="time step must be positive"):
        InfrastructureConfig(thermal_step_minutes=0)


def test_build_racks_creates_configured_topology():
    config = InfrastructureConfig(
        servers_per_rack=(2, 3, 1),
        server_vcpus=48,
        server_memory_gb=192.0,
        rack_ambient_temperatures_c=(24.0, 27.0, 29.0),
        rack_inlet_temperatures_c=(25.0, 28.0, 30.0),
        warm_threshold_c=29.0,
        hot_threshold_c=33.0,
    )

    racks = build_racks(config)

    assert len(racks) == 3
    assert [len(rack.servers) for rack in racks] == [2, 3, 1]
    assert [rack.rack_id for rack in racks] == [
        "rack-1",
        "rack-2",
        "rack-3",
    ]

    servers = flatten_servers(racks)

    assert len(servers) == 6
    assert [server.server_id for server in servers] == [
        "server-01",
        "server-02",
        "server-03",
        "server-04",
        "server-05",
        "server-06",
    ]

    for server in servers:
        assert server.total_vcpus == 48
        assert server.total_memory_gb == 192.0
        assert server.warm_threshold_c == 29.0
        assert server.hot_threshold_c == 33.0


def test_build_racks_assigns_each_servers_rack_temperatures():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        rack_ambient_temperatures_c=(24.0, 30.0),
        rack_inlet_temperatures_c=(25.0, 32.0),
    )

    racks = build_racks(config)

    assert racks[0].ambient_temperature_c == 24.0
    assert racks[0].inlet_temperature_c == 25.0
    assert racks[1].ambient_temperature_c == 30.0
    assert racks[1].inlet_temperature_c == 32.0

    assert racks[0].servers[0].ambient_temperature_c == 24.0
    assert racks[0].servers[0].temperature_c == 25.0
    assert racks[1].servers[0].ambient_temperature_c == 30.0
    assert racks[1].servers[0].temperature_c == 32.0


def test_flatten_servers_preserves_rack_order():
    racks = build_racks(
        InfrastructureConfig(servers_per_rack=(1, 2, 1))
    )

    servers = flatten_servers(racks)

    assert [server.rack_id for server in servers] == [
        "rack-1",
        "rack-2",
        "rack-2",
        "rack-3",
    ]


def test_thermal_model_uses_configured_time_step():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        thermal_step_minutes=10.0,
        server_heat_gain_c=0.0,
        server_cooling_rate=0.0,
        rack_heat_gain_c=0.0,
        rack_cooling_rate=0.0,
    )

    racks = build_racks(config)

    racks[0].servers[0].temperature_c = 30.0
    racks[0].inlet_temperature_c = 30.0

    advance_thermal_model(racks, config=config)

    assert racks[0].servers[0].temperature_c == 30.0
    assert racks[0].inlet_temperature_c == 30.0


def test_thermal_model_uses_explicit_time_step():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_heat_gain_c=0.0,
        server_cooling_rate=0.0,
        rack_heat_gain_c=0.0,
        rack_cooling_rate=0.0,
    )

    racks = build_racks(config)

    advance_thermal_model(racks, time_step_minutes=15.0, config=config)

    assert len(flatten_servers(racks)) == 2


def test_thermal_model_uses_default_parameters_without_config():
    racks = build_racks(
        InfrastructureConfig(servers_per_rack=(1, 1))
    )

    advance_thermal_model(racks)

    assert len(racks) == 2


def test_off_server_temperature_does_not_change():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        rack_heat_gain_c=0.0,
        rack_cooling_rate=0.0,
        server_heat_gain_c=1.0,
        server_cooling_rate=0.0,
    )

    racks = build_racks(config)
    off_server = racks[0].servers[0]
    off_server.temperature_c = 30.0
    off_server.transition_power_state(ServerPowerState.OFF)

    advance_thermal_model(racks, time_step_minutes=5.0, config=config)

    assert off_server.temperature_c == 30.0


def test_active_server_temperature_responds_to_cpu_load():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_heat_gain_c=1.0,
        server_cooling_rate=0.0,
        rack_heat_gain_c=0.0,
        rack_cooling_rate=0.0,
    )

    racks = build_racks(config)
    server = racks[0].servers[0]

    vm = VM(
        vm_id="vm-1",
        vcpus=32,
        memory_gb=8,
        cpu_utilization=100,
    )
    assert server.place_vm(vm)

    initial_temperature = server.temperature_c

    advance_thermal_model(racks, time_step_minutes=5.0, config=config)

    assert server.temperature_c == pytest.approx(
        initial_temperature + 5.0
    )


def test_rack_inlet_temperature_responds_to_server_load():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_heat_gain_c=0.0,
        server_cooling_rate=0.0,
        rack_heat_gain_c=1.0,
        rack_cooling_rate=0.0,
    )

    racks = build_racks(config)
    server = racks[0].servers[0]

    assert server.place_vm(
        VM(
            vm_id="vm-1",
            vcpus=32,
            memory_gb=8,
            cpu_utilization=100,
        )
    )

    initial_inlet = racks[0].inlet_temperature_c

    advance_thermal_model(racks, time_step_minutes=5.0, config=config)

    assert racks[0].inlet_temperature_c == pytest.approx(
        initial_inlet + 5.0
    )


def test_infrastructure_summary_reports_capacity(capsys):
    config = InfrastructureConfig(
        servers_per_rack=(2, 3),
        server_vcpus=48,
        server_memory_gb=192.0,
    )

    print_infrastructure_summary(config)
    output = capsys.readouterr().out

    assert "Number of racks: 2" in output
    assert "Number of servers: 5" in output
    assert "Total vCPU capacity: 240" in output
    assert "Total memory capacity: 960.0 GB" in output


# Non-finite infrastructure validation regression tests

@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in (
            "server_vcpus",
            "server_memory_gb",
            "warm_threshold_c",
            "hot_threshold_c",
            "hotspot_threshold_c",
            "server_heat_gain_c",
            "server_cooling_rate",
            "rack_heat_gain_c",
            "rack_cooling_rate",
            "thermal_step_minutes",
        )
        for value in (float("nan"), float("inf"), float("-inf"))
    ],
)
def test_configuration_rejects_nonfinite_scalar_values(field, value):
    with pytest.raises(ValueError, match="must be finite"):
        InfrastructureConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "temperatures"),
    [
        (field, temperatures)
        for field in (
            "rack_ambient_temperatures_c",
            "rack_inlet_temperatures_c",
        )
        for temperatures in (
            (25.0, float("nan")),
            (25.0, float("inf")),
            (25.0, float("-inf")),
        )
    ],
)
def test_configuration_rejects_nonfinite_rack_temperatures(
    field, temperatures
):
    with pytest.raises(ValueError, match="must all be finite"):
        InfrastructureConfig(**{field: temperatures})


@pytest.mark.parametrize(
    "invalid_count",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_configuration_rejects_nonfinite_server_counts(invalid_count):
    with pytest.raises(ValueError, match="must be finite"):
        InfrastructureConfig(
            servers_per_rack=(invalid_count, 5)
        )
