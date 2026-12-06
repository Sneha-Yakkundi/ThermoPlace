
import pytest

from src.models import Rack, Server, ServerPowerState, VM
from src.simulator import ThermoPlaceSimulator, build_demo_racks
from src.infrastructure import InfrastructureConfig
from src.infrastructure import (
    InfrastructureConfig,
    advance_thermal_model,
    build_racks,
    print_infrastructure_summary,
)

from src.power_state_controller import PowerStateConfig
from src.models import ServerPowerState

def test_vm_rejects_invalid_cpu_utilization():
    with pytest.raises(ValueError):
        VM("vm-bad", 2, 4, cpu_utilization=120)

@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_server_rejects_invalid_thermal_time_step(invalid_value):
    server = Server("s1", "r1")

    with pytest.raises(ValueError):
        server.update_temperature(time_step_minutes=invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), -0.1, 1.1],
)
def test_server_rejects_invalid_thermal_cooling_rate(invalid_value):
    server = Server("s1", "r1")

    with pytest.raises(ValueError):
        server.update_temperature(cooling_rate=invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), -0.1],
)
def test_server_rejects_invalid_thermal_heat_gain(invalid_value):
    server = Server("s1", "r1")

    with pytest.raises(ValueError):
        server.update_temperature(heat_gain_c=invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_rack_rejects_invalid_thermal_time_step(invalid_value):
    rack = Rack("r1")

    with pytest.raises(ValueError):
        rack.update_inlet_temperature(time_step_minutes=invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), -0.1, 1.1],
)
def test_rack_rejects_invalid_thermal_cooling_rate(invalid_value):
    rack = Rack("r1")

    with pytest.raises(ValueError):
        rack.update_inlet_temperature(cooling_rate=invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), -0.1],
)
def test_rack_rejects_invalid_thermal_heat_gain(invalid_value):
    rack = Rack("r1")

    with pytest.raises(ValueError):
        rack.update_inlet_temperature(heat_gain_c=invalid_value)


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), float("-inf"), 20],
)
def test_server_rejects_invalid_inlet_temperature(invalid_value):
    server = Server("s1", "r1", ambient_temperature_c=25)

    with pytest.raises(ValueError):
        server.update_temperature(inlet_temperature_c=invalid_value)

def test_server_accepts_vm_within_capacity():
    server = Server("s1", "r1", total_vcpus=4, total_memory_gb=16)
    vm = VM("vm1", 2, 8, cpu_utilization=50)

    assert server.place_vm(vm) is True
    assert server.allocated_vcpus == 2
    assert server.allocated_memory_gb == 8


def test_server_rejects_vm_when_cpu_capacity_is_exceeded():
    server = Server("s1", "r1", total_vcpus=2, total_memory_gb=16)
    assert server.place_vm(VM("vm1", 2, 4)) is True

    assert server.place_vm(VM("vm2", 1, 4)) is False


def test_server_rejects_vm_when_memory_capacity_is_exceeded():
    server = Server("s1", "r1", total_vcpus=8, total_memory_gb=8)
    assert server.place_vm(VM("vm1", 2, 8)) is True

    assert server.place_vm(VM("vm2", 2, 1)) is False


def test_first_fit_places_vms_and_reports_rejections():
    simulator = ThermoPlaceSimulator(build_demo_racks())
    vms = [
        VM("vm1", 4, 16, 50),
        VM("vm2", 4, 16, 50),
        VM("vm3", 4, 16, 50),
        VM("vm4", 4, 16, 50),
        VM("vm5", 1, 1, 50),
    ]

    rejected = simulator.place_first_fit(vms)

    assert rejected == ["vm5"]
    assert sum(len(s.vms) for s in simulator.servers) == 4


def test_temperature_does_not_drop_below_ambient():
    server = Server(
        "s1",
        "r1",
        ambient_temperature_c=25,
        temperature_c=25,
    )

    server.update_temperature()
    assert server.temperature_c >= 25


def test_rack_rejects_server_from_another_rack():
    rack = Rack("r1")
    with pytest.raises(ValueError):
        rack.add_server(Server("s1", "r2"))


def test_demo_simulator_returns_expected_summary_counts():
    simulator = ThermoPlaceSimulator(build_demo_racks())
    vms = [
        VM("vm1", 2, 4, 65),
        VM("vm2", 4, 8, 80),
    ]

    result = simulator.run(vms)

    assert result.total_vms == 2
    assert result.placed_vms == 2
    assert result.rejected_vm_ids == []
    assert result.server_count == 2

def test_server_is_in_cool_thermal_zone():
    server = Server("s1", "r1", temperature_c=27.9)

    assert server.thermal_zone == "cool"


def test_server_is_in_warm_thermal_zone():
    server = Server("s1", "r1", temperature_c=30.0)

    assert server.thermal_zone == "warm"


def test_server_is_in_hot_thermal_zone():
    server = Server("s1", "r1", temperature_c=32.0)

    assert server.thermal_zone == "hot"


def test_rack_inlet_temperature_affects_server_temperature():
    from src.simulator import ThermoPlaceSimulator
    from src.models import Rack, Server, VM

    rack = Rack("rack-thermal")
    server = Server("server-thermal", "rack-thermal")

    server.place_vm(
        VM("vm-thermal", vcpus=16, memory_gb=32, cpu_utilization=100)
    )
    rack.add_server(server)

    simulator = ThermoPlaceSimulator([rack])
    simulator.advance_thermal_model(time_step_minutes=5.0)

    assert rack.inlet_temperature_c > 25.0
    assert server.temperature_c > 25.0
    assert server.temperature_c > rack.inlet_temperature_c

def test_simulator_uses_configured_thermal_parameters():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        rack_ambient_temperatures_c=(25.0, 25.0),
        rack_inlet_temperatures_c=(25.0, 25.0),
        server_heat_gain_c=0.5,
        server_cooling_rate=0.0,
        rack_heat_gain_c=0.1,
        rack_cooling_rate=0.0,
        thermal_step_minutes=5.0,
    )

    racks = [
        Rack(
            rack_id="rack-1",
            ambient_temperature_c=25.0,
            inlet_temperature_c=25.0,
        )
    ]
    racks[0].add_server(
        Server(
            server_id="server-1",
            rack_id="rack-1",
            ambient_temperature_c=25.0,
            temperature_c=25.0,
        )
    )

    racks[0].servers[0].place_vm(
        VM("vm-test", vcpus=16, memory_gb=32, cpu_utilization=100)
    )

    simulator = ThermoPlaceSimulator(
        racks,
        infrastructure_config=config,
    )

    simulator.advance_thermal_model()

    assert racks[0].inlet_temperature_c > 25.0
    assert racks[0].servers[0].temperature_c > 25.0

def test_build_racks_applies_configured_thermal_thresholds():
    config = InfrastructureConfig(
        servers_per_rack=(2, 1),
        warm_threshold_c=30.0,
        hot_threshold_c=36.0,
        hotspot_threshold_c=40.0,
    )

    racks = build_racks(config)

    for rack in racks:
        for server in rack.servers:
            assert server.warm_threshold_c == 30.0
            assert server.hot_threshold_c == 36.0

def test_infrastructure_calculates_total_capacity():
    config = InfrastructureConfig(
        servers_per_rack=(3, 2),
        server_vcpus=32,
        server_memory_gb=128.0,
    )

    assert config.rack_count == 2
    assert config.server_count == 5
    assert config.total_vcpu_capacity == 160
    assert config.total_memory_capacity_gb == 640.0

def test_print_infrastructure_summary(capsys):
    config = InfrastructureConfig(
        servers_per_rack=(2, 3),
        server_vcpus=16,
        server_memory_gb=64.0,
    )

    print_infrastructure_summary(config)

    output = capsys.readouterr().out

    assert "Number of racks: 2" in output
    assert "Number of servers: 5" in output
    assert "Total vCPU capacity: 80" in output
    assert "Total memory capacity: 320.0 GB" in output

def test_infrastructure_defaults_temperatures_for_three_racks():
    config = InfrastructureConfig(
        servers_per_rack=(2, 2, 2)
    )

    assert config.rack_ambient_temperatures_c == (25.0, 25.0, 25.0)
    assert config.rack_inlet_temperatures_c == (25.0, 25.0, 25.0)


def test_infrastructure_accepts_custom_temperature_per_rack():
    config = InfrastructureConfig(
        servers_per_rack=(2, 2, 2),
        rack_ambient_temperatures_c=(24.0, 28.0, 30.0),
        rack_inlet_temperatures_c=(25.0, 29.0, 31.0),
    )

    assert config.rack_ambient_temperatures_c == (24.0, 28.0, 30.0)
    assert config.rack_inlet_temperatures_c == (25.0, 29.0, 31.0)

def test_build_racks_applies_individual_rack_temperatures():
    config = InfrastructureConfig(
        servers_per_rack=(2, 2, 2),
        rack_ambient_temperatures_c=(24.0, 28.0, 30.0),
        rack_inlet_temperatures_c=(25.0, 29.0, 31.0),
    )

    racks = build_racks(config)

    assert len(racks) == 3

    for index, rack in enumerate(racks):
        assert rack.ambient_temperature_c == (
            config.rack_ambient_temperatures_c[index]
        )
        assert rack.inlet_temperature_c == (
            config.rack_inlet_temperatures_c[index]
        )

        for server in rack.servers:
            assert server.temperature_c == (
                config.rack_inlet_temperatures_c[index]
            )

def test_thermal_model_preserves_different_rack_temperature_conditions():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        rack_ambient_temperatures_c=(24.0, 30.0),
        rack_inlet_temperatures_c=(25.0, 31.0),
    )

    racks = build_racks(config)

    advance_thermal_model(racks, config=config)

    cool_server = racks[0].servers[0]
    warm_server = racks[1].servers[0]

    assert warm_server.temperature_c > cool_server.temperature_c
    assert warm_server.ambient_temperature_c > cool_server.ambient_temperature_c

def test_server_temperature_evolves_over_multiple_steps():
    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_heat_gain_c=0.5,
        server_cooling_rate=0.02,
        rack_heat_gain_c=0.1,
        rack_cooling_rate=0.02,
        thermal_step_minutes=5.0,
    )

    racks = build_racks(config)
    server = racks[0].servers[0]

    server.place_vm(
        VM("vm-heat-test", 16, 32, cpu_utilization=100)
    )

    initial_temperature = server.temperature_c

    for _ in range(10):
        advance_thermal_model(racks, config=config)

    assert server.temperature_c > initial_temperature
    assert server.temperature_c >= server.ambient_temperature_c

def test_server_power_state_can_transition_from_idle_to_off():
    server = Server("server-power-1", "rack-1")

    server.transition_power_state(ServerPowerState.OFF)

    assert server.power_state == ServerPowerState.OFF


def test_server_power_state_can_transition_from_off_to_starting():
    server = Server("server-power-2", "rack-1")

    server.transition_power_state(ServerPowerState.OFF)
    server.transition_power_state(ServerPowerState.STARTING)

    assert server.power_state == ServerPowerState.STARTING


def test_server_power_state_can_transition_from_starting_to_idle():
    server = Server("server-power-3", "rack-1")

    server.transition_power_state(ServerPowerState.OFF)
    server.transition_power_state(ServerPowerState.STARTING)
    server.transition_power_state(ServerPowerState.IDLE)

    assert server.power_state == ServerPowerState.IDLE


def test_server_cannot_transition_directly_from_idle_to_starting():
    server = Server("server-power-4", "rack-1")

    with pytest.raises(ValueError):
        server.transition_power_state(ServerPowerState.STARTING)


def test_server_cannot_transition_to_off_while_hosting_vms():
    server = Server("server-power-5", "rack-1")
    vm = VM("vm-power-1", 2, 4)

    server.place_vm(vm)

    with pytest.raises(ValueError):
        server.transition_power_state(ServerPowerState.OFF)

def test_placing_first_vm_activates_idle_server():
    server = Server("server-power-6", "rack-1")
    vm = VM("vm-power-2", 2, 4)

    assert server.place_vm(vm) is True
    assert server.power_state == ServerPowerState.ACTIVE


def test_removing_last_vm_returns_server_to_idle():
    server = Server("server-power-7", "rack-1")
    vm = VM("vm-power-3", 2, 4)

    server.place_vm(vm)
    assert server.remove_vm(vm.vm_id) is True

    assert server.power_state == ServerPowerState.IDLE


def test_removing_one_of_multiple_vms_keeps_server_active():
    server = Server("server-power-8", "rack-1")
    vm1 = VM("vm-power-4", 2, 4)
    vm2 = VM("vm-power-5", 2, 4)

    server.place_vm(vm1)
    server.place_vm(vm2)
    server.remove_vm(vm1.vm_id)

    assert server.power_state == ServerPowerState.ACTIVE
    assert len(server.vms) == 1


def test_off_server_cannot_host_vm():
    server = Server("server-power-9", "rack-1")
    vm = VM("vm-power-6", 2, 4)

    server.transition_power_state(ServerPowerState.OFF)

    assert server.can_host(vm) is False
    assert server.place_vm(vm) is False
    assert len(server.vms) == 0


def test_starting_server_cannot_host_vm():
    server = Server("server-power-10", "rack-1")
    vm = VM("vm-power-7", 2, 4)

    server.transition_power_state(ServerPowerState.OFF)
    server.transition_power_state(ServerPowerState.STARTING)

    assert server.can_host(vm) is False
    assert server.place_vm(vm) is False

def test_powered_off_server_temperature_remains_unchanged():
    config = InfrastructureConfig(
        servers_per_rack=(2, 1),
        rack_ambient_temperatures_c=(25.0, 25.0),
        rack_inlet_temperatures_c=(25.0, 25.0),
        server_heat_gain_c=0.5,
        server_cooling_rate=0.02,
        rack_heat_gain_c=0.5,
        rack_cooling_rate=0.0,
    )

    racks = build_racks(config)

    off_server = racks[0].servers[0]
    active_server = racks[0].servers[1]
    rack = racks[0]

    off_server.temperature_c = 35.0
    off_server.transition_power_state(ServerPowerState.OFF)

    active_server.place_vm(
        VM("vm-active-thermal", 16, 32, cpu_utilization=100)
    )

    initial_off_temperature = off_server.temperature_c
    initial_rack_temperature = rack.inlet_temperature_c

    for _ in range(5):
        advance_thermal_model(racks, config=config)

    assert off_server.temperature_c == initial_off_temperature
    assert rack.inlet_temperature_c > initial_rack_temperature
    assert active_server.temperature_c > 25.0

def test_active_server_requires_at_least_one_vm():
    with pytest.raises(ValueError, match="ACTIVE server must host"):
        Server(
            "S10",
            "R1",
            power_state=ServerPowerState.ACTIVE,
        )


def test_idle_server_cannot_be_initialized_with_vms():
    vm = VM("VM10", 2, 4)

    with pytest.raises(ValueError, match="IDLE server cannot host"):
        Server(
            "S11",
            "R1",
            vms=[vm],
        )


def test_starting_server_cannot_be_initialized_with_vms():
    vm = VM("VM11", 2, 4)

    with pytest.raises(ValueError, match="STARTING server cannot host"):
        Server(
            "S12",
            "R1",
            vms=[vm],
            power_state=ServerPowerState.STARTING,
        )


def test_active_server_cannot_transition_to_idle_with_vms():
    server = Server("S13", "R1")
    server.place_vm(VM("VM12", 2, 4))

    with pytest.raises(ValueError, match="IDLE server cannot host"):
        server.transition_power_state(ServerPowerState.IDLE)

def test_main_simulator_does_not_update_off_server_temperature():
    rack = Rack("rack-main-power")
    server = Server("server-main-power", "rack-main-power")

    rack.add_server(server)

    server.temperature_c = 35.0
    server.transition_power_state(ServerPowerState.OFF)

    initial_temperature = server.temperature_c

    simulator = ThermoPlaceSimulator([rack])
    simulator.advance_thermal_model(time_step_minutes=5.0)

    assert server.temperature_c == initial_temperature

def test_simulator_calculates_energy_for_powered_off_server():
    rack = Rack("rack-energy-1")
    server = Server("server-energy-1", "rack-energy-1")
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
    )

    energy = simulator.calculate_interval_energy(5.0)

    assert energy == 0.0


def test_simulator_calculates_energy_for_idle_server():
    rack = Rack("rack-energy-2")
    server = Server("server-energy-2", "rack-energy-2")
    rack.add_server(server)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
    )

    energy = simulator.calculate_interval_energy(5.0)

    expected_energy = (217 * 5) / 60_000

    assert energy == pytest.approx(expected_energy)


def test_simulator_rejects_energy_calculation_without_power_management():
    simulator = ThermoPlaceSimulator(build_demo_racks())

    with pytest.raises(RuntimeError, match="Power management must be enabled"):
        simulator.calculate_interval_energy(5.0)

def test_starting_server_consumes_energy_during_startup():
    rack = Rack("rack-startup-energy")
    server = Server("server-startup-energy", "rack-startup-energy")
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=10.0,
        ),
    )

    assert simulator.power_state_controller is not None
    assert simulator.power_state_controller.request_start(server) is True

    first_interval_energy = simulator.advance_power_managed_interval(5.0)

    assert server.power_state == ServerPowerState.STARTING
    assert first_interval_energy == pytest.approx(
        (217 * 5) / 60_000
    )

    second_interval_energy = simulator.advance_power_managed_interval(5.0)

    assert server.power_state == ServerPowerState.IDLE
    assert second_interval_energy == pytest.approx(
        (217 * 5) / 60_000
    )


def test_power_managed_interval_rejects_disabled_power_management():
    simulator = ThermoPlaceSimulator(build_demo_racks())

    with pytest.raises(RuntimeError, match="Power management is not enabled"):
        simulator.advance_power_managed_interval(5.0)

def test_start_server_for_vm_starts_suitable_off_server():
    rack = Rack("rack-auto-start")
    server = Server("server-auto-start", "rack-auto-start")
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=10.0,
        ),
    )

    vm = VM("vm-auto-start", 4, 8)

    started_server, energy, wait = simulator.start_server_for_vm(vm)

    assert started_server is server
    assert server.power_state == ServerPowerState.IDLE
    assert wait == 10.0
    assert energy == pytest.approx((217 * 10) / 60_000)


def test_start_server_for_vm_uses_exact_non_divisible_startup_delay():
    rack = Rack("rack-exact-startup")
    server = Server("server-exact-startup", "rack-exact-startup")
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=7.0,
        ),
    )

    vm = VM("vm-exact-startup", 4, 8)

    started_server, energy, wait = simulator.start_server_for_vm(vm)

    assert started_server is server
    assert server.power_state == ServerPowerState.IDLE

    # Startup must finish after exactly 7 minutes, not 10.
    assert wait == pytest.approx(7.0)

    # The server consumes 217 W throughout its 7-minute startup.
    assert energy == pytest.approx(217.0 * 7.0 / 60000.0)

    assert simulator.power_state_controller is not None
    assert server.server_id not in (
        simulator.power_state_controller.startup_minutes
    )


def test_start_server_for_vm_skips_server_with_insufficient_capacity():
    rack = Rack("rack-insufficient")
    server = Server(
        "server-insufficient",
        "rack-insufficient",
        total_vcpus=2,
        total_memory_gb=4,
    )
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
    )

    vm = VM("vm-too-large", 8, 16)

    started_server, energy, wait = simulator.start_server_for_vm(vm)

    assert started_server is None
    assert energy == 0.0
    assert wait == 0.0
    assert server.power_state == ServerPowerState.OFF

def test_power_managed_placement_uses_existing_idle_server():
    rack = Rack("rack-existing")
    server = Server("server-existing", "rack-existing")
    rack.add_server(server)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
    )

    vm = VM("vm-existing", 4, 8)

    placed_server, energy, wait = simulator.place_vm_power_managed(vm)

    assert placed_server is server
    assert server.power_state == ServerPowerState.ACTIVE
    assert energy == 0.0
    assert wait == 0.0


def test_power_managed_placement_starts_off_server():
    rack = Rack("rack-placement-start")
    server = Server("server-placement-start", "rack-placement-start")
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=10.0,
        ),
    )

    vm = VM("vm-placement-start", 4, 8)

    placed_server, energy, wait = simulator.place_vm_power_managed(vm)

    assert placed_server is server
    assert server.power_state == ServerPowerState.ACTIVE
    assert len(server.vms) == 1
    assert energy == pytest.approx((217 * 10) / 60_000)
    assert wait == 10.0


def test_power_managed_placement_rejects_vm_without_suitable_server():
    rack = Rack("rack-no-capacity")
    server = Server(
        "server-no-capacity",
        "rack-no-capacity",
        total_vcpus=2,
        total_memory_gb=4,
    )
    rack.add_server(server)

    server.transition_power_state(ServerPowerState.OFF)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
    )

    vm = VM("vm-no-capacity", 8, 16)

    placed_server, energy, wait = simulator.place_vm_power_managed(vm)

    assert placed_server is None
    assert server.power_state == ServerPowerState.OFF
    assert energy == 0.0
    assert wait == 0.0

def test_power_managed_simulation_requires_power_management():
    simulator = ThermoPlaceSimulator(build_demo_racks())

    with pytest.raises(RuntimeError, match="Power management must be enabled"):
        simulator.run_power_managed([], 0, 60)


def test_power_managed_simulation_rejects_invalid_time_range():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    with pytest.raises(ValueError, match="End timestamp"):
        simulator.run_power_managed([], 60, 60)


def test_power_managed_simulation_rejects_negative_start():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    with pytest.raises(ValueError, match="Start timestamp"):
        simulator.run_power_managed([], -1, 60)


def test_power_managed_simulation_rejects_invalid_timestamp_unit():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    with pytest.raises(ValueError, match="timestamp_unit"):
        simulator.run_power_managed([], 0, 60, "hours")


def test_power_managed_simulation_rejects_duplicate_vm_ids():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    vms = [
        VM("duplicate", 2, 4, created_at=0),
        VM("duplicate", 2, 4, created_at=10),
    ]

    with pytest.raises(ValueError, match="Duplicate VM ID"):
        simulator.run_power_managed(vms, 0, 60)

def test_next_power_state_deadline_for_starting_server():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=5
        ),
    )

    server = simulator.servers[0]
    server.transition_power_state(ServerPowerState.OFF)

    assert simulator.power_state_controller.request_start(server)
    simulator.power_state_controller.startup_minutes[server.server_id] = 2

    assert simulator._next_power_state_deadline() == 3


def test_next_power_state_deadline_for_idle_server():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            idle_timeout_minutes=10
        ),
    )

    server = simulator.servers[0]
    simulator.power_state_controller.idle_minutes[server.server_id] = 4

    assert simulator._next_power_state_deadline() == 6


def test_next_power_state_deadline_without_pending_transitions():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    assert simulator._next_power_state_deadline() == 10


def test_power_managed_simulation_places_and_removes_vm():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    vm = VM(
        "vm-lifecycle",
        2,
        4,
        created_at=2,
        deleted_at=7,
    )

    result = simulator.run_power_managed(
        [vm],
        start_timestamp=0,
        end_timestamp=10,
    )

    assert result.total_vms == 1
    assert result.placed_vms == 1
    assert result.rejected_vm_ids == []
    assert result.simulation_duration_minutes == 10
    assert all(not server.vms for server in simulator.servers)


def test_power_managed_simulation_starts_server_asynchronously():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=5,
            idle_timeout_minutes=10,
        ),
    )

    for server in simulator.servers:
        server.transition_power_state(ServerPowerState.OFF)

    vms = [
        VM("vm-first", 2, 4, created_at=0),
        VM("vm-second", 2, 4, created_at=2),
    ]

    result = simulator.run_power_managed(
        vms,
        start_timestamp=0,
        end_timestamp=10,
    )

    assert result.placed_vms == 2
    assert result.rejected_vm_ids == []
    assert result.startup_count == 1
    assert result.startup_wait_minutes == pytest.approx(8.0)
    assert result.startup_energy_kwh == pytest.approx(
        217.0 * 5.0 / 60000.0
    )


def test_power_managed_simulation_shuts_down_idle_servers():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            idle_timeout_minutes=10,
        ),
    )

    result = simulator.run_power_managed(
        [],
        start_timestamp=0,
        end_timestamp=15,
    )

    assert result.total_vms == 0
    assert result.placed_vms == 0
    assert all(
        server.power_state == ServerPowerState.OFF
        for server in simulator.servers
    )


def test_power_managed_simulation_supports_seconds():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
    )

    vm = VM(
        "vm-seconds",
        2,
        4,
        created_at=60,
        deleted_at=180,
    )

    result = simulator.run_power_managed(
        [vm],
        start_timestamp=0,
        end_timestamp=300,
        timestamp_unit="seconds",
    )

    assert result.total_vms == 1
    assert result.placed_vms == 1
    assert result.simulation_duration_minutes == pytest.approx(5.0)
    assert all(not server.vms for server in simulator.servers)


def test_pending_vm_is_placed_after_capacity_becomes_available():
    rack = Rack("rack-retry")
    rack.add_server(
        Server(
            "server-retry",
            "rack-retry",
            total_vcpus=8,
            total_memory_gb=32,
        )
    )

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
    )

    vms = [
        VM("vm-occupying", 8, 32, created_at=0, deleted_at=5),
        VM("vm-pending", 8, 32, created_at=1, deleted_at=10),
    ]

    result = simulator.run_power_managed(
        vms,
        start_timestamp=0,
        end_timestamp=10,
    )

    assert result.placed_vms == 2
    assert result.rejected_vm_ids == []
    assert not simulator.servers[0].vms


def test_vm_expiring_during_startup_is_not_placed():
    rack = Rack("rack-expiry")
    server = Server(
        "server-expiry",
        "rack-expiry",
        total_vcpus=8,
        total_memory_gb=32,
    )
    server.transition_power_state(ServerPowerState.OFF)
    rack.add_server(server)

    simulator = ThermoPlaceSimulator(
        [rack],
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            startup_delay_minutes=5,
            idle_timeout_minutes=10,
        ),
    )

    vm = VM(
        "vm-expires",
        2,
        4,
        created_at=0,
        deleted_at=3,
    )

    result = simulator.run_power_managed(
        [vm],
        start_timestamp=0,
        end_timestamp=10,
    )

    assert result.placed_vms == 0
    assert result.rejected_vm_ids == ["vm-expires"]
    assert server.power_state == ServerPowerState.IDLE
    assert not server.vms
    assert result.startup_count == 1
    assert result.startup_wait_minutes == 0

def test_power_managed_energy_stops_after_idle_shutdown():
    simulator = ThermoPlaceSimulator(
        build_demo_racks(),
        power_management_enabled=True,
        power_state_config=PowerStateConfig(
            idle_timeout_minutes=10,
        ),
    )

    result = simulator.run_power_managed(
        [],
        start_timestamp=0,
        end_timestamp=15,
    )

    # Two servers consume 217 W each for the first 10 minutes.
    expected_energy = (
        2 * 217.0 * 10.0 / 60000.0
    )

    assert result.total_energy_kwh == pytest.approx(
        expected_energy
    )
    assert result.startup_energy_kwh == 0.0
    assert all(
        server.power_state == ServerPowerState.OFF
        for server in simulator.servers
    )