
import pytest

from src.energy_model import (
    estimate_server_power,
    calculate_energy_kwh,
    calculate_total_energy_kwh,
    calculate_power_state_energy_kwh,
    calculate_facility_energy_kwh,
    calculate_facility_overhead_kwh,
)
from src.models import Server, ServerPowerState, VM


def test_dell_idle_power():
    assert estimate_server_power(0) == 217.0


def test_dell_maximum_power():
    assert estimate_server_power(100) == 783.0


def test_dell_intermediate_power():
    assert estimate_server_power(50) == 412.0


def test_power_interpolation():
    assert estimate_server_power(25) == 333.0


def test_invalid_cpu_utilization():
    with pytest.raises(ValueError):
        estimate_server_power(110)


def test_energy_calculation():
    assert calculate_energy_kwh(412, 5) == pytest.approx(0.0343333333)


def test_invalid_power():
    with pytest.raises(ValueError):
        calculate_energy_kwh(-10)


def test_invalid_time_interval():
    with pytest.raises(ValueError):
        calculate_energy_kwh(412, 0)


def test_total_energy_for_ten_idle_servers():
    servers = [
        Server(server_id=f"S{i}", rack_id="R1")
        for i in range(10)
    ]

    expected_energy = (10 * 217 * 5) / 60000

    assert calculate_total_energy_kwh(servers) == pytest.approx(
        expected_energy
    )


from src.energy_model import (
    calculate_facility_energy_kwh,
    calculate_facility_overhead_kwh,
)


def test_facility_energy_with_pue():
    assert calculate_facility_energy_kwh(20, 1.5) == pytest.approx(30.0)


def test_facility_overhead_with_pue():
    assert calculate_facility_overhead_kwh(20, 1.5) == pytest.approx(10.0)


def test_invalid_pue():
    with pytest.raises(ValueError):
        calculate_facility_energy_kwh(20, 0.8)


def test_negative_it_energy():
    with pytest.raises(ValueError):
        calculate_facility_energy_kwh(-20, 1.5)


def test_power_state_energy_for_idle_server():
    server = Server("S1", "R1")

    expected = (217 * 5) / 60000

    assert calculate_power_state_energy_kwh([server]) == pytest.approx(
        expected
    )


def test_power_state_energy_for_off_server():
    server = Server("S2", "R1")
    server.transition_power_state(ServerPowerState.OFF)

    assert calculate_power_state_energy_kwh([server]) == 0.0


def test_power_state_energy_for_active_server():
    server = Server("S3", "R1")
    server.place_vm(VM("VM2", 16, 32, cpu_utilization=100))

    expected = (412 * 5) / 60000

    assert calculate_power_state_energy_kwh(
        [server]
    ) == pytest.approx(expected)


def test_power_state_energy_for_starting_server():
    server = Server("S4", "R1")
    server.transition_power_state(ServerPowerState.OFF)
    server.transition_power_state(ServerPowerState.STARTING)

    expected = (217 * 5) / 60000

    assert calculate_power_state_energy_kwh([server]) == pytest.approx(
        expected
    )


def test_power_state_energy_mixed_servers():
    active = Server("S5", "R1")
    active.place_vm(VM("VM2", 16, 32, cpu_utilization=100))

    idle = Server("S6", "R1")

    off = Server("S7", "R1")
    off.transition_power_state(ServerPowerState.OFF)

    expected = ((412 + 217) * 5) / 60000

    assert calculate_power_state_energy_kwh(
        [active, idle, off]
    ) == pytest.approx(expected)

def test_original_energy_model_ignores_power_state():
    server = Server("S8", "R1")
    server.transition_power_state(ServerPowerState.OFF)

    original_energy = calculate_total_energy_kwh([server])
    power_state_energy = calculate_power_state_energy_kwh([server])

    expected_idle_energy = (217 * 5) / 60000

    assert original_energy == pytest.approx(expected_idle_energy)
    assert power_state_energy == 0.0

@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_energy_rejects_non_finite_power(value):
    with pytest.raises(ValueError):
        calculate_energy_kwh(value, 5.0)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_energy_rejects_invalid_time_step(value):
    with pytest.raises(ValueError):
        calculate_energy_kwh(217.0, value)

@pytest.mark.parametrize(
    "energy",
    [float("nan"), float("inf"), float("-inf"), -1],
)
def test_facility_energy_rejects_invalid_it_energy(energy):
    with pytest.raises(ValueError):
        calculate_facility_energy_kwh(energy, 1.5)


@pytest.mark.parametrize(
    "pue",
    [float("nan"), float("inf"), float("-inf"), 0.9],
)
def test_facility_energy_rejects_invalid_pue(pue):
    with pytest.raises(ValueError):
        calculate_facility_energy_kwh(100.0, pue)


@pytest.mark.parametrize(
    "energy",
    [float("nan"), float("inf"), float("-inf"), -1],
)
def test_facility_overhead_rejects_invalid_it_energy(energy):
    with pytest.raises(ValueError):
        calculate_facility_overhead_kwh(energy, 1.5)


@pytest.mark.parametrize(
    "pue",
    [float("nan"), float("inf"), float("-inf"), 0.9],
)
def test_facility_overhead_rejects_invalid_pue(pue):
    with pytest.raises(ValueError):
        calculate_facility_overhead_kwh(100.0, pue)