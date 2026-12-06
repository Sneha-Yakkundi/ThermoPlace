"""Tests for server power-state management."""

import pytest

from src.models import Server, ServerPowerState, VM
from src.power_state_controller import (
    PowerStateConfig,
    ServerPowerStateController,
)


def test_idle_server_shuts_down_after_timeout():
    server = Server("S1", "R1")
    controller = ServerPowerStateController(
        PowerStateConfig(idle_timeout_minutes=10)
    )

    controller.advance_time([server], 5)

    assert server.power_state == ServerPowerState.IDLE

    controller.advance_time([server], 5)

    assert server.power_state == ServerPowerState.OFF


def test_off_server_starts_and_becomes_idle_after_startup_delay():
    server = Server("S1", "R1")
    server.transition_power_state(ServerPowerState.OFF)

    controller = ServerPowerStateController(
        PowerStateConfig(startup_delay_minutes=5)
    )

    assert controller.request_start(server) is True
    assert server.power_state == ServerPowerState.STARTING

    controller.advance_time([server], 5)

    assert server.power_state == ServerPowerState.IDLE


def test_active_server_is_not_shut_down():
    server = Server("S1", "R1")
    server.place_vm(VM("VM1", 2, 4))

    controller = ServerPowerStateController(
        PowerStateConfig(idle_timeout_minutes=5)
    )

    controller.advance_time([server], 10)

    assert server.power_state == ServerPowerState.ACTIVE


def test_request_start_returns_false_for_non_off_server():
    server = Server("S1", "R1")
    controller = ServerPowerStateController()

    assert controller.request_start(server) is False
    assert server.power_state == ServerPowerState.IDLE


def test_power_state_config_rejects_non_positive_values():
    with pytest.raises(ValueError):
        PowerStateConfig(idle_timeout_minutes=0)

    with pytest.raises(ValueError):
        PowerStateConfig(startup_delay_minutes=-1)


def test_controller_rejects_non_positive_time_step():
    server = Server("S1", "R1")
    controller = ServerPowerStateController()

    with pytest.raises(ValueError):
        controller.advance_time([server], 0)

def test_idle_timer_resets_when_server_becomes_active():
    server = Server("S1", "R1")
    controller = ServerPowerStateController(
        PowerStateConfig(idle_timeout_minutes=10)
    )

    controller.advance_time([server], 5)

    server.place_vm(VM("VM1", 2, 4))
    controller.advance_time([server], 5)

    assert server.power_state == ServerPowerState.ACTIVE

    server.remove_vm("VM1")
    controller.advance_time([server], 5)

    assert server.power_state == ServerPowerState.IDLE


def test_startup_timer_is_cleared_after_server_becomes_idle():
    server = Server("S1", "R1")
    server.transition_power_state(ServerPowerState.OFF)

    controller = ServerPowerStateController(
        PowerStateConfig(startup_delay_minutes=5)
    )

    assert controller.request_start(server) is True

    controller.advance_time([server], 5)

    assert server.power_state == ServerPowerState.IDLE
    assert server.server_id not in controller.startup_minutes

    server.place_vm(VM("VM1", 2, 4))
    controller.advance_time([server], 10)

    assert server.power_state == ServerPowerState.ACTIVE

def test_off_server_cannot_host_vm():
    server = Server("S1", "R1")
    server.transition_power_state(ServerPowerState.OFF)

    vm = VM("VM1", 2, 4)

    assert server.can_host(vm) is False
    assert server.place_vm(vm) is False

    assert server.power_state == ServerPowerState.OFF
    assert len(server.vms) == 0

@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_idle_timeout_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        PowerStateConfig(idle_timeout_minutes=value)


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), 0, -1],
)
def test_startup_delay_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        PowerStateConfig(startup_delay_minutes=value)