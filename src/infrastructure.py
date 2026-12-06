
"""Shared infrastructure configuration and thermal progression."""

import math
from dataclasses import dataclass

from src.models import Rack, Server, ServerPowerState


@dataclass(frozen=True)
class InfrastructureConfig:
    """Configurable simulated data-centre infrastructure."""

    servers_per_rack: tuple[int, ...] = (5, 5)
    server_vcpus: int = 32
    server_memory_gb: float = 128.0
    warm_threshold_c: float = 28.0
    hot_threshold_c: float = 32.0
    hotspot_threshold_c: float = 35.0
    server_heat_gain_c: float = 0.12
    server_cooling_rate: float = 0.08
    rack_heat_gain_c: float = 0.02
    rack_cooling_rate: float = 0.08
    thermal_step_minutes: float = 5.0
    rack_ambient_temperatures_c: tuple[float, ...] | None = None
    rack_inlet_temperatures_c: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        rack_count = len(self.servers_per_rack)

        if self.rack_ambient_temperatures_c is None:
            object.__setattr__(
               self,
               "rack_ambient_temperatures_c",
               (25.0,) * rack_count,
            )

        if self.rack_inlet_temperatures_c is None:
            object.__setattr__(
               self,
               "rack_inlet_temperatures_c",
               (25.0,) * rack_count,
            )

        scalar_values = (
            self.server_vcpus,
            self.server_memory_gb,
            self.warm_threshold_c,
            self.hot_threshold_c,
            self.hotspot_threshold_c,
            self.server_heat_gain_c,
            self.server_cooling_rate,
            self.rack_heat_gain_c,
            self.rack_cooling_rate,
            self.thermal_step_minutes,
        )

        if not all(math.isfinite(value) for value in scalar_values):
            raise ValueError(
                "Infrastructure numeric configuration values must be finite."
            )

        if rack_count < 2:
            raise ValueError("At least two racks are required.")

        if not all(math.isfinite(count) for count in self.servers_per_rack):
            raise ValueError("Server counts per rack must be finite.")

        if any(count <= 0 for count in self.servers_per_rack):
            raise ValueError("Each rack must contain at least one server.")

        if len(self.rack_ambient_temperatures_c) != rack_count:
            raise ValueError("Provide one ambient temperature per rack.")

        if len(self.rack_inlet_temperatures_c) != rack_count:
            raise ValueError("Provide one inlet temperature per rack.")

        rack_temperatures = (
            *self.rack_ambient_temperatures_c,
            *self.rack_inlet_temperatures_c,
        )
        if not all(math.isfinite(value) for value in rack_temperatures):
            raise ValueError("Rack temperatures must all be finite.")

        if self.server_vcpus <= 0 or self.server_memory_gb <= 0:
            raise ValueError("Server capacities must be positive.")

        for ambient, inlet in zip(
            self.rack_ambient_temperatures_c,
            self.rack_inlet_temperatures_c,
        ):
            if inlet < ambient:
                raise ValueError(
                    "Rack inlet temperature cannot be below ambient."
                )
        if self.warm_threshold_c >= self.hot_threshold_c:
            raise ValueError(
                "Warm threshold must be below hot threshold."
            )
        if self.hot_threshold_c >= self.hotspot_threshold_c:
            raise ValueError(
                "Hot threshold must be below hotspot threshold."
            )
        if self.server_heat_gain_c < 0 or self.rack_heat_gain_c < 0:
            raise ValueError("Heat-gain coefficients cannot be negative.")

        if not 0.0 <= self.server_cooling_rate <= 1.0:
            raise ValueError("Server cooling rate must be between 0 and 1.")

        if not 0.0 <= self.rack_cooling_rate <= 1.0:
            raise ValueError("Rack cooling rate must be between 0 and 1.")

        if self.thermal_step_minutes <= 0:
            raise ValueError("Thermal time step must be positive.")

    @property
    def rack_count(self) -> int:
        return len(self.servers_per_rack)

    @property
    def server_count(self) -> int:
        return sum(self.servers_per_rack)

    @property
    def total_vcpu_capacity(self) -> int:
        """Total vCPU capacity across all servers."""
        return self.server_count * self.server_vcpus

    @property
    def total_memory_capacity_gb(self) -> float:
        """Total memory capacity across all servers."""
        return self.server_count * self.server_memory_gb


def build_racks(config: InfrastructureConfig) -> list[Rack]:
    """Build a fresh rack and server topology."""

    racks = []
    server_number = 1

    for rack_index, server_count in enumerate(config.servers_per_rack):
        rack_id = f"rack-{rack_index + 1}"

        rack = Rack(
            rack_id=rack_id,
            ambient_temperature_c=(
                config.rack_ambient_temperatures_c[rack_index]
            ),
            inlet_temperature_c=(
                config.rack_inlet_temperatures_c[rack_index]
            ),
        )

        for _ in range(server_count):
            rack.add_server(
                Server(
                    server_id=f"server-{server_number:02d}",
                    rack_id=rack_id,
                    total_vcpus=config.server_vcpus,
                    total_memory_gb=config.server_memory_gb,
                    ambient_temperature_c=(
                        config.rack_ambient_temperatures_c[rack_index]
                    ),
                    temperature_c=(
                        config.rack_inlet_temperatures_c[rack_index]
                    ),
                    warm_threshold_c=config.warm_threshold_c,
                    hot_threshold_c=config.hot_threshold_c,
                )
            )
            server_number += 1

        racks.append(rack)

    return racks


def flatten_servers(racks: list[Rack]) -> list[Server]:
    """Return all servers in rack order."""

    return [
        server
        for rack in racks
        for server in rack.servers
    ]


def advance_thermal_model(
    racks: list[Rack],
    time_step_minutes: float | None = None,
    config: InfrastructureConfig | None = None,
) -> None:
    """Advance rack inlet and server temperatures using configured parameters."""

    step = (
        config.thermal_step_minutes
        if time_step_minutes is None and config is not None
        else 5.0 if time_step_minutes is None
        else time_step_minutes
    )

    for rack in racks:
        rack.update_inlet_temperature(
            time_step_minutes=step,
            cooling_rate=(
                config.rack_cooling_rate if config else 0.08
            ),
            heat_gain_c=(
                config.rack_heat_gain_c if config else 0.02
            ),
        )

        for server in rack.servers:
            if server.power_state == ServerPowerState.OFF:
                continue

            server.update_temperature(
                time_step_minutes=step,
                cooling_rate=(
                    config.server_cooling_rate if config else 0.08
                ),
                heat_gain_c=(
                    config.server_heat_gain_c if config else 0.12
                ),
                inlet_temperature_c=rack.inlet_temperature_c,
            )

def print_infrastructure_summary(config: InfrastructureConfig) -> None:
    """Print a summary of the configured data-centre infrastructure."""

    print("\n=== Infrastructure Configuration ===")
    print(f"Number of racks: {config.rack_count}")
    print(f"Number of servers: {config.server_count}")
    print(f"Servers per rack: {config.servers_per_rack}")
    print(f"vCPU capacity per server: {config.server_vcpus}")
    print(f"Memory capacity per server: {config.server_memory_gb:.1f} GB")
    print(f"Total vCPU capacity: {config.total_vcpu_capacity}")
    print(
        f"Total memory capacity: "
        f"{config.total_memory_capacity_gb:.1f} GB"
    )
    print(f"Warm threshold: {config.warm_threshold_c:.1f} °C")
    print(f"Hot threshold: {config.hot_threshold_c:.1f} °C")
    print(f"Thermal time step: {config.thermal_step_minutes:.1f} minutes")
    print("\nRack temperature configuration:")

    for index in range(config.rack_count):
        print(
            f"  Rack {index + 1}: "
            f"Ambient = {config.rack_ambient_temperatures_c[index]:.1f} °C, "
            f"Inlet = {config.rack_inlet_temperatures_c[index]:.1f} °C"
        )
