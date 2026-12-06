
"""Core data models for the ThermoPlace simulator."""

from dataclasses import dataclass, field
from enum import Enum
import math

class ServerPowerState(Enum):
    """Possible power states of a physical server."""

    ACTIVE = "active"
    IDLE = "idle"
    STARTING = "starting"
    OFF = "off"

@dataclass
class VM:
    """A virtual machine and its resource requirements."""

    vm_id: str
    vcpus: int
    memory_gb: float
    cpu_utilization: float = 0.0
    created_at: int | None = None
    deleted_at: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.vcpus) or self.vcpus <= 0:
            raise ValueError("VM vCPUs must be finite and greater than zero.")
        if not math.isfinite(self.memory_gb) or self.memory_gb <= 0:
            raise ValueError("VM memory must be finite and greater than zero.")
        if (
            not math.isfinite(self.cpu_utilization)
            or not 0.0 <= self.cpu_utilization <= 100.0
        ):
            raise ValueError(
                "CPU utilization must be finite and between 0 and 100."
            )
        if self.created_at is not None and (
            not math.isfinite(self.created_at) or self.created_at < 0
        ):
            raise ValueError(
                "VM creation timestamp must be finite and non-negative."
            )
        if self.deleted_at is not None and (
            not math.isfinite(self.deleted_at) or self.deleted_at < 0
        ):
            raise ValueError(
                "VM deletion timestamp must be finite and non-negative."
            )
        if (
            self.created_at is not None
            and self.deleted_at is not None
            and self.deleted_at < self.created_at
        ):
            raise ValueError("VM deletion cannot precede VM creation.")

    @property
    def cpu_demand_vcpus(self) -> float:
        """Estimated active CPU demand, not allocated capacity."""
        return self.vcpus * self.cpu_utilization / 100.0

    def is_active_at(self, timestamp: int) -> bool:
        """Return whether the VM is active at a given trace timestamp."""
        if self.created_at is not None and timestamp < self.created_at:
            return False
        if self.deleted_at is not None and timestamp > self.deleted_at:
            return False
        return True


@dataclass
class Server:
    """A physical server hosting VMs."""

    server_id: str
    rack_id: str
    total_vcpus: int = 32
    total_memory_gb: float = 128.0
    ambient_temperature_c: float = 25.0
    temperature_c: float = 25.0
    warm_threshold_c: float = 28.0
    hot_threshold_c: float = 32.0
    vms: list[VM] = field(default_factory=list)
    power_state: ServerPowerState = ServerPowerState.IDLE

    def __post_init__(self) -> None:
        numeric_values = (
            self.total_vcpus,
            self.total_memory_gb,
            self.ambient_temperature_c,
            self.temperature_c,
            self.warm_threshold_c,
            self.hot_threshold_c,
        )
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("Server numeric values must all be finite.")

        if self.total_vcpus <= 0 or self.total_memory_gb <= 0:
            raise ValueError("Server capacities must be positive.")
        if self.temperature_c < self.ambient_temperature_c:
            raise ValueError(
                "Initial temperature cannot be below ambient temperature."
            )
        if self.warm_threshold_c >= self.hot_threshold_c:
            raise ValueError(
                "Warm threshold must be below hot threshold."
            )
        if not isinstance(self.power_state, ServerPowerState):
            raise ValueError("Invalid server power state.")

        self._validate_power_state_consistency(self.power_state)

    def _validate_power_state_consistency(
        self,
        state: ServerPowerState,
    ) -> None:
        """Ensure the server's VM allocation matches its power state."""

        if state == ServerPowerState.ACTIVE and not self.vms:
            raise ValueError(
                "An ACTIVE server must host at least one VM."
            )

        if state in {
            ServerPowerState.IDLE,
            ServerPowerState.STARTING,
            ServerPowerState.OFF,
        } and self.vms:
            raise ValueError(
                f"A {state.value.upper()} server cannot host VMs."
            )

    def transition_power_state(
        self,
        new_state: ServerPowerState,
    ) -> None:
        """Change server power state using permitted transitions."""

        allowed_transitions = {
            ServerPowerState.IDLE: {
                ServerPowerState.ACTIVE,
                ServerPowerState.OFF,
            },
            ServerPowerState.ACTIVE: {
                ServerPowerState.IDLE,
            },
            ServerPowerState.OFF: {
                ServerPowerState.STARTING,
            },
            ServerPowerState.STARTING: {
                ServerPowerState.IDLE,
            },
        }

        if new_state not in allowed_transitions[self.power_state]:
            raise ValueError(
                f"Invalid power-state transition: "
                f"{self.power_state.value} -> {new_state.value}"
            )

        if new_state == ServerPowerState.OFF and self.vms:
            raise ValueError(
                "Cannot turn off a server that still hosts VMs."
            )

        if new_state == ServerPowerState.ACTIVE and not self.vms:
            raise ValueError(
                "An ACTIVE server must host at least one VM."
            )

        self._validate_power_state_consistency(new_state)

        self.power_state = new_state


    @property
    def allocated_vcpus(self) -> int:
        return sum(vm.vcpus for vm in self.vms)

    @property
    def allocated_memory_gb(self) -> float:
        return sum(vm.memory_gb for vm in self.vms)

    @property
    def cpu_utilization(self) -> float:
        """Estimated percentage of total server CPU capacity in use."""
        demand = sum(vm.cpu_demand_vcpus for vm in self.vms)
        return min(100.0, 100.0 * demand / self.total_vcpus)

    @property
    def memory_utilization(self) -> float:
        return 100.0 * self.allocated_memory_gb / self.total_memory_gb

    @property
    def thermal_zone(self) -> str:
        """Classify the server using configurable temperature thresholds."""
        if self.temperature_c < self.warm_threshold_c:
            return "cool"
        if self.temperature_c < self.hot_threshold_c:
            return "warm"
        return "hot"

    def can_host(self, vm: VM) -> bool:
        """Check whether this powered-on server has capacity for a VM."""

        if self.power_state not in {
            ServerPowerState.IDLE,
            ServerPowerState.ACTIVE,
        }:
            return False

        return (
            self.allocated_vcpus + vm.vcpus <= self.total_vcpus
            and self.allocated_memory_gb + vm.memory_gb
            <= self.total_memory_gb
        )

    def place_vm(self, vm: VM) -> bool:
        """Place a VM if capacity permits; return whether it succeeded."""

        if any(existing.vm_id == vm.vm_id for existing in self.vms):
            raise ValueError(f"VM {vm.vm_id!r} is already on this server.")

        if not self.can_host(vm):
            return False

        self.vms.append(vm)

        if self.power_state == ServerPowerState.IDLE:
            self.transition_power_state(ServerPowerState.ACTIVE)

        return True

    def remove_vm(self, vm_id: str) -> bool:
        """Remove a VM by ID and release its allocated resources."""

        for index, vm in enumerate(self.vms):
            if vm.vm_id == vm_id:
                self.vms.pop(index)

                if (
                    not self.vms
                    and self.power_state == ServerPowerState.ACTIVE
                ):
                    self.transition_power_state(ServerPowerState.IDLE)

                return True

        return False


    def update_temperature(
        self,
        time_step_minutes: float = 5.0,
        cooling_rate: float = 0.08,
        heat_gain_c: float = 0.12,
        inlet_temperature_c: float | None = None,
    ) -> float:
        """Update modeled server temperature using an illustrative model."""
        if (
            not math.isfinite(time_step_minutes)
            or time_step_minutes <= 0
        ):
            raise ValueError(
                "Time step must be finite and positive."
            )

        if (
            not math.isfinite(cooling_rate)
            or not 0.0 <= cooling_rate <= 1.0
        ):
            raise ValueError(
                "Cooling rate must be finite and between 0 and 1."
            )

        if not math.isfinite(heat_gain_c) or heat_gain_c < 0:
            raise ValueError(
                "Heat gain must be finite and non-negative."
            )

        cooling_reference = (
            self.ambient_temperature_c
            if inlet_temperature_c is None
            else inlet_temperature_c
        )

        if (
            not math.isfinite(cooling_reference)
            or cooling_reference < self.ambient_temperature_c
        ):
            raise ValueError(
                "Inlet temperature must be finite and cannot be "
                "below server ambient temperature."
            )

        utilization_fraction = self.cpu_utilization / 100.0
        heat = heat_gain_c * utilization_fraction * time_step_minutes
        cooling = cooling_rate * (
            self.temperature_c - cooling_reference
        )

        self.temperature_c = max(
            self.ambient_temperature_c,
            self.temperature_c + heat - cooling,
        )
        return self.temperature_c



@dataclass
class Rack:
    """A rack containing servers and a modeled inlet temperature."""

    rack_id: str
    servers: list[Server] = field(default_factory=list)
    ambient_temperature_c: float = 25.0
    inlet_temperature_c: float = 25.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.ambient_temperature_c):
            raise ValueError("Rack ambient temperature must be finite.")
        if not math.isfinite(self.inlet_temperature_c):
            raise ValueError("Rack inlet temperature must be finite.")
        if self.inlet_temperature_c < self.ambient_temperature_c:
            raise ValueError(
                "Rack inlet temperature cannot be below ambient temperature."
            )

    def add_server(self, server: Server) -> None:
        if server.rack_id != self.rack_id:
            raise ValueError("Server rack ID does not match this rack.")
        if any(existing.server_id == server.server_id for existing in self.servers):
            raise ValueError(f"Duplicate server ID: {server.server_id}")
        self.servers.append(server)

    def update_inlet_temperature(
        self,
        time_step_minutes: float = 5.0,
        cooling_rate: float = 0.08,
        heat_gain_c: float = 0.02,
    ) -> float:
        """Update modeled rack inlet temperature from average server load."""
        if (
            not math.isfinite(time_step_minutes)
            or time_step_minutes <= 0
        ):
            raise ValueError(
                "Time step must be finite and positive."
            )

        if (
            not math.isfinite(cooling_rate)
            or not 0.0 <= cooling_rate <= 1.0
        ):
            raise ValueError(
                "Cooling rate must be finite and between 0 and 1."
            )

        if not math.isfinite(heat_gain_c) or heat_gain_c < 0:
            raise ValueError(
                "Heat gain must be finite and non-negative."
            )

        if self.servers:
            average_utilization = (
                sum(server.cpu_utilization for server in self.servers)
                / len(self.servers)
            ) / 100.0
        else:
            average_utilization = 0.0

        heat = heat_gain_c * average_utilization * time_step_minutes
        cooling = cooling_rate * (
            self.inlet_temperature_c - self.ambient_temperature_c
        )

        self.inlet_temperature_c = max(
            self.ambient_temperature_c,
            self.inlet_temperature_c + heat - cooling,
        )
        return self.inlet_temperature_c
