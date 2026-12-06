
"""Basic VM placement simulation for ThermoPlace."""

from dataclasses import dataclass, field
import math

from src.models import Rack, Server, ServerPowerState, VM

from src.infrastructure import InfrastructureConfig

from src.power_state_controller import (
    PowerStateConfig,
    ServerPowerStateController,
)

from src.energy_model import calculate_power_state_energy_kwh
from src.energy_model import calculate_energy_kwh

@dataclass
class SimulationResult:
    total_vms: int
    placed_vms: int
    rejected_vm_ids: list[str]
    server_count: int
    average_temperature_c: float
    hottest_server_temperature_c: float
    hotspot_count: int
    server_utilization_percent: dict[str, float] = field(default_factory=dict)
    total_energy_kwh: float = 0.0
    startup_energy_kwh: float = 0.0
    startup_count: int = 0
    startup_wait_minutes: float = 0.0
    simulation_duration_minutes: float = 0.0

def _timestamp_to_minutes(value: int, timestamp_unit: str) -> float:
    """Convert a source timestamp into minutes."""
    if timestamp_unit == "seconds":
        return value / 60.0

    if timestamp_unit == "minutes":
        return float(value)

    raise ValueError(
        "timestamp_unit must be either 'seconds' or 'minutes'."
    )

class ThermoPlaceSimulator:
    """Run a basic placement and thermal simulation."""

    def __init__(
        self,
        racks: list[Rack],
        hotspot_threshold_c: float = 35.0,
        infrastructure_config: InfrastructureConfig | None = None,
        power_management_enabled: bool = False,
        power_state_config: PowerStateConfig | None = None,
    ) -> None:
        if not racks:
            raise ValueError("At least one rack is required.")
        if hotspot_threshold_c <= 0:
            raise ValueError("Hotspot threshold must be positive.")

        self.racks = racks
        self.hotspot_threshold_c = hotspot_threshold_c
        self.infrastructure_config = infrastructure_config
        self.power_management_enabled = power_management_enabled
        self.power_state_controller = (
            ServerPowerStateController(power_state_config)
            if power_management_enabled
            else None
        )

        server_ids = [
            server.server_id
            for rack in racks
            for server in rack.servers
        ]
        if len(server_ids) != len(set(server_ids)):
            raise ValueError("Server IDs must be unique across all racks.")

    @property
    def servers(self) -> list[Server]:
        return [server for rack in self.racks for server in rack.servers]

    def place_first_fit(self, vms: list[VM]) -> list[str]:
        """Place VMs in input order and return IDs that could not be placed."""
        rejected = []
        seen_vm_ids = set()

        for vm in vms:
            if vm.vm_id in seen_vm_ids:
                raise ValueError(f"Duplicate VM ID in workload: {vm.vm_id}")
            seen_vm_ids.add(vm.vm_id)

            placed = False
            for server in self.servers:
                if server.place_vm(vm):
                    placed = True
                    break

            if not placed:
                rejected.append(vm.vm_id)

        return rejected

    def calculate_interval_energy(
    self,
    time_step_minutes: float | None = None,
    ) -> float:
        """Calculate IT energy for all servers during one interval."""

        if not self.power_management_enabled:
            raise RuntimeError(
                "Power management must be enabled to calculate power-state energy."
            )

        step = (
            time_step_minutes
            if time_step_minutes is not None
            else (
                self.infrastructure_config.thermal_step_minutes
                if self.infrastructure_config is not None
                else 5.0
            )
        )

        return calculate_power_state_energy_kwh(
            self.servers,
            time_step_minutes=step,
        )

    def advance_power_managed_interval(
        self,
        time_step_minutes: float | None = None,
    ) -> float:
        """Advance energy, thermal conditions, and server power states."""

        if not self.power_management_enabled:
            raise RuntimeError(
                "Power management is not enabled."
            )

        if self.power_state_controller is None:
             raise RuntimeError(
                "Power-state controller is unavailable."
            )

        step = (
            time_step_minutes
            if time_step_minutes is not None
            else (
                self.infrastructure_config.thermal_step_minutes
                if self.infrastructure_config is not None
                else 5.0
            )
        )

        energy = self.calculate_interval_energy(step)

        self.advance_thermal_model(step)

        self.power_state_controller.advance_time(
            self.servers,
            step,
        )

        return energy

    def start_server_for_vm(self, vm: VM) -> tuple[Server | None, float, float]:
        """Start an OFF server that can accommodate the VM.

        Returns:
             (server, startup_energy_kwh, startup_wait_minutes)
        """

        if not self.power_management_enabled:
            raise RuntimeError("Power management is not enabled.")

        if self.power_state_controller is None:
            raise RuntimeError("Power-state controller is unavailable.")

        step = (
            self.infrastructure_config.thermal_step_minutes
            if self.infrastructure_config is not None
            else 5.0
        )

        for server in self.servers:
            if server.power_state != ServerPowerState.OFF:
                continue

            if (
                vm.vcpus > server.total_vcpus
                or vm.memory_gb > server.total_memory_gb
            ):
                continue

            if not self.power_state_controller.request_start(server):
                continue

            startup_energy = 0.0
            startup_wait = 0.0

            while server.power_state == ServerPowerState.STARTING:
                remaining_startup_minutes = (
                    self.power_state_controller.config.startup_delay_minutes
                    - self.power_state_controller.startup_minutes.get(
                        server.server_id,
                        0.0,
                    )
                )

                startup_interval_minutes = min(
                    step,
                    remaining_startup_minutes,
                )

                startup_energy += self.advance_power_managed_interval(
                    startup_interval_minutes
                )

                startup_wait += startup_interval_minutes

            return server, startup_energy, startup_wait

        return None, 0.0, 0.0

    def place_vm_power_managed(
        self,
        vm: VM,
    ) -> tuple[Server | None, float, float]:
        """Place a VM, starting an OFF server when necessary.

        Returns:
            (server, startup_energy_kwh, startup_wait_minutes)
        """

        if not self.power_management_enabled:
            raise RuntimeError("Power management is not enabled.")

        # Prefer servers that are already available.
        for server in self.servers:
            if server.place_vm(vm):
                return server, 0.0, 0.0

        # No existing server can host the VM.
        server, startup_energy, startup_wait = (
            self.start_server_for_vm(vm)
        )

        if server is None:
            return None, 0.0, 0.0

        # The server should now be IDLE and ready for placement.
        if not server.place_vm(vm):
            raise RuntimeError(
                f"Failed to place VM {vm.vm_id} after server startup."
            )

        return server, startup_energy, startup_wait

    def advance_thermal_model(
        self,
        time_step_minutes: float | None = None,
    ) -> None:
        """Advance rack and server temperatures using configured parameters."""

        config = self.infrastructure_config

        step = (
            config.thermal_step_minutes
            if time_step_minutes is None and config is not None
            else 5.0 if time_step_minutes is None
            else time_step_minutes
        )

        for rack in self.racks:
            rack.update_inlet_temperature(
                time_step_minutes=step,
                cooling_rate=config.rack_cooling_rate if config else 0.08,
                heat_gain_c=config.rack_heat_gain_c if config else 0.02,
            )

            for server in rack.servers:
                if server.power_state == ServerPowerState.OFF:
                    continue

                server.update_temperature(
                    time_step_minutes=step,
                    cooling_rate=config.server_cooling_rate if config else 0.08,
                    heat_gain_c=config.server_heat_gain_c if config else 0.12,
                    inlet_temperature_c=rack.inlet_temperature_c,
                )

    def _next_power_state_deadline(self) -> float | None:
        """Return minutes until the next startup or idle transition."""

        controller = self.power_state_controller

        if controller is None:
            return None

        deadlines = []

        for server in self.servers:
            server_id = server.server_id

            if server.power_state == ServerPowerState.STARTING:
                elapsed = controller.startup_minutes.get(
                    server_id, 0.0
                )
                remaining = (
                    controller.config.startup_delay_minutes - elapsed
                )
                deadlines.append(max(0.0, remaining))

            elif server.power_state == ServerPowerState.IDLE:
                elapsed = controller.idle_minutes.get(
                    server_id, 0.0
                )
                remaining = (
                    controller.config.idle_timeout_minutes - elapsed
                )
                deadlines.append(max(0.0, remaining))

        return min(deadlines) if deadlines else None


    def run_power_managed(
        self,
        vms: list[VM],
        start_timestamp: int,
        end_timestamp: int,
        timestamp_unit: str = "minutes",
    ) -> SimulationResult:
        """Run an event-driven simulation with server power management."""

        if not self.power_management_enabled:
            raise RuntimeError(
                "Power management must be enabled for this simulation."
            )

        controller = self.power_state_controller
        if controller is None:
            raise RuntimeError("Power-state controller is unavailable.")

        if (
            not isinstance(start_timestamp, int)
            or isinstance(start_timestamp, bool)
        ):
            raise ValueError("Start timestamp must be an integer.")

        if (
            not isinstance(end_timestamp, int)
            or isinstance(end_timestamp, bool)
        ):
            raise ValueError("End timestamp must be an integer.")

        if start_timestamp < 0:
            raise ValueError("Start timestamp cannot be negative.")

        if end_timestamp <= start_timestamp:
            raise ValueError(
                "End timestamp must be greater than start timestamp."
            )

        start = _timestamp_to_minutes(start_timestamp, timestamp_unit)
        end = _timestamp_to_minutes(end_timestamp, timestamp_unit)

        thermal_step = (
            self.infrastructure_config.thermal_step_minutes
            if self.infrastructure_config is not None
            else 5.0
        )

        if not math.isfinite(thermal_step) or thermal_step <= 0:
            raise ValueError("Thermal step must be finite and positive.")

        # Require a clean initial simulation state.
        for server in self.servers:
            if server.vms or server.power_state in (
                ServerPowerState.ACTIVE,
                ServerPowerState.STARTING,
            ):
                raise ValueError(
                    "Power-managed simulation requires empty servers "
                    "that are IDLE or OFF at the start."
                )

        controller.idle_minutes.clear()
        controller.startup_minutes.clear()

        # Validate IDs and timestamps, then retain VMs overlapping
        # the simulation horizon.
        seen_vm_ids = set()
        workload = []
        vm_times = {}

        for vm in vms:
            if vm.vm_id in seen_vm_ids:
                raise ValueError(
                    f"Duplicate VM ID in workload: {vm.vm_id}"
                )
            seen_vm_ids.add(vm.vm_id)

            for timestamp in (vm.created_at, vm.deleted_at):
                if timestamp is not None and (
                    not isinstance(timestamp, int)
                    or isinstance(timestamp, bool)
                ):
                    raise ValueError(
                        f"VM {vm.vm_id} timestamps must be integers."
                    )

            created = (
                start
                if vm.created_at is None
                else _timestamp_to_minutes(
                    vm.created_at, timestamp_unit
                )
            )
            deleted = (
                end
                if vm.deleted_at is None
                else _timestamp_to_minutes(
                    vm.deleted_at, timestamp_unit
                )
            )

            if deleted <= created:
                continue

            if created >= end or deleted <= start:
                continue

            workload.append(vm)
            vm_times[vm.vm_id] = (created, deleted)

        # Arrival events are sorted by timestamp and then input order.
        arrivals = sorted(
            (
                (max(start, vm_times[vm.vm_id][0]), index, vm)
                for index, vm in enumerate(workload)
            ),
            key=lambda item: (item[0], item[1]),
        )

        arrival_index = 0

        # Pending VMs are waiting for a placement opportunity.
        pending = []

        # Reservations prevent overcommitting a server during startup.
        reservations = {
            server.server_id: []
            for server in self.servers
        }

        placed_ids = set()
        startup_count = 0
        startup_energy = 0.0
        total_energy = 0.0
        startup_wait = 0.0

        def is_active(vm: VM, timestamp: float) -> bool:
            created, deleted = vm_times[vm.vm_id]
            return created <= timestamp < deleted

        def has_reserved_capacity(
            server: Server,
            vm: VM,
        ) -> bool:
            reserved = reservations[server.server_id]

            used_vcpus = sum(item[0].vcpus for item in reserved)
            used_memory = sum(item[0].memory_gb for item in reserved)

            current_vcpus = sum(item.vcpus for item in server.vms)
            current_memory = sum(item.memory_gb for item in server.vms)

            return (
                current_vcpus + used_vcpus + vm.vcpus
                <= server.total_vcpus
                and current_memory + used_memory + vm.memory_gb
                <= server.total_memory_gb
            )

        def attempt_pending(timestamp: float) -> None:
            """Place pending VMs or reserve capacity on starting servers."""
            nonlocal startup_count

            remaining = []

            for vm, arrival_time in pending:
                if not is_active(vm, timestamp):
                    continue

                # First prefer servers that are already available.
                placed = False

                for server in self.servers:
                    if server.power_state not in (
                        ServerPowerState.IDLE,
                        ServerPowerState.ACTIVE,
                    ):
                        continue

                    if server.place_vm(vm):
                        placed_ids.add(vm.vm_id)
                        placed = True
                        break

                if placed:
                    continue

                # Reuse capacity reserved on a server already starting.
                for server in self.servers:
                    if server.power_state != ServerPowerState.STARTING:
                        continue

                    if has_reserved_capacity(server, vm):
                        reservations[server.server_id].append(
                            (vm, arrival_time)
                        )
                        placed = True
                        break

                if placed:
                    continue

                # Start an OFF server if it can accommodate this VM.
                for server in self.servers:
                    if server.power_state != ServerPowerState.OFF:
                        continue

                    if (
                        vm.vcpus > server.total_vcpus
                        or vm.memory_gb > server.total_memory_gb
                    ):
                        continue

                    if controller.request_start(server):
                        reservations[server.server_id].append(
                            (vm, arrival_time)
                        )
                        startup_count += 1
                        placed = True
                        break

                if placed:
                    continue

                # Reject only if no individual server could ever
                # accommodate this VM. Otherwise, retry after events.
                possible_server = any(
                    vm.vcpus <= server.total_vcpus
                    and vm.memory_gb <= server.total_memory_gb
                    for server in self.servers
                )

                if possible_server:
                    remaining.append((vm, arrival_time))

            pending[:] = remaining

        def process_events(timestamp: float) -> None:
            """Process departures, startup completions and arrivals."""
            nonlocal arrival_index, startup_wait

            # Remove VMs whose departure time has been reached.
            for server in self.servers:
                for vm in list(server.vms):
                    _, deleted = vm_times[vm.vm_id]

                    if deleted <= timestamp:
                        server.remove_vm(vm.vm_id)

            # Remove expired reservations and complete valid ones
            # when their server has finished starting.
            for server in self.servers:
                reserved = reservations[server.server_id]

                if server.power_state == ServerPowerState.STARTING:
                    reserved[:] = [
                        item for item in reserved
                        if is_active(item[0], timestamp)
                    ]
                    continue

                if server.power_state not in (
                    ServerPowerState.IDLE,
                    ServerPowerState.ACTIVE,
                ):
                    reserved.clear()
                    continue

                for vm, arrival_time in reserved:
                    if not is_active(vm, timestamp):
                        continue

                    if server.place_vm(vm):
                        placed_ids.add(vm.vm_id)
                        startup_wait += max(
                            0.0, timestamp - arrival_time
                        )

                reserved.clear()

            # Add VMs arriving at this event boundary.
            while (
                arrival_index < len(arrivals)
                and arrivals[arrival_index][0] <= timestamp + 1e-9
            ):
                arrival_time, _, vm = arrivals[arrival_index]
                pending.append((vm, arrival_time))
                arrival_index += 1

            # Retry all waiting VMs after processing the event.
            attempt_pending(timestamp)

        # Process VMs already active at the beginning of the horizon.
        process_events(start)

        current = start

        while current < end - 1e-9:
            next_time = min(end, current + thermal_step)

            # Do not step past the next VM arrival or departure.
            if arrival_index < len(arrivals):
                next_time = min(
                    next_time,
                    arrivals[arrival_index][0],
                )

            for vm in workload:
                _, deleted = vm_times[vm.vm_id]

                if current + 1e-9 < deleted < next_time:
                    next_time = deleted

            # Respect exact startup and idle-shutdown deadlines.
            deadline = self._next_power_state_deadline()

            if deadline is not None and deadline > 1e-9:
                next_time = min(next_time, current + deadline)

            step = next_time - current

            if step <= 1e-9:
                process_events(current)
                continue

            # Energy during this interval uses the states at its start.
            total_energy += calculate_power_state_energy_kwh(
                self.servers,
                time_step_minutes=step,
            )

            starting_servers = sum(
                server.power_state == ServerPowerState.STARTING
                for server in self.servers
            )

            startup_energy += (
                calculate_energy_kwh(217.0, step)
                * starting_servers
            )

            # Advance the physical-model approximation and timers.
            self.advance_thermal_model(step)
            controller.advance_time(self.servers, step)

            current = next_time

            # Process everything occurring at the new boundary.
            process_events(current)

        temperatures = [
            server.temperature_c for server in self.servers
        ]

        average_temp = (
            sum(temperatures) / len(temperatures)
            if temperatures else 0.0
        )

        hottest_temp = max(temperatures, default=0.0)

        rejected = [
            vm.vm_id
            for vm in workload
            if vm.vm_id not in placed_ids
        ]

        return SimulationResult(
            total_vms=len(workload),
            placed_vms=len(placed_ids),
            rejected_vm_ids=rejected,
            server_count=len(self.servers),
            average_temperature_c=average_temp,
            hottest_server_temperature_c=hottest_temp,
            hotspot_count=sum(
                temp >= self.hotspot_threshold_c
                for temp in temperatures
            ),
            server_utilization_percent={
                server.server_id: server.cpu_utilization
                for server in self.servers
            },
            total_energy_kwh=total_energy,
            startup_energy_kwh=startup_energy,
            startup_count=startup_count,
            startup_wait_minutes=startup_wait,
            simulation_duration_minutes=end - start,
        )


    def run(self, vms: list[VM]) -> SimulationResult:
        """Place the workload, advance one thermal step, and summarize."""
        rejected = self.place_first_fit(vms)
        self.advance_thermal_model()

        servers = self.servers
        temperatures = [server.temperature_c for server in servers]

        average_temp = (
            sum(temperatures) / len(temperatures) if temperatures else 0.0
        )
        hottest_temp = max(temperatures, default=0.0)

        return SimulationResult(
            total_vms=len(vms),
            placed_vms=len(vms) - len(rejected),
            rejected_vm_ids=rejected,
            server_count=len(servers),
            average_temperature_c=average_temp,
            hottest_server_temperature_c=hottest_temp,
            hotspot_count=sum(
                temp >= self.hotspot_threshold_c for temp in temperatures
            ),
            server_utilization_percent={
                server.server_id: server.cpu_utilization for server in servers
            },
        )


def build_demo_racks() -> list[Rack]:
    """Build a small example infrastructure for the first smoke test."""
    rack = Rack(rack_id="rack-1")
    rack.add_server(
        Server(
            server_id="server-1",
            rack_id="rack-1",
            total_vcpus=8,
            total_memory_gb=32,
        )
    )
    rack.add_server(
        Server(
            server_id="server-2",
            rack_id="rack-1",
            total_vcpus=8,
            total_memory_gb=32,
        )
    )
    return [rack]


if __name__ == "__main__":
    example_vms = [
        VM("vm-1", vcpus=2, memory_gb=4, cpu_utilization=65),
        VM("vm-2", vcpus=4, memory_gb=8, cpu_utilization=80),
        VM("vm-3", vcpus=4, memory_gb=16, cpu_utilization=35),
        VM("vm-4", vcpus=8, memory_gb=16, cpu_utilization=90),
    ]

    simulator = ThermoPlaceSimulator(build_demo_racks())
    result = simulator.run(example_vms)

    print("=== ThermoPlace demo ===")
    print(f"VMs requested: {result.total_vms}")
    print(f"VMs placed: {result.placed_vms}")
    print(f"VMs rejected: {result.rejected_vm_ids}")
    print(f"Average modeled temperature: {result.average_temperature_c:.2f} °C")
    print(
        "Hottest modeled server: "
        f"{result.hottest_server_temperature_c:.2f} °C"
    )
    print(f"Hotspots: {result.hotspot_count}")
    print(f"CPU utilization: {result.server_utilization_percent}")
