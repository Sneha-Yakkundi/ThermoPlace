
"""Tabular Q-Learning scheduler for thermal-aware VM placement."""

from dataclasses import dataclass
import math
import random

from src.models import Rack, Server, VM



@dataclass
class QLearningConfig:
    learning_rate: float = 0.15
    discount_factor: float = 0.90
    epsilon: float = 0.20

    temperature_weight: float = 0.50
    utilization_weight: float = 0.30
    balance_weight: float = 0.20
    fragmentation_weight: float = 0.20
    consolidation_weight: float = 0.0

    warm_temperature_c: float = 28.0
    hot_temperature_c: float = 32.0
    hotspot_temperature_c: float = 35.0

    def __post_init__(self):
        bounded_parameters = {
            "Learning rate": self.learning_rate,
            "Discount factor": self.discount_factor,
            "Epsilon": self.epsilon,
        }

        for name, value in bounded_parameters.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not (
                    0.0 < value <= 1.0
                    if name == "Learning rate"
                    else 0.0 <= value <= 1.0
                )
            ):
                raise ValueError(
                    f"{name} must be a finite number between 0 and 1."
                )

        weights = {
            "Temperature weight": self.temperature_weight,
            "Utilization weight": self.utilization_weight,
            "Balance weight": self.balance_weight,
            "Fragmentation weight": self.fragmentation_weight,
            "Consolidation weight": self.consolidation_weight,
        }

        for name, value in weights.items():
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a finite non-negative number."
                )

        thresholds = (
            self.warm_temperature_c,
            self.hot_temperature_c,
            self.hotspot_temperature_c,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in thresholds
        ):
            raise ValueError(
                "Temperature thresholds must be finite numbers."
            )

        if not (
            self.warm_temperature_c
            < self.hot_temperature_c
            < self.hotspot_temperature_c
        ):
            raise ValueError(
                "Temperature thresholds must be strictly increasing."
            )



class QLearningScheduler:

    def __init__(
        self,
        config: QLearningConfig | None = None,
        seed: int = 42,
    ):
        self.config = config or QLearningConfig()
        self.rng = random.Random(seed)

        # Maps each state to the Q-values of its server actions.
        self.q_table: dict[tuple, dict[str, float]] = {}

    @staticmethod
    def _rack_for_server(
        server: Server,
        racks: list[Rack] | None,
    ) -> Rack | None:
        """Find the rack associated with a server."""
        if racks is None:
            return None

        matches = [
            rack for rack in racks
            if rack.rack_id == server.rack_id
        ]

        if len(matches) > 1:
            raise ValueError(
                f"Duplicate rack ID found: {server.rack_id}"
            )

        return matches[0] if matches else None


    @staticmethod
    def state(
        vm: VM,
        servers: list[Server],
        racks: list[Rack] | None = None,
        candidate_server: Server | None = None,
    ) -> tuple:
        """Build a state using resource usage and relative and absolute temperatures."""

        if not servers:
            raise ValueError("At least one server is required.")

        vm_cpu_bucket = min(4, int(vm.cpu_demand_vcpus))
        vm_memory_bucket = min(4, int(vm.memory_gb // 8))

        average_cpu = sum(
            server.cpu_utilization for server in servers
        ) / len(servers)

        average_memory = sum(
            server.memory_utilization for server in servers
        ) / len(servers)

        average_temperature_rise = sum(
            max(
                0,
                server.temperature_c - server.ambient_temperature_c,
            )
            for server in servers
        ) / len(servers)

        average_absolute_temperature = sum(
            server.temperature_c for server in servers
        ) / len(servers)

        cpu_bucket = min(4, int(average_cpu // 20))
        memory_bucket = min(4, int(average_memory // 20))

        temperature_bucket = min(
            4,
            int(average_temperature_rise // 2),
        )

        absolute_temperature_bucket = int(
            average_absolute_temperature // 2
        )

        if racks:
            average_rack_inlet_rise = sum(
                max(
                    0,
                    rack.inlet_temperature_c - rack.ambient_temperature_c,
                )
                for rack in racks
            ) / len(racks)

            average_absolute_rack_temperature = sum(
                rack.inlet_temperature_c for rack in racks
            ) / len(racks)
        else:
            average_rack_inlet_rise = 0.0
            average_absolute_rack_temperature = 0.0

        rack_temperature_bucket = min(
            4,
            int(average_rack_inlet_rise // 2),
        )

        absolute_rack_temperature_bucket = int(
            average_absolute_rack_temperature // 2
        )

        candidate_rack_temperature_bucket = 0
        candidate_server_temperature_rise_bucket = 0
        candidate_server_absolute_temperature_bucket = 0
        candidate_vcpu_allocation_bucket = 0
        candidate_memory_allocation_bucket = 0

        if candidate_server is not None:
            candidate_server_temperature_rise = max(
                0,
                candidate_server.temperature_c
                - candidate_server.ambient_temperature_c,
            )

            candidate_server_temperature_rise_bucket = min(
                10,
                int(candidate_server_temperature_rise // 2),
            )

            candidate_server_absolute_temperature_bucket = int(
                candidate_server.temperature_c // 2
            )

            candidate_rack = QLearningScheduler._rack_for_server(
                candidate_server,
                racks,
            )

            vcpu_allocation_percent = (
                100.0
                * candidate_server.allocated_vcpus
                / candidate_server.total_vcpus
            )

            memory_allocation_percent = (
                100.0
                * candidate_server.allocated_memory_gb
                / candidate_server.total_memory_gb
            )

            candidate_vcpu_allocation_bucket = min(
                4,
                int(vcpu_allocation_percent // 20),
            )

            candidate_memory_allocation_bucket = min(
                4,
                int(memory_allocation_percent // 20),
            )

            if candidate_rack is not None:
                candidate_rack_rise = max(
                    0,
                    candidate_rack.inlet_temperature_c
                    - candidate_rack.ambient_temperature_c,
                )

                candidate_rack_temperature_bucket = min(
                    4,
                    int(candidate_rack_rise // 2),
                )



        return (
            vm_cpu_bucket,
            vm_memory_bucket,
            cpu_bucket,
            memory_bucket,
            temperature_bucket,
            rack_temperature_bucket,
            absolute_temperature_bucket,
            absolute_rack_temperature_bucket,
            candidate_rack_temperature_bucket,
            candidate_server_temperature_rise_bucket,
            candidate_server_absolute_temperature_bucket,
            candidate_vcpu_allocation_bucket,
            candidate_memory_allocation_bucket,
            int(
                candidate_server is not None
                and bool(candidate_server.vms)
            ),
        )


    def choose_server(
        self,
        vm: VM,
        servers: list[Server],
        explore: bool = True,
        racks: list[Rack] | None = None,
    ) -> Server | None:
        """Choose a feasible server using candidate-specific states."""

        feasible = [
            server for server in servers if server.can_host(vm)
        ]

        if not feasible:
            return None

        if explore and self.rng.random() < self.config.epsilon:
            return self.rng.choice(feasible)

        def server_score(server: Server) -> tuple:
            candidate_state = self.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )

            state_values = self.q_table.get(candidate_state, {})

            rack = self._rack_for_server(server, racks)

            if rack is None:
                rack_temperature = server.ambient_temperature_c
            else:
                rack_temperature = rack.inlet_temperature_c

            return (
                state_values.get(server.server_id, 0.0),
                -server.temperature_c,
                -rack_temperature,
                bool(server.vms),
                -server.cpu_utilization,
                -server.memory_utilization,
            )

        return max(feasible, key=server_score)


    def reward(
        self,
        server: Server,
        rack: Rack | None = None,
    ) -> float:
        """Calculate reward using relative and absolute thermal conditions."""

        cpu_fraction = server.cpu_utilization / 100.0
        memory_fraction = server.memory_utilization / 100.0

        free_vcpu_fraction = (
            server.total_vcpus - server.allocated_vcpus
        ) / server.total_vcpus

        free_memory_fraction = (
            server.total_memory_gb - server.allocated_memory_gb
        ) / server.total_memory_gb

        fragmentation_penalty = abs(
            free_vcpu_fraction - free_memory_fraction
        )

        server_temperature_rise = max(
            0,
            server.temperature_c - server.ambient_temperature_c,
        )

        server_temperature_penalty = min(
            1.0,
            server_temperature_rise / 15.0,
        )

        rack_temperature_penalty = 0.0
        rack_absolute_temperature = server.temperature_c

        if rack is not None:
            rack_temperature_rise = max(
                0,
                rack.inlet_temperature_c - rack.ambient_temperature_c,
            )

            rack_temperature_penalty = min(
                1.0,
                rack_temperature_rise / 15.0,
            )

            rack_absolute_temperature = rack.inlet_temperature_c

        relative_thermal_penalty = max(
            server_temperature_penalty,
            rack_temperature_penalty,
        )

        absolute_temperature = max(
            server.temperature_c,
            rack_absolute_temperature,
        )

        config = self.config

        if absolute_temperature <= config.warm_temperature_c:
            absolute_thermal_penalty = 0.0

        elif absolute_temperature <= config.hot_temperature_c:
            absolute_thermal_penalty = (
                absolute_temperature - config.warm_temperature_c
            ) / (
                config.hot_temperature_c - config.warm_temperature_c
            ) * 0.5

        elif absolute_temperature < config.hotspot_temperature_c:
            absolute_thermal_penalty = (
                0.5
                + 0.5
                * (
                    absolute_temperature - config.hot_temperature_c
                )
                / (
                    config.hotspot_temperature_c
                    - config.hot_temperature_c
                )
            )

        else:
            absolute_thermal_penalty = 1.0

        thermal_penalty = max(
            relative_thermal_penalty,
            absolute_thermal_penalty,
        )

        return -(
            config.temperature_weight * thermal_penalty
            + config.utilization_weight * cpu_fraction
            + config.balance_weight
            * abs(cpu_fraction - memory_fraction)
            + config.fragmentation_weight * fragmentation_penalty
        )


    def update(
        self,
        state: tuple,
        action: str,
        reward: float,
        next_state: tuple | None,
        terminal: bool = False,
        next_actions: list[str] | None = None,
        next_state_actions: dict[str, tuple] | None = None,
    ) -> None:
        """Update a state-action value using feasible next actions."""

        state_values = self.q_table.setdefault(state, {})
        old_value = state_values.get(action, 0.0)

        if terminal or (
            next_state is None and next_state_actions is None
        ):
            future_value = 0.0

        elif next_state_actions is not None:
            future_value = max(
                (
                    self.q_table.get(candidate_state, {}).get(
                        server_id, 0.0
                    )
                    for server_id, candidate_state
                    in next_state_actions.items()
                ),
                default=0.0,
            )

        else:
            next_values = self.q_table.get(next_state, {})

            if next_actions is None:
                future_value = max(
                    next_values.values(),
                    default=0.0,
                )
            else:
                future_value = max(
                    (
                        next_values.get(server_id, 0.0)
                        for server_id in next_actions
                    ),
                    default=0.0,
                )

        target = (
            reward
            + self.config.discount_factor * future_value
        )

        state_values[action] = (
            old_value
            + self.config.learning_rate * (target - old_value)
        )
