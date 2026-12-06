
"""Manage simulated server idle shutdown and startup transitions."""

from dataclasses import dataclass
import math

from src.models import Server, ServerPowerState


@dataclass(frozen=True)
class PowerStateConfig:
    """Configurable server power-management assumptions."""

    idle_timeout_minutes: float = 10.0
    startup_delay_minutes: float = 5.0

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.idle_timeout_minutes)
            or self.idle_timeout_minutes <= 0
        ):
            raise ValueError(
                "Idle timeout must be a finite positive number."
            )

        if (
            not math.isfinite(self.startup_delay_minutes)
            or self.startup_delay_minutes <= 0
        ):
            raise ValueError(
                "Startup delay must be a finite positive number."
            )


class ServerPowerStateController:
    """Track idle duration and manage server startup and shutdown."""

    def __init__(
        self,
        config: PowerStateConfig | None = None,
    ) -> None:
        self.config = config or PowerStateConfig()

        self.idle_minutes: dict[str, float] = {}
        self.startup_minutes: dict[str, float] = {}

    def request_start(self, server: Server) -> bool:
        """Begin starting an OFF server.

        Returns True when startup begins, otherwise False.
        """

        if server.power_state != ServerPowerState.OFF:
            return False

        if server.vms:
            raise ValueError("Cannot start an OFF server that hosts VMs.")

        server.transition_power_state(ServerPowerState.STARTING)

        self.startup_minutes[server.server_id] = 0.0
        self.idle_minutes.pop(server.server_id, None)

        return True

    def advance_time(
        self,
        servers: list[Server],
        time_step_minutes: float,
    ) -> None:
        """Advance idle and startup timers by one simulation interval."""

        if (
            not math.isfinite(time_step_minutes)
            or time_step_minutes <= 0
        ):
            raise ValueError("Time step must be a finite positive number.")

        for server in servers:
            server_id = server.server_id

            if server.power_state == ServerPowerState.ACTIVE:
                self.idle_minutes.pop(server_id, None)
                self.startup_minutes.pop(server_id, None)
                continue

            if server.power_state == ServerPowerState.OFF:
                self.idle_minutes.pop(server_id, None)
                continue

            if server.power_state == ServerPowerState.STARTING:
                elapsed = (
                    self.startup_minutes.get(server_id, 0.0)
                    + time_step_minutes
                )

                if elapsed >= self.config.startup_delay_minutes:
                    server.transition_power_state(ServerPowerState.IDLE)
                    self.startup_minutes.pop(server_id, None)
                    self.idle_minutes[server_id] = 0.0
                else:
                    self.startup_minutes[server_id] = elapsed

                continue

            if server.power_state == ServerPowerState.IDLE:
                elapsed = (
                    self.idle_minutes.get(server_id, 0.0)
                    + time_step_minutes
                )

                if elapsed >= self.config.idle_timeout_minutes:
                    server.transition_power_state(ServerPowerState.OFF)
                    self.idle_minutes.pop(server_id, None)
                else:
                    self.idle_minutes[server_id] = elapsed
