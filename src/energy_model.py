
"""Energy calculations based on published Dell PowerEdge R770 measurements.

The measurements represent one SPECpower-tested hardware configuration.
They are reference data for simulation, not Azure server measurements.
"""
import math

# CPU utilization (%) mapped to measured server power (watts).
DELL_R770_POWER_CURVE = {
    0: 217,
    10: 294,
    20: 319,
    30: 347,
    40: 374,
    50: 412,
    60: 461,
    70: 531,
    80: 627,
    90: 775,
    100: 783,
}


def estimate_server_power(cpu_utilization_percent: float) -> float:
    """Estimate server power in watts using linear interpolation."""

    if not 0 <= cpu_utilization_percent <= 100:
        raise ValueError("CPU utilization must be between 0 and 100.")

    lower_points = sorted(DELL_R770_POWER_CURVE)

    for lower in lower_points:
        if cpu_utilization_percent == lower:
            return float(DELL_R770_POWER_CURVE[lower])

    for index in range(len(lower_points) - 1):
        lower = lower_points[index]
        upper = lower_points[index + 1]

        if lower < cpu_utilization_percent < upper:
            lower_power = DELL_R770_POWER_CURVE[lower]
            upper_power = DELL_R770_POWER_CURVE[upper]

            fraction = (cpu_utilization_percent - lower) / (upper - lower)

            return lower_power + fraction * (upper_power - lower_power)

    raise ValueError("Could not estimate server power.")


def calculate_energy_kwh(
    power_watts: float,
    time_step_minutes: float = 5.0,
) -> float:
    """Calculate electrical energy consumed in kilowatt-hours."""

    if not math.isfinite(power_watts) or power_watts < 0:
        raise ValueError("Power must be finite and non-negative.")

    if (
        not math.isfinite(time_step_minutes)
        or time_step_minutes <= 0
    ):
        raise ValueError(
            "Time step must be finite and positive."
        )

    return (power_watts * time_step_minutes) / 60_000


def calculate_power_state_energy_kwh(
    servers,
    time_step_minutes: float = 5.0,
) -> float:
    """Calculate energy using each server's simulated power state.

    ACTIVE: CPU-based Dell reference power curve.
    IDLE: Dell reference idle power.
    STARTING: Dell reference idle power (simplified assumption).
    OFF: Zero power.
    """

    from src.models import ServerPowerState

    total_energy = 0.0

    for server in servers:
        if server.power_state == ServerPowerState.OFF:
            power = 0.0

        elif server.power_state in {
            ServerPowerState.IDLE,
            ServerPowerState.STARTING,
        }:
            power = float(DELL_R770_POWER_CURVE[0])

        elif server.power_state == ServerPowerState.ACTIVE:
            power = estimate_server_power(server.cpu_utilization)

        else:
            raise ValueError(
                f"Unsupported server power state: {server.power_state}"
            )

        total_energy += calculate_energy_kwh(
            power,
            time_step_minutes,
        )

    return total_energy

def calculate_total_energy_kwh(
    servers,
    time_step_minutes: float = 5.0,
) -> float:
    """Calculate total energy consumed by all servers in one interval."""

    total_energy = 0.0

    for server in servers:
        power = estimate_server_power(server.cpu_utilization)
        energy = calculate_energy_kwh(power, time_step_minutes)
        total_energy += energy

    return total_energy


def calculate_facility_energy_kwh(
    it_energy_kwh: float,
    pue: float,
) -> float:
    """Estimate total facility energy using Power Usage Effectiveness."""

    if not math.isfinite(it_energy_kwh) or it_energy_kwh < 0:
        raise ValueError("IT energy must be finite and non-negative.")

    if not math.isfinite(pue) or pue < 1.0:
        raise ValueError("PUE must be finite and at least 1.0.")

    return it_energy_kwh * pue


def calculate_facility_overhead_kwh(
    it_energy_kwh: float,
    pue: float,
) -> float:
    """Estimate non-IT facility overhead energy from PUE."""

    if not math.isfinite(it_energy_kwh) or it_energy_kwh < 0:
        raise ValueError("IT energy must be finite and non-negative.")

    if not math.isfinite(pue) or pue < 1.0:
        raise ValueError("PUE must be finite and at least 1.0.")

    return it_energy_kwh * (pue - 1.0)