
"""Configurable synthetic VM workload generation for ThermoPlace."""

from dataclasses import dataclass
import math
import random

from src.models import VM


@dataclass(frozen=True)
class SyntheticWorkloadConfig:
    """Configuration for generating a synthetic VM workload."""

    vm_count: int = 100
    min_vcpus: int = 1
    max_vcpus: int = 8
    min_memory_gb: float = 2.0
    max_memory_gb: float = 32.0
    min_cpu_utilization: float = 10.0
    max_cpu_utilization: float = 90.0
    profile: str = "medium"
    seed: int = 42
    include_lifecycle: bool = False
    max_lifetime_minutes: int = 240

    def __post_init__(self):
        integer_fields = {
            "VM count": self.vm_count,
            "Minimum vCPUs": self.min_vcpus,
            "Maximum vCPUs": self.max_vcpus,
            "Maximum lifetime": self.max_lifetime_minutes,
        }

        for name, value in integer_fields.items():
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")

        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("Random seed must be an integer.")

        if not isinstance(self.include_lifecycle, bool):
            raise ValueError("include_lifecycle must be a Boolean.")

        if self.vm_count <= 0:
            raise ValueError("VM count must be positive.")

        if self.min_vcpus <= 0 or self.max_vcpus < self.min_vcpus:
            raise ValueError("Invalid vCPU range.")

        memory_values = (
            self.min_memory_gb,
            self.max_memory_gb,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in memory_values
        ):
            raise ValueError("Memory values must be finite numbers.")

        if self.min_memory_gb <= 0:
            raise ValueError("Minimum memory must be positive.")

        if self.max_memory_gb < self.min_memory_gb:
            raise ValueError("Invalid memory range.")

        cpu_values = (
            self.min_cpu_utilization,
            self.max_cpu_utilization,
        )

        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in cpu_values
        ):
            raise ValueError(
                "CPU utilization values must be finite numbers."
            )

        if not (
            0 <= self.min_cpu_utilization
            <= self.max_cpu_utilization
            <= 100
        ):
            raise ValueError("Invalid CPU utilization range.")

        if self.profile not in {"low", "medium", "high", "custom"}:
            raise ValueError(
                "Profile must be low, medium, high, or custom."
            )

        if self.max_lifetime_minutes <= 0:
            raise ValueError("Maximum lifetime must be positive.")


def generate_synthetic_workload(
    config: SyntheticWorkloadConfig | None = None,
) -> list[VM]:
    """Generate reproducible synthetic VMs from the supplied configuration."""

    config = config or SyntheticWorkloadConfig()
    rng = random.Random(config.seed)

    profile_ranges = {
        "low": (10.0, 35.0),
        "medium": (30.0, 70.0),
        "high": (65.0, 95.0),
    }

    if config.profile == "custom":
        cpu_min = config.min_cpu_utilization
        cpu_max = config.max_cpu_utilization
    else:
        profile_min, profile_max = profile_ranges[config.profile]
        cpu_min = max(config.min_cpu_utilization, profile_min)
        cpu_max = min(config.max_cpu_utilization, profile_max)

        if cpu_min > cpu_max:
            raise ValueError(
                "CPU utilization range does not overlap the selected profile."
            )

    workload = []

    for index in range(config.vm_count):
        vcpus = rng.randint(config.min_vcpus, config.max_vcpus)
        memory_gb = round(
            rng.uniform(config.min_memory_gb, config.max_memory_gb), 2
        )
        cpu_utilization = round(rng.uniform(cpu_min, cpu_max), 2)

        created_at = None
        deleted_at = None

        if config.include_lifecycle:
            created_at = rng.randint(0, config.max_lifetime_minutes)
            lifetime = rng.randint(1, config.max_lifetime_minutes)
            deleted_at = created_at + lifetime

        workload.append(
            VM(
                vm_id=f"synthetic-vm-{index + 1:06d}",
                vcpus=vcpus,
                memory_gb=memory_gb,
                cpu_utilization=cpu_utilization,
                created_at=created_at,
                deleted_at=deleted_at,
            )
        )

    return workload
