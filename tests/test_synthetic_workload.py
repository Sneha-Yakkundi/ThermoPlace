
import pytest

from src.synthetic_workload import (
    SyntheticWorkloadConfig,
    generate_synthetic_workload,
)


def test_generates_requested_number_of_vms():
    workload = generate_synthetic_workload(
        SyntheticWorkloadConfig(vm_count=250)
    )
    assert len(workload) == 250


def test_generated_vm_ids_are_unique():
    workload = generate_synthetic_workload(
        SyntheticWorkloadConfig(vm_count=100)
    )
    ids = [vm.vm_id for vm in workload]
    assert len(ids) == len(set(ids))


def test_generation_is_reproducible_with_same_seed():
    config = SyntheticWorkloadConfig(vm_count=20, seed=123)
    first = generate_synthetic_workload(config)
    second = generate_synthetic_workload(config)
    assert first == second


def test_custom_resource_ranges_are_respected():
    config = SyntheticWorkloadConfig(
        vm_count=50,
        min_vcpus=3,
        max_vcpus=12,
        min_memory_gb=5.5,
        max_memory_gb=48.5,
        min_cpu_utilization=40,
        max_cpu_utilization=60,
        profile="custom",
    )
    workload = generate_synthetic_workload(config)

    assert all(3 <= vm.vcpus <= 12 for vm in workload)
    assert all(5.5 <= vm.memory_gb <= 48.5 for vm in workload)
    assert all(40 <= vm.cpu_utilization <= 60 for vm in workload)


@pytest.mark.parametrize(
    "profile, minimum, maximum",
    [
        ("low", 10, 35),
        ("medium", 30, 70),
        ("high", 65, 95),
    ],
)
def test_cpu_profiles(profile, minimum, maximum):
    workload = generate_synthetic_workload(
        SyntheticWorkloadConfig(vm_count=100, profile=profile)
    )
    assert all(
        minimum <= vm.cpu_utilization <= maximum
        for vm in workload
    )


def test_lifecycle_timestamps_are_generated_when_enabled():
    workload = generate_synthetic_workload(
        SyntheticWorkloadConfig(
            vm_count=30,
            include_lifecycle=True,
            max_lifetime_minutes=120,
        )
    )
    assert all(vm.created_at is not None for vm in workload)
    assert all(vm.deleted_at > vm.created_at for vm in workload)


def test_invalid_vm_count_is_rejected():
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(vm_count=0)


def test_invalid_profile_is_rejected():
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(profile="extreme")


def test_custom_profile_respects_zero_cpu_utilization():
    workload = generate_synthetic_workload(
        SyntheticWorkloadConfig(
            vm_count=10,
            min_cpu_utilization=0,
            max_cpu_utilization=0,
            profile="custom",
        )
    )
    assert all(vm.cpu_utilization == 0 for vm in workload)

@pytest.mark.parametrize(
    "field,value",
    [
        ("min_memory_gb", float("nan")),
        ("min_memory_gb", float("inf")),
        ("min_memory_gb", float("-inf")),
        ("max_memory_gb", float("nan")),
        ("max_memory_gb", float("inf")),
        ("max_memory_gb", float("-inf")),
    ],
)
def test_rejects_non_finite_memory_ranges(field, value):
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("vm_count", 2.5),
        ("min_vcpus", 1.5),
        ("max_vcpus", 4.5),
        ("max_lifetime_minutes", 10.5),
    ],
)
def test_rejects_fractional_integer_configuration(field, value):
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(**{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("vm_count", True),
        ("min_vcpus", False),
        ("max_vcpus", True),
        ("max_lifetime_minutes", False),
    ],
)
def test_rejects_boolean_integer_configuration(field, value):
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(**{field: value})

@pytest.mark.parametrize("seed", [1.5, True, "42"])
def test_rejects_invalid_random_seed(seed):
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(seed=seed)


@pytest.mark.parametrize("value", [1, 0, "yes", None])
def test_rejects_non_boolean_lifecycle_setting(value):
    with pytest.raises(ValueError):
        SyntheticWorkloadConfig(include_lifecycle=value)