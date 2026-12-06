
import pytest

from src.models import VM, Server, Rack


def make_vm(created_at=100, deleted_at=500):
    return VM(
        vm_id="azure-test-vm",
        vcpus=2,
        memory_gb=4,
        cpu_utilization=50,
        created_at=created_at,
        deleted_at=deleted_at,
    )


# VM lifecycle tests

def test_vm_is_active_at_creation_time():
    vm = make_vm()
    assert vm.is_active_at(100)


def test_vm_is_active_between_lifecycle_timestamps():
    vm = make_vm()
    assert vm.is_active_at(300)


def test_vm_is_active_at_deletion_time():
    vm = make_vm()
    assert vm.is_active_at(500)


def test_vm_is_inactive_before_creation():
    vm = make_vm()
    assert not vm.is_active_at(99)


def test_vm_is_inactive_after_deletion():
    vm = make_vm()
    assert not vm.is_active_at(501)


def test_vm_without_lifecycle_dates_is_always_active():
    vm = make_vm(created_at=None, deleted_at=None)
    assert vm.is_active_at(0)
    assert vm.is_active_at(10000)


def test_deletion_before_creation_is_rejected():
    with pytest.raises(ValueError):
        make_vm(created_at=500, deleted_at=100)


# Server VM-removal tests

def test_server_removes_vm_and_releases_resources():
    server = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=16,
    )
    vm = VM("vm-1", 4, 8, 50)

    assert server.place_vm(vm)
    assert server.allocated_vcpus == 4
    assert server.allocated_memory_gb == 8

    assert server.remove_vm("vm-1")
    assert server.allocated_vcpus == 0
    assert server.allocated_memory_gb == 0


def test_removing_nonexistent_vm_returns_false():
    server = Server("server-1", "rack-1")

    assert not server.remove_vm("unknown-vm")


# Non-finite numeric validation regression tests

@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("vcpus", "memory_gb", "cpu_utilization")
        for value in (float("nan"), float("inf"), float("-inf"))
    ],
)
def test_vm_rejects_nonfinite_numeric_values(field, value):
    kwargs = {
        "vcpus": 2,
        "memory_gb": 4,
        "cpu_utilization": 50,
    }
    kwargs[field] = value

    with pytest.raises(ValueError):
        VM("vm-invalid", **kwargs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("created_at", "deleted_at")
        for value in (float("nan"), float("inf"), float("-inf"))
    ],
)
def test_vm_rejects_nonfinite_lifecycle_timestamps(field, value):
    with pytest.raises(ValueError):
        VM("vm-invalid", 2, 4, 50, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in (
            "total_vcpus",
            "total_memory_gb",
            "ambient_temperature_c",
            "temperature_c",
            "warm_threshold_c",
            "hot_threshold_c",
        )
        for value in (float("nan"), float("inf"), float("-inf"))
    ],
)
def test_server_rejects_nonfinite_numeric_values(field, value):
    with pytest.raises(ValueError):
        Server("server-invalid", "rack-1", **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("ambient_temperature_c", "inlet_temperature_c")
        for value in (float("nan"), float("inf"), float("-inf"))
    ],
)
def test_rack_rejects_nonfinite_temperatures(field, value):
    with pytest.raises(ValueError):
        Rack("rack-invalid", **{field: value})
