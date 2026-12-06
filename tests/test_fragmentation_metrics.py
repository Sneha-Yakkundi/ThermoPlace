
from src.fragmentation_metrics import count_future_feasible_vms
from src.models import Server, VM


def test_temporary_placement_restores_server_capacity():
    server = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    current_vm = VM(
        vm_id="current",
        vcpus=4,
        memory_gb=16,
        cpu_utilization=50,
    )

    future_vm = VM(
        vm_id="future",
        vcpus=4,
        memory_gb=16,
        cpu_utilization=50,
    )

    before_vcpus = server.allocated_vcpus
    before_memory = server.allocated_memory_gb
    before_vm_count = len(server.vms)

    result = count_future_feasible_vms(
        current_vm,
        server,
        [server],
        [future_vm],
    )

    assert result == 1
    assert server.allocated_vcpus == before_vcpus
    assert server.allocated_memory_gb == before_memory
    assert len(server.vms) == before_vm_count


def test_future_vm_remains_feasible_on_another_server():
    server1 = Server(
        server_id="server-1",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    server2 = Server(
        server_id="server-2",
        rack_id="rack-1",
        total_vcpus=8,
        total_memory_gb=32,
    )

    current_vm = VM(
        vm_id="current",
        vcpus=4,
        memory_gb=16,
        cpu_utilization=50,
    )

    future_vm = VM(
        vm_id="future",
        vcpus=4,
        memory_gb=16,
        cpu_utilization=50,
    )

    result = count_future_feasible_vms(
        current_vm,
        server1,
        [server1, server2],
        [future_vm],
    )

    assert result == 1
    assert server1.allocated_vcpus == 0
    assert server1.allocated_memory_gb == 0
