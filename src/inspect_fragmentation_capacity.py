
"""Inspect server capacity before and after critical VM placements."""

from dataclasses import replace

from src.infrastructure import (
    advance_thermal_model,
    build_racks,
    flatten_servers,
)
from src.synthetic_workload import generate_synthetic_workload
from src.train_q_learning_synthetic_fragmentation import (
    INFRASTRUCTURE_CONFIG,
    TRAINING_WORKLOAD_CONFIG,
)
from src.compare_schedulers_synthetic_fragmentation import (
    TEST_SEED,
    clone_workload,
    load_trained_scheduler,
)

EVENTS = {
    237: "synthetic-vm-000248",
    240: "synthetic-vm-000245",
    243: "synthetic-vm-000246",
}


def main():
    config = replace(TRAINING_WORKLOAD_CONFIG, seed=TEST_SEED)
    workload = clone_workload(generate_synthetic_workload(config))

    racks = build_racks(INFRASTRUCTURE_CONFIG)
    servers = flatten_servers(racks)
    scheduler = load_trained_scheduler()

    vm_by_id = {vm.vm_id: vm for vm in workload}

    for attempt, vm in enumerate(workload, start=1):
        target_id = EVENTS.get(attempt)

        if target_id:
            target = vm_by_id[target_id]
            feasible = [
                server for server in servers
                if server.can_host(target)
            ]

            print(f"\n=== Before attempt {attempt} ===")
            print(f"Placement: {vm.vm_id}")
            print(f"Future VM: {target_id}")
            print(
                f"Future VM requirements: "
                f"{target.vcpus} vCPU, {target.memory_gb:.2f} GB"
            )

            for server in feasible:
                print(
                    f"Last feasible server: {server.server_id}; "
                    f"free CPU: "
                    f"{server.total_vcpus - server.allocated_vcpus}; "
                    f"free memory: "
                    f"{server.total_memory_gb - server.allocated_memory_gb:.2f} GB"
                )

        selected = scheduler.choose_server(
            vm,
            servers,
            explore=False,
            racks=racks,
        )

        if selected is not None:
            selected.place_vm(vm)

        if target_id:
            target = vm_by_id[target_id]

            print(f"After placing {vm.vm_id}:")
            for server in servers:
                free_cpu = (
                    server.total_vcpus - server.allocated_vcpus
                )
                free_memory = (
                    server.total_memory_gb - server.allocated_memory_gb
                )

                if (
                    free_cpu >= target.vcpus
                    or free_memory >= target.memory_gb
                ):
                    print(
                        f"{server.server_id}: "
                        f"free CPU={free_cpu}, "
                        f"free memory={free_memory:.2f} GB"
                    )

        advance_thermal_model(
            racks,
            time_step_minutes=INFRASTRUCTURE_CONFIG.thermal_step_minutes,
            config=INFRASTRUCTURE_CONFIG,
        )


if __name__ == "__main__":
    main()
