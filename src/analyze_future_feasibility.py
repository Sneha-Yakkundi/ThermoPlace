
"""Find when rejected VMs lose their last feasible server."""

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

TARGET_VM_IDS = {
    "synthetic-vm-000245",
    "synthetic-vm-000246",
    "synthetic-vm-000248",
}


def count_feasible_servers(target_vm, servers):
    return sum(server.can_host(target_vm) for server in servers)


def main():
    test_config = replace(
        TRAINING_WORKLOAD_CONFIG,
        seed=TEST_SEED,
    )
    workload = clone_workload(generate_synthetic_workload(test_config))

    targets = {
        vm.vm_id: vm
        for vm in workload
        if vm.vm_id in TARGET_VM_IDS
    }

    racks = build_racks(INFRASTRUCTURE_CONFIG)
    servers = flatten_servers(racks)
    scheduler = load_trained_scheduler()

    previous_counts = {
        vm_id: count_feasible_servers(vm, servers)
        for vm_id, vm in targets.items()
    }

    lost_at = set()

    for index, vm in enumerate(workload):
        selected_server = scheduler.choose_server(
            vm,
            servers,
            explore=False,
            racks=racks,
        )

        if selected_server is not None:
            selected_server.place_vm(vm)

        for target_id, target_vm in targets.items():
            current_count = count_feasible_servers(
                target_vm,
                servers,
            )

            if (
                previous_counts[target_id] > 0
                and current_count == 0
                and target_id not in lost_at
            ):
                lost_at.add(target_id)

                print(f"\nFeasibility lost for {target_id}")
                print(f"Causing placement attempt: {index + 1}")
                print(f"VM placed: {vm.vm_id}")
                print(
                    "Selected server:",
                    selected_server.server_id
                    if selected_server else "None",
                )
                print(
                    "Feasible servers before placement:",
                    previous_counts[target_id],
                )
                print("Feasible servers after placement: 0")

            previous_counts[target_id] = current_count

        advance_thermal_model(
            racks,
            time_step_minutes=INFRASTRUCTURE_CONFIG.thermal_step_minutes,
            config=INFRASTRUCTURE_CONFIG,
        )

    print("\n=== Final feasibility ===")
    for target_id, target_vm in targets.items():
        print(
            f"{target_id}: "
            f"{count_feasible_servers(target_vm, servers)} feasible servers"
        )


if __name__ == "__main__":
    main()
