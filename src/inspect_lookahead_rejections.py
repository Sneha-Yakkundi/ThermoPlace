
"""Inspect server capacity when Look-Ahead Q-Learning rejects VMs."""

from src import compare_schedulers_synthetic_fragmentation as base
from src import compare_schedulers_synthetic_lookahead as lookahead
from src.infrastructure import (
    advance_thermal_model,
    build_racks,
    flatten_servers,
)
from src.synthetic_workload import generate_synthetic_workload


TARGET_ATTEMPTS = {246, 248}


def main():
    test_config = base.replace(
        base.TRAINING_WORKLOAD_CONFIG,
        seed=base.TEST_SEED,
    )

    workload = generate_synthetic_workload(test_config)

    racks = build_racks(base.INFRASTRUCTURE_CONFIG)
    servers = flatten_servers(racks)

    q_table = base.load_trained_scheduler()

    scheduler = lookahead.LookAheadScheduler(
        scheduler=q_table,
        workload=workload,
        horizon=lookahead.LOOKAHEAD_HORIZON,
    )

    for attempt, vm in enumerate(workload, start=1):

        if attempt in TARGET_ATTEMPTS:
            feasible = [
                server for server in servers
                if server.can_host(vm)
            ]

            print(f"\n=== Rejection investigation: attempt {attempt} ===")
            print(f"VM: {vm.vm_id}")
            print(f"Required vCPUs: {vm.vcpus}")
            print(f"Required memory: {vm.memory_gb:.2f} GB")
            print(f"Feasible servers: {len(feasible)}")

            if feasible:
                print("A feasible server exists; investigate selection logic.")
            else:
                print("No server can currently host this VM.")

            ranked_servers = []

            for server in servers:
                free_vcpus = (
                    server.total_vcpus - server.allocated_vcpus
                )
                free_memory = (
                    server.total_memory_gb - server.allocated_memory_gb
                )

                cpu_deficit = max(0, vm.vcpus - free_vcpus)
                memory_deficit = max(0, vm.memory_gb - free_memory)

                ranked_servers.append((
                    cpu_deficit + memory_deficit,
                    server.server_id,
                    free_vcpus,
                    free_memory,
                    cpu_deficit,
                    memory_deficit,
                    server.temperature_c,
                ))

            ranked_servers.sort(key=lambda item: item[0])

            print("\nClosest-capacity servers:")
            print(
                "Server       Free CPU   Free Memory   CPU Deficit   "
                "Memory Deficit   Temperature"
            )

            for item in ranked_servers[:10]:
                (
                    _,
                    server_id,
                    free_cpu,
                    free_memory,
                    cpu_deficit,
                    memory_deficit,
                    temperature,
                ) = item

                print(
                    f"{server_id:12} "
                    f"{free_cpu:9.2f} "
                    f"{free_memory:13.2f} "
                    f"{cpu_deficit:13.2f} "
                    f"{memory_deficit:16.2f} "
                    f"{temperature:12.2f} C"
                )

        selected = scheduler.choose_server(
            vm,
            servers,
            explore=False,
            racks=racks,
        )

        if selected is not None:
            if not selected.place_vm(vm):
                raise RuntimeError(
                    f"Placement failed for {vm.vm_id} "
                    f"on {selected.server_id}"
                )

        advance_thermal_model(
            racks,
            time_step_minutes=(
                base.INFRASTRUCTURE_CONFIG.thermal_step_minutes
            ),
            config=base.INFRASTRUCTURE_CONFIG,
        )


if __name__ == "__main__":
    main()
