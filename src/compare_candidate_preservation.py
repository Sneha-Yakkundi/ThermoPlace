
"""Compare candidate servers by future VM feasibility preservation."""

from dataclasses import replace

from src.fragmentation_metrics import count_future_feasible_vms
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

    for attempt, vm in enumerate(workload, start=1):
        target_id = EVENTS.get(attempt)

        if target_id:
            target = next(item for item in workload if item.vm_id == target_id)
            future_vms = workload[attempt:]

            print(f"\n=== Candidate analysis at attempt {attempt} ===")
            print(f"Current VM: {vm.vm_id}")
            print(f"Future VM being protected: {target_id}")

            candidates = [
                server for server in servers
                if server.can_host(vm)
            ]

            results = []

            for candidate in candidates:
                preserved = count_future_feasible_vms(
                    current_vm=vm,
                    candidate_server=candidate,
                    servers=servers,
                    future_vms=future_vms,
                )

                if not candidate.place_vm(vm):
                    raise RuntimeError(
                        f"Could not temporarily place {vm.vm_id} "
                        f"on {candidate.server_id}"
                    )

                try:
                    target_preserved = any(
                        server.can_host(target)
                        for server in servers
                )
                finally:
                    removed = candidate.remove_vm(vm.vm_id)
                    if not removed:
                        raise RuntimeError(
                            f"Could not restore {candidate.server_id}"
                )

                results.append(
                    (
                        candidate.server_id,
                        preserved,
                        target_preserved,
                        candidate.temperature_c,
                    )
                )

            results.sort(
                key=lambda item: (
                    item[2],
                    item[1],
                    -item[3],
                ),
                reverse=True,
            )

            print(
                "Server       Future feasible   Target preserved   Temperature"
            )

            for server_id, count, target_ok, temperature in results:
                print(
                    f"{server_id:12} "
                    f"{count:16} "
                    f"{str(target_ok):18} "
                    f"{temperature:.2f} C"
                )

            selected = scheduler.choose_server(
                vm,
                servers,
                explore=False,
                racks=racks,
            )

            print(
                "Original Q-Learning choice:",
                selected.server_id if selected else "None",
            )

        selected = scheduler.choose_server(
            vm,
            servers,
            explore=False,
            racks=racks,
        )

        if selected is not None:
            selected.place_vm(vm)

        advance_thermal_model(
            racks,
            time_step_minutes=INFRASTRUCTURE_CONFIG.thermal_step_minutes,
            config=INFRASTRUCTURE_CONFIG,
        )


if __name__ == "__main__":
    main()
