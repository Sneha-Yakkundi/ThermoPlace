
"""Diagnostics for measuring future VM placement feasibility."""


def count_future_feasible_vms(
    current_vm,
    candidate_server,
    servers,
    future_vms,
):
    """
    Count future VMs that retain at least one feasible server
    after temporarily placing the current VM on a candidate server.

    Future VMs are checked independently. This is a feasibility
    indicator, not a complete simulation of future VM packing.
    """

    if not candidate_server.can_host(current_vm):
        return 0

    if not candidate_server.place_vm(current_vm):
        return 0

    try:
        feasible_count = sum(
            any(server.can_host(future_vm) for server in servers)
            for future_vm in future_vms
        )

        return feasible_count

    finally:
        removed = candidate_server.remove_vm(current_vm.vm_id)

        if not removed:
            raise RuntimeError(
                f"Failed to restore VM {current_vm.vm_id} "
                f"from {candidate_server.server_id}."
            )
