
"""Compare First-Fit, Q-Learning, and scarcity-aware look-ahead."""

from pathlib import Path

import pandas as pd

from src.synthetic_workload import generate_synthetic_workload
from src import compare_schedulers_synthetic_fragmentation as base
from src.compare_schedulers_synthetic_lookahead import (
    LookAheadScheduler,
    LOOKAHEAD_HORIZON,
)
from src.compare_schedulers_synthetic_scarcity import (
    ScarcityAwareLookAheadScheduler,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

METRICS_FILE = (
    OUTPUT_DIR / "scheduler_synthetic_consolidation_metrics.csv"
)
TIMESERIES_FILE = (
    OUTPUT_DIR / "scheduler_synthetic_consolidation_timeseries.csv"
)


class ConsolidationAwareLookAheadScheduler(LookAheadScheduler):
    """Preserve future placement options while consolidating VM placement."""

    def choose_server(
        self,
        vm,
        servers,
        explore=False,
        racks=None,
    ):
        if self.position >= len(self.workload):
            raise RuntimeError("Look-ahead workload position exceeded.")

        expected_vm = self.workload[self.position]

        if expected_vm.vm_id != vm.vm_id:
            raise RuntimeError(
                f"Workload order mismatch: expected "
                f"{expected_vm.vm_id}, received {vm.vm_id}."
            )

        future_vms = self.workload[
            self.position + 1:
            self.position + 1 + self.horizon
        ]

        self.position += 1

        candidates = [
            server for server in servers
            if server.can_host(vm)
        ]

        if not candidates:
            return None

        def candidate_score(server):
            # Temporarily place the current VM.
            if not server.place_vm(vm):
                raise RuntimeError(
                    "Candidate became infeasible during scoring."
                )

            try:
                # Count independently feasible destinations for
                # every future VM after this candidate placement.
                future_counts = [
                    sum(
                        other.can_host(future_vm)
                        for other in servers
                    )
                    for future_vm in future_vms
                ]
            finally:
                # Restore infrastructure before evaluating another
                # candidate.
                removed = server.remove_vm(vm.vm_id)
                if not removed:
                    raise RuntimeError(
                        "Failed to restore candidate server state."
                    )

            feasible_future_count = sum(
                count > 0 for count in future_counts
            )

            total_future_options = sum(future_counts)

            minimum_future_options = (
                min(future_counts) if future_counts else 0
            )

            state = self.scheduler.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )

            q_values = self.scheduler.q_table.get(state, {})

            rack = self.scheduler._rack_for_server(server, racks)

            rack_temperature = (
                server.ambient_temperature_c
                if rack is None
                else rack.inlet_temperature_c
            )

            q_value = q_values.get(server.server_id, 0.0)

            already_in_use = int(bool(server.vms))

            return (
                feasible_future_count,
                total_future_options,
                minimum_future_options,
                -server.temperature_c,
                -rack_temperature,
                already_in_use,
                q_value,
                server.cpu_utilization,
                server.memory_utilization,
            )

        return max(candidates, key=candidate_score)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test_config = base.replace(
        base.TRAINING_WORKLOAD_CONFIG,
        seed=base.TEST_SEED,
    )

    test_workload = generate_synthetic_workload(test_config)

    print("\n=== Five-Scheduler Independent Evaluation ===")
    print(f"Test VMs: {len(test_workload)}")
    print(f"Test seed: {base.TEST_SEED}")
    print(f"Look-ahead horizon: {LOOKAHEAD_HORIZON}")

    first_fit_metrics, first_fit_series = base.run_simulation(
        "First-Fit",
        test_workload,
    )

    original_scheduler = base.load_trained_scheduler()

    q_metrics, q_series = base.run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=original_scheduler,
    )

    lookahead_scheduler = LookAheadScheduler(
        scheduler=base.load_trained_scheduler(),
        workload=test_workload,
        horizon=LOOKAHEAD_HORIZON,
    )

    lookahead_metrics, lookahead_series = base.run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=lookahead_scheduler,
    )

    lookahead_metrics["scheduler"] = "Look-Ahead Q-Learning"
    for row in lookahead_series:
        row["scheduler"] = "Look-Ahead Q-Learning"

        scarcity_scheduler = ScarcityAwareLookAheadScheduler(
        scheduler=base.load_trained_scheduler(),
        workload=test_workload,
        horizon=LOOKAHEAD_HORIZON,
    )

    scarcity_metrics, scarcity_series = base.run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=scarcity_scheduler,
    )

    scarcity_metrics["scheduler"] = (
        "Scarcity-Aware Look-Ahead Q-Learning"
    )
    for row in scarcity_series:
        row["scheduler"] = (
            "Scarcity-Aware Look-Ahead Q-Learning"
        )

    consolidation_scheduler = ConsolidationAwareLookAheadScheduler(
        scheduler=base.load_trained_scheduler(),
        workload=test_workload,
        horizon=LOOKAHEAD_HORIZON,
    )

    consolidation_metrics, consolidation_series = base.run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=consolidation_scheduler,
    )

    consolidation_metrics["scheduler"] = (
        "Consolidation-Aware Scarcity Look-Ahead Q-Learning"
    )
    for row in consolidation_series:
        row["scheduler"] = (
            "Consolidation-Aware Scarcity Look-Ahead Q-Learning"
        )

    metrics_df = pd.DataFrame([
        first_fit_metrics,
        q_metrics,
        lookahead_metrics,
        scarcity_metrics,
        consolidation_metrics,
    ])

    timeseries_df = pd.DataFrame(
        first_fit_series
        + q_series
        + lookahead_series
        + scarcity_series
        + consolidation_series
    )

    metrics_df.to_csv(METRICS_FILE, index=False)
    timeseries_df.to_csv(TIMESERIES_FILE, index=False)

    columns = [
        "scheduler",
        "placed_vms",
        "rejected_vms",
        "placement_rate_percent",
        "average_server_temperature_c",
        "maximum_server_temperature_c",
        "maximum_rack_inlet_temperature_c",
        "it_energy_kwh",
        "facility_energy_kwh",
        "hotspot_server_readings",
    ]

    print("\n=== Comparison Results ===")
    print(metrics_df[columns].to_string(index=False))

    print("\n=== Output Files ===")
    print(f"Metrics: {METRICS_FILE}")
    print(f"Timeseries: {TIMESERIES_FILE}")


if __name__ == "__main__":
    main()
