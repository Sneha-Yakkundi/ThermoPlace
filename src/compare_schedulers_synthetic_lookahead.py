
"""Compare First-Fit, Q-Learning, and look-ahead Q-Learning."""

from pathlib import Path

import pandas as pd

from src.fragmentation_metrics import count_future_feasible_vms
from src.synthetic_workload import generate_synthetic_workload

from src import compare_schedulers_synthetic_fragmentation as base


# Maximum number of upcoming VMs considered by look-ahead.
# This is an experimental parameter, not a project requirement.
LOOKAHEAD_HORIZON = 20

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

METRICS_FILE = (
    OUTPUT_DIR / "scheduler_synthetic_lookahead_metrics.csv"
)
TIMESERIES_FILE = (
    OUTPUT_DIR / "scheduler_synthetic_lookahead_timeseries.csv"
)


class LookAheadScheduler:
    """Use future feasibility first and trained Q-values as tie-breakers."""

    def __init__(self, scheduler, workload, horizon):
        self.scheduler = scheduler
        self.workload = workload
        self.horizon = horizon
        self.position = 0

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
            future_feasible = count_future_feasible_vms(
                current_vm=vm,
                candidate_server=server,
                servers=servers,
                future_vms=future_vms,
            )

            state = self.scheduler.state(
                vm,
                servers,
                racks,
                candidate_server=server,
            )

            q_values = self.scheduler.q_table.get(state, {})

            rack = self.scheduler._rack_for_server(server, racks)

            if rack is None:
                rack_temperature = server.ambient_temperature_c
            else:
                rack_temperature = rack.inlet_temperature_c

            original_q_score = (
                q_values.get(server.server_id, 0.0),
                -server.temperature_c,
                -rack_temperature,
                -server.cpu_utilization,
                -server.memory_utilization,
            )

            return future_feasible, original_q_score

        return max(candidates, key=candidate_score)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test_config = base.replace(
        base.TRAINING_WORKLOAD_CONFIG,
        seed=base.TEST_SEED,
    )

    test_workload = generate_synthetic_workload(test_config)

    print("\n=== Three-Scheduler Independent Evaluation ===")
    print(f"Test VMs: {len(test_workload)}")
    print(f"Test seed: {base.TEST_SEED}")
    print(f"Look-ahead horizon: {LOOKAHEAD_HORIZON} future VMs")

    # First-Fit baseline.
    first_fit_metrics, first_fit_series = base.run_simulation(
        "First-Fit",
        test_workload,
    )

    # Original trained Q-Learning.
    original_scheduler = base.load_trained_scheduler()

    q_metrics, q_series = base.run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=original_scheduler,
    )

    # Separate scheduler instance for the look-ahead experiment.
    lookahead_q_table = base.load_trained_scheduler()

    lookahead_scheduler = LookAheadScheduler(
        scheduler=lookahead_q_table,
        workload=test_workload,
        horizon=LOOKAHEAD_HORIZON,
    )

    lookahead_metrics, lookahead_series = base.run_simulation(
        "Q-Learning",
        test_workload,
        scheduler=lookahead_scheduler,
    )

    # Give the experimental policy its own result label.
    lookahead_metrics["scheduler"] = "Look-Ahead Q-Learning"

    for row in lookahead_series:
        row["scheduler"] = "Look-Ahead Q-Learning"

    metrics_df = pd.DataFrame([
        first_fit_metrics,
        q_metrics,
        lookahead_metrics,
    ])

    timeseries_df = pd.DataFrame(
        first_fit_series
        + q_series
        + lookahead_series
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
