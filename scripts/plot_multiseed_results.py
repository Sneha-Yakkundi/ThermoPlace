from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path("outputs/multiseed")
PLOT_DIR = BASE / "plots"
RESULTS_FILE = BASE / "five_seed_comparison_results.csv"
SUMMARY_FILE = BASE / "five_seed_comparison_summary.csv"

SEEDS = [42, 43, 44, 45, 46]
SCHEDULERS = ["First-Fit", "Q-Learning"]

ERROR_BAR_NOTE = (
    "Error bars: ±1 population standard deviation across five seeds"
)

PLOT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load and validate the actual experiment results.
if not RESULTS_FILE.exists() or not SUMMARY_FILE.exists():
    raise FileNotFoundError("The verified five-seed CSV files are required.")

results = pd.read_csv(RESULTS_FILE)
saved_summary = pd.read_csv(SUMMARY_FILE)

required_columns = [
    "seed", "scheduler", "placed_vms", "rejected_vms",
    "placement_success_percent", "total_facility_energy_kwh",
    "maximum_temperature_c", "hotspot_server_count",
    "maximum_cpu_utilization_percent",
    "maximum_memory_utilization_percent", "used_servers",
]

missing = [c for c in required_columns if c not in results.columns]
if missing:
    raise ValueError(f"Missing columns in results CSV: {missing}")

if len(results) != 10:
    raise ValueError(f"Expected 10 rows, found {len(results)}.")

if sorted(results["seed"].unique().tolist()) != SEEDS:
    raise ValueError("The results do not contain exactly seeds 42–46.")

if set(results["scheduler"]) != set(SCHEDULERS):
    raise ValueError("Unexpected scheduler names.")

if results.duplicated(["seed", "scheduler"]).any():
    raise ValueError("Duplicate seed/scheduler records detected.")

if results.duplicated(["seed", "scheduler"]).any():
    raise ValueError("Duplicate seed/scheduler records detected.")

expected_pairs = {
    (seed, scheduler)
    for seed in SEEDS
    for scheduler in SCHEDULERS
}

actual_pairs = set(
    zip(results["seed"], results["scheduler"])
)

if actual_pairs != expected_pairs:
    raise ValueError(
        "Every seed must contain exactly one record "
        "for each scheduler."
    )

if not (results["placed_vms"] == 120).all():
    raise ValueError("At least one run did not place all 120 VMs.")

if not (results["placed_vms"] == 120).all():
    raise ValueError("At least one run did not place all 120 VMs.")

if not (results["rejected_vms"] == 0).all():
    raise ValueError("At least one run rejected VMs.")

if not (results["hotspot_server_count"] == 0).all():
    raise ValueError("At least one run recorded a hotspot.")

if not np.allclose(results["placement_success_percent"], 100.0):
    raise ValueError("Placement success is not 100% in every run.")

# 2. Independently recalculate mean and population standard deviation.
metrics = [
    "total_facility_energy_kwh",
    "maximum_temperature_c",
    "maximum_cpu_utilization_percent",
    "maximum_memory_utilization_percent",
    "used_servers",
]

summary_rows = []
for scheduler in SCHEDULERS:
    group = results[results["scheduler"] == scheduler]

    for metric in metrics:
        values = group[metric].astype(float)
        summary_rows.append({
            "scheduler": scheduler,
            "metric": metric,
            "mean": values.mean(),
            "std_population": values.std(ddof=0),
        })

summary = pd.DataFrame(summary_rows)

# 3. Check independently calculated results against the saved summary.
for _, row in summary.iterrows():
    match = saved_summary[
        (saved_summary["scheduler"] == row["scheduler"])
        & (saved_summary["metric"] == row["metric"])
    ]

    if len(match) != 1:
        raise ValueError(
            f"Missing or duplicate saved summary entry: "
            f"{row['scheduler']} / {row['metric']}"
        )

    saved = match.iloc[0]
    if not np.isclose(row["mean"], saved["mean"], atol=1e-8):
        raise ValueError(f"Mean mismatch: {row['metric']}")

    if not np.isclose(
        row["std_population"], saved["std_population"], atol=1e-8
    ):
        raise ValueError(f"Standard deviation mismatch: {row['metric']}")

def values_for(metric, scheduler):
    row = summary[
        (summary["metric"] == metric)
        & (summary["scheduler"] == scheduler)
    ].iloc[0]
    return float(row["mean"]), float(row["std_population"])

def save_bar_plot(metric, title, ylabel, filename):
    means = [values_for(metric, s)[0] for s in SCHEDULERS]
    errors = [values_for(metric, s)[1] for s in SCHEDULERS]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        SCHEDULERS,
        means,
        yerr=errors,
        capsize=6,
        width=0.55,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    for bar, mean in zip(bars, means):
        ax.annotate(
            f"{mean:.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
        )

    fig.text(
        0.5,
        0.015,
        ERROR_BAR_NOTE,
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(PLOT_DIR / f"{filename}.png", dpi=300)
    fig.savefig(PLOT_DIR / f"{filename}.pdf")
    plt.close(fig)

# 4. Figure 1: facility energy.
save_bar_plot(
    "total_facility_energy_kwh",
    "Mean Total Facility Energy Across Five Seeds",
    "Total facility energy (kWh)",
    "01_facility_energy",
)

# 5. Figure 2: maximum modeled temperature.
save_bar_plot(
    "maximum_temperature_c",
    "Mean Maximum Modeled Temperature Across Five Seeds",
    "Maximum modeled temperature (°C)",
    "02_maximum_temperature",
)

# 6. Figure 3: peak CPU and memory utilization.
util_metrics = [
    "maximum_cpu_utilization_percent",
    "maximum_memory_utilization_percent",
]
util_labels = ["Maximum CPU", "Maximum memory"]

x = np.arange(len(util_metrics))
width = 0.34

fig, ax = plt.subplots(figsize=(9, 5))

for index, scheduler in enumerate(SCHEDULERS):
    means = [values_for(m, scheduler)[0] for m in util_metrics]
    errors = [values_for(m, scheduler)[1] for m in util_metrics]
    offset = (index - 0.5) * width

    ax.bar(
        x + offset,
        means,
        width,
        yerr=errors,
        capsize=5,
        label=scheduler,
    )

ax.set_title("Mean Peak Resource Utilization Across Five Seeds")
ax.set_ylabel("Maximum utilization (%)")
ax.set_xticks(x)
ax.set_xticklabels(util_labels)
ax.set_ylim(bottom=0)
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.text(
    0.5,
    0.015,
    ERROR_BAR_NOTE,
    ha="center",
    fontsize=8,
)
fig.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(PLOT_DIR / "03_resource_utilization.png", dpi=300)
fig.savefig(PLOT_DIR / "03_resource_utilization.pdf")
plt.close(fig)

# 7. Figure 4: number of active servers.
save_bar_plot(
    "used_servers",
    "Mean Number of Servers Used Across Five Seeds",
    "Servers used",
    "04_servers_used",
)

# 8. Save independently recalculated plot data.
summary.to_csv(PLOT_DIR / "plot_data_summary.csv", index=False)

print("=== Plot validation successful ===")
print(f"Seeds: {SEEDS}")
print(f"Comparison rows: {len(results)}")
print("Placement: 100% in all runs")
print("Rejected VMs: 0 in all runs")
print("Hotspots: 0 in all runs")
print("Saved summary matches independently recalculated statistics.")

print("\n=== Generated figures ===")
for path in sorted(PLOT_DIR.iterdir()):
    if path.is_file():
        print(f"{path} ({path.stat().st_size:,} bytes)")

print("\nPlot output directory:", PLOT_DIR)
