
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "outputs" / "scheduler_timeseries_absolute_temperature_metrics.csv"
PLOT_DIR = ROOT / "outputs" / "plots_absolute_temperature"

PLOT_DIR.mkdir(parents=True, exist_ok=True)


def load_results():
    """Load and validate the saved temporal simulation results."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Results file not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "scheduler",
        "timestamp_seconds",
        "average_temperature_c",
        "maximum_temperature_c",
        "average_rack_inlet_temperature_c",
        "maximum_rack_inlet_temperature_c",
        "interval_it_energy_kwh",
        "interval_facility_energy_kwh",
        "average_cpu_utilization_percent",
        "average_memory_utilization_percent",
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    data["time_minutes"] = data["timestamp_seconds"] / 60

    return data


def plot_temperature(data):
    """Plot average and maximum server temperatures."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for scheduler, group in data.groupby("scheduler"):
        group = group.sort_values("timestamp_seconds")

        ax.plot(
            group["time_minutes"],
            group["average_temperature_c"],
            label=f"{scheduler} - Average",
        )

        ax.plot(
            group["time_minutes"],
            group["maximum_temperature_c"],
            linestyle="--",
            label=f"{scheduler} - Maximum",
        )

    ax.set_title("Server Temperature Over Time")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "server_temperature.png", dpi=300)
    plt.close(fig)


def plot_rack_temperature(data):
    """Plot rack inlet temperatures."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for scheduler, group in data.groupby("scheduler"):
        group = group.sort_values("timestamp_seconds")

        ax.plot(
            group["time_minutes"],
            group["average_rack_inlet_temperature_c"],
            label=f"{scheduler} - Average Rack Inlet",
        )

        ax.plot(
            group["time_minutes"],
            group["maximum_rack_inlet_temperature_c"],
            linestyle="--",
            label=f"{scheduler} - Maximum Rack Inlet",
        )

    ax.set_title("Rack Inlet Temperature Over Time")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "rack_temperature.png", dpi=300)
    plt.close(fig)


def plot_energy(data):
    """Plot cumulative IT energy consumption."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for scheduler, group in data.groupby("scheduler"):
        group = group.sort_values("timestamp_seconds").copy()

        group["cumulative_energy"] = (
            group["interval_it_energy_kwh"].cumsum()
        )

        ax.plot(
            group["time_minutes"],
            group["cumulative_energy"],
            label=scheduler,
        )

    ax.set_title("Cumulative IT Energy Consumption")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("Cumulative IT Energy (kWh)")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "energy_consumption.png", dpi=300)
    plt.close(fig)


def plot_resource_utilization(data):
    """Plot average CPU and memory utilization."""

    fig, axes = plt.subplots(2, 1, figsize=(10, 9))

    for scheduler, group in data.groupby("scheduler"):
        group = group.sort_values("timestamp_seconds")

        axes[0].plot(
            group["time_minutes"],
            group["average_cpu_utilization_percent"],
            label=scheduler,
        )

        axes[1].plot(
            group["time_minutes"],
            group["average_memory_utilization_percent"],
            label=scheduler,
        )

    axes[0].set_title("Average CPU Utilization Over Time")
    axes[0].set_ylabel("CPU Utilization (%)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_title("Average Memory Utilization Over Time")
    axes[1].set_xlabel("Simulation Time (minutes)")
    axes[1].set_ylabel("Memory Utilization (%)")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "resource_utilization.png", dpi=300)
    plt.close(fig)


def plot_hotspots(data):
    """Plot the number of hotspot server readings."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for scheduler, group in data.groupby("scheduler"):
        group = group.sort_values("timestamp_seconds")

        ax.plot(
            group["time_minutes"],
            group["hotspot_server_readings"],
            marker="o",
            label=scheduler,
        )

    ax.set_title("Thermal Hotspot Server Readings")
    ax.set_xlabel("Simulation Time (minutes)")
    ax.set_ylabel("Number of Hotspot Readings")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "thermal_hotspots.png", dpi=300)
    plt.close(fig)


def main():
    print("Loading simulation results...")

    data = load_results()

    print(f"Loaded {len(data)} records.")
    print("Schedulers:", data["scheduler"].unique())

    plot_temperature(data)
    plot_rack_temperature(data)
    plot_energy(data)
    plot_resource_utilization(data)
    plot_hotspots(data)

    print("\nAll graphs generated successfully!")
    print(f"Graph location: {PLOT_DIR}")

    for file in sorted(PLOT_DIR.glob("*.png")):
        print("-", file.name)


if __name__ == "__main__":
    main()
