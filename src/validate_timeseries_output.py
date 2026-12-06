
"""Validate the saved First-Fit time-series results."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_FILE = ROOT / "outputs" / "first_fit_timeseries.csv"

REQUIRED_COLUMNS = {
    "timestamp",
    "server_id",
    "placed_vms",
    "cpu_utilization_percent",
    "memory_utilization_percent",
    "temperature_c",
    "hotspot",
}


def main() -> None:
    if not RESULT_FILE.is_file():
        raise FileNotFoundError(
            f"Results file not found: {RESULT_FILE}"
        )

    results = pd.read_csv(RESULT_FILE)

    missing = REQUIRED_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"Missing output columns: {sorted(missing)}")

    if results.empty:
        raise ValueError("The results file is empty.")

    if results[list(REQUIRED_COLUMNS - {"server_id", "hotspot"})].isna().any().any():
        raise ValueError("Unexpected missing values in numeric results.")

    timestamps = sorted(results["timestamp"].unique())
    servers = sorted(results["server_id"].unique())

    expected_rows = len(timestamps) * len(servers)

    print("=== Time-series output validation ===")
    print(f"File: {RESULT_FILE}")
    print(f"Rows: {len(results):,}")
    print(f"Distinct timestamps: {len(timestamps)}")
    print(f"Distinct servers: {len(servers)}")
    print(f"Expected rows: {expected_rows:,}")
    print(f"Complete server-time grid: {len(results) == expected_rows}")
    print(
        "CPU utilization range: "
        f"{results['cpu_utilization_percent'].min():.2f}% to "
        f"{results['cpu_utilization_percent'].max():.2f}%"
    )
    print(
        "Memory utilization range: "
        f"{results['memory_utilization_percent'].min():.2f}% to "
        f"{results['memory_utilization_percent'].max():.2f}%"
    )
    print(
        "Temperature range: "
        f"{results['temperature_c'].min():.2f} to "
        f"{results['temperature_c'].max():.2f} °C"
    )

    print("\nAverage temperature by timestamp:")
    print(
        results.groupby("timestamp")["temperature_c"]
        .mean()
        .round(2)
        .to_string()
    )

    if len(results) != expected_rows:
        raise ValueError("Some server-time records are missing.")

    print("\nValidation passed.")


if __name__ == "__main__":
    main()
