
"""Run configurable ThermoPlace experiments for the Streamlit dashboard."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from src.q_learning_scheduler import QLearningConfig


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = ROOT / "outputs" / "experiments"


def run_command(command):
    """Run a project command and return its captured output."""
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(str(part) for part in command)
            + "\n\nSTDOUT:\n"
            + result.stdout
            + "\n\nSTDERR:\n"
            + result.stderr
        )

    return result.stdout


def run_experiment(settings):
    """Train Q-Learning, compare schedulers, and validate experiment outputs."""

    rack_count = int(settings["racks"])

    if len(settings["ambient_temperatures"]) != rack_count:
        raise ValueError("Provide one ambient temperature per rack.")

    if len(settings["inlet_temperatures"]) != rack_count:
        raise ValueError("Provide one inlet temperature per rack.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_ROOT / f"experiment_{timestamp}"
    training_dir = run_dir / "training"

    run_dir.mkdir(parents=True, exist_ok=False)
    training_dir.mkdir(parents=True, exist_ok=False)

    common_args = [
        "--vms", str(settings["vms"]),
        "--start-timestamp", str(settings["start_timestamp"]),
        "--end-timestamp", str(settings["end_timestamp"]),
        "--servers", str(settings["servers"]),
        "--racks", str(rack_count),
        "--server-vcpus", str(settings["server_vcpus"]),
        "--server-memory", str(settings["server_memory"]),
        "--ambient-temperatures",
        *[str(value) for value in settings["ambient_temperatures"]],
        "--inlet-temperatures",
        *[str(value) for value in settings["inlet_temperatures"]],
        "--warm-threshold", str(settings["warm_threshold"]),
        "--hot-threshold", str(settings["hot_threshold"]),
        "--hotspot-threshold", str(settings["hotspot_threshold"]),
        "--server-heat-gain", str(settings["server_heat_gain"]),
        "--server-cooling-rate", str(settings["server_cooling_rate"]),
        "--rack-heat-gain", str(settings["rack_heat_gain"]),
        "--rack-cooling-rate", str(settings["rack_cooling_rate"]),
        "--thermal-step-minutes", str(settings["thermal_step_minutes"]),
        "--seed", str(settings["seed"]),
    ]

    training_command = [
        sys.executable,
        "-m",
        "src.train_q_learning_timeseries",
        *common_args,
        "--episodes", str(settings["episodes"]),
        "--learning-rate", str(settings["learning_rate"]),
        "--discount-factor", str(settings["discount_factor"]),
        "--epsilon", str(settings["epsilon"]),
        "--min-epsilon", str(settings["min_epsilon"]),
        "--epsilon-decay", str(settings["epsilon_decay"]),
        "--output-dir", str(training_dir),
    ]

    training_output = run_command(training_command)

    q_table = training_dir / "q_learning_timeseries_warm_table.json"

    if not q_table.is_file():
        raise FileNotFoundError(
            f"Training completed but Q-table was not found: {q_table}"
        )

    comparison_command = [
        sys.executable,
        "-m",
        "src.compare_schedulers_timeseries",
        *common_args,
        "--pue", str(settings["pue"]),
        "--q-table", str(q_table),
        "--output-dir", str(run_dir),
        "--result-file", "scheduler_comparison.csv",
        "--timeseries-file", "scheduler_metrics.csv",
    ]

    comparison_output = run_command(comparison_command)

    required_files = [
        run_dir / "scheduler_comparison.csv",
        run_dir / "scheduler_metrics.csv",
        run_dir / "scheduler_metrics_details.json",
    ]

    missing = [str(path) for path in required_files if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Comparison did not produce all expected files:\n"
            + "\n".join(missing)
        )

    reward_config = QLearningConfig()

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "settings": settings,
        "reward_weights": {
            "temperature_weight": reward_config.temperature_weight,
            "utilization_weight": reward_config.utilization_weight,
            "balance_weight": reward_config.balance_weight,
            "fragmentation_weight": reward_config.fragmentation_weight,
        },
        "training_directory": str(training_dir.relative_to(ROOT)),
        "q_table": str(q_table.relative_to(ROOT)),
        "result_directory": str(run_dir.relative_to(ROOT)),
    }

    metadata_file = run_dir / "experiment_settings.json"

    with metadata_file.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {
        "run_dir": run_dir,
        "training_output": training_output,
        "comparison_output": comparison_output,
        "metadata_file": metadata_file,
    }
