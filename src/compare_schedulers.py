
"""Compare First-Fit and trained Q-Learning with thermal progression."""

import argparse
import math
import json
import warnings
from pathlib import Path
from dataclasses import asdict

import pandas as pd

from src.azure_adapter import load_azure_workload, row_to_vm
from src.models import Rack, Server, VM
from src.energy_model import (
    estimate_server_power,
    calculate_energy_kwh,
    calculate_facility_energy_kwh,
    calculate_facility_overhead_kwh,
)
from src.q_learning_scheduler import QLearningConfig, QLearningScheduler
from src.infrastructure import (
    InfrastructureConfig,
    build_racks,
    flatten_servers,
    advance_thermal_model as advance_shared_thermal_model,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"

Q_TABLE_FILE = OUTPUT_DIR / "q_learning_table.json"
RESULT_FILE = OUTPUT_DIR / "scheduler_comparison.csv"

VM_LIMIT = 100
INFRASTRUCTURE_CONFIG = InfrastructureConfig()

THERMAL_STEP_MINUTES = 5.0
HOTSPOT_TEMPERATURE_C = INFRASTRUCTURE_CONFIG.hotspot_threshold_c

# Illustrative facility efficiency scenario.
PUE = 1.5


def parse_arguments(argv=None):
    """Parse configurable scheduler comparison parameters."""

    parser = argparse.ArgumentParser(
        description="Compare First-Fit and trained Q-Learning."
    )

    parser.add_argument("--vms", type=int, default=VM_LIMIT)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--servers", type=int, default=10)
    parser.add_argument("--racks", type=int, default=2)
    parser.add_argument("--server-vcpus", type=int, default=32)
    parser.add_argument("--server-memory", type=float, default=128.0)

    parser.add_argument("--ambient-temperature", type=float, default=25.0)
    parser.add_argument("--inlet-temperature", type=float, default=25.0)

    parser.add_argument("--warm-threshold", type=float, default=28.0)
    parser.add_argument("--hot-threshold", type=float, default=32.0)
    parser.add_argument("--hotspot-threshold", type=float, default=35.0)

    parser.add_argument("--server-heat-gain", type=float, default=0.12)
    parser.add_argument("--server-cooling-rate", type=float, default=0.08)
    parser.add_argument("--rack-heat-gain", type=float, default=0.02)
    parser.add_argument("--rack-cooling-rate", type=float, default=0.08)
    parser.add_argument("--thermal-step", type=float, default=5.0)

    parser.add_argument("--pue", type=float, default=PUE)
    parser.add_argument("--q-table", type=Path, default=Q_TABLE_FILE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)

    return parser.parse_args(argv)


def build_cli_configs(args):
    """Build infrastructure configuration from CLI arguments."""

    if args.servers < args.racks:
        raise ValueError("Each rack must contain at least one server.")

    if args.racks < 2:
        raise ValueError("At least two racks are required.")

    base, remainder = divmod(args.servers, args.racks)

    servers_per_rack = tuple(
        base + (1 if index < remainder else 0)
        for index in range(args.racks)
    )

    return InfrastructureConfig(
        servers_per_rack=servers_per_rack,
        server_vcpus=args.server_vcpus,
        server_memory_gb=args.server_memory,
        warm_threshold_c=args.warm_threshold,
        hot_threshold_c=args.hot_threshold,
        hotspot_threshold_c=args.hotspot_threshold,
        server_heat_gain_c=args.server_heat_gain,
        server_cooling_rate=args.server_cooling_rate,
        rack_heat_gain_c=args.rack_heat_gain,
        rack_cooling_rate=args.rack_cooling_rate,
        thermal_step_minutes=args.thermal_step,
        rack_ambient_temperatures_c=(
            args.ambient_temperature,
        ) * args.racks,
        rack_inlet_temperatures_c=(
            args.inlet_temperature,
        ) * args.racks,
    )


def validate_comparison_parameters(vms, seed, pue):
    """Validate comparison inputs."""

    for name, value in (("vms", vms), ("seed", seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer.")

    if vms <= 0:
        raise ValueError("vms must be positive.")

    if (
        isinstance(pue, bool)
        or not isinstance(pue, (int, float))
        or not math.isfinite(pue)
        or pue < 1.0
    ):
        raise ValueError("pue must be a finite number greater than or equal to 1.")



def load_vms(max_vms: int = VM_LIMIT) -> list[VM]:
    """Load the same ordered VM workload for both schedulers."""

    data, _ = load_azure_workload(max_vms=max_vms)

    if data.empty:
        raise ValueError("No supported Azure workload records found.")

    data = data.sort_values(["timestamp", "vm id"])

    first_rows = (
        data.drop_duplicates("vm id", keep="first")
        .sort_values("vm id")
    )

    return [
        row_to_vm(row)
        for _, row in first_rows.iterrows()
    ]


def clone_vms(vms: list[VM]) -> list[VM]:
    """Create independent VM objects for a scheduler run."""

    return [
        VM(
            vm_id=vm.vm_id,
            vcpus=vm.vcpus,
            memory_gb=vm.memory_gb,
            cpu_utilization=vm.cpu_utilization,
            created_at=vm.created_at,
            deleted_at=vm.deleted_at,
        )
        for vm in vms
    ]


def build_infrastructure(
    infrastructure_config: InfrastructureConfig | None = None,
):
    """Build fresh racks and servers from the selected configuration."""

    config = infrastructure_config or INFRASTRUCTURE_CONFIG
    racks = build_racks(config)
    servers = flatten_servers(racks)

    return racks, servers


def record_energy(
    servers: list[Server],
    energy_readings: list[float],
    thermal_step_minutes: float = THERMAL_STEP_MINUTES,
):
    """Record total server energy for one simulation interval."""

    interval_energy = 0.0

    for server in servers:
        power = estimate_server_power(server.cpu_utilization)

        interval_energy += calculate_energy_kwh(
            power,
            thermal_step_minutes,
        )

    energy_readings.append(interval_energy)


def advance_and_record_thermal(
    racks,
    servers,
    temperature_readings,
    hotspot_server_ids,
    rack_temperature_readings,
    infrastructure_config: InfrastructureConfig | None = None,
):
    """Advance thermal conditions and record server/rack temperatures."""

    config = infrastructure_config or INFRASTRUCTURE_CONFIG

    advance_shared_thermal_model(
        racks,
        time_step_minutes=config.thermal_step_minutes,
        config=config,
    )

    for server in servers:
        temperature_readings.append(server.temperature_c)

        if server.temperature_c >= config.hotspot_threshold_c:
            hotspot_server_ids.add(server.server_id)

    for rack in racks:
        rack_temperature_readings.append(rack.inlet_temperature_c)


def calculate_metrics(
    scheduler_name: str,
    servers: list[Server],
    placed: int,
    rejected: int,
    total_vms: int,
    temperature_readings: list[float],
    hotspot_server_ids: set[str],
    rack_temperature_readings: list[float],
    energy_readings: list[float],
    pue: float = PUE,
) -> dict:
    """Calculate placement, resource, thermal and energy metrics."""

    if not temperature_readings:
        temperature_readings = [
            server.temperature_c for server in servers
        ]

    total_it_energy = sum(energy_readings)

    return {
        "scheduler": scheduler_name,
        "total_vms": total_vms,
        "placed_vms": placed,
        "rejected_vms": rejected,
        "placement_success_percent": 100 * placed / total_vms,
        "average_cpu_utilization_percent": sum(
            server.cpu_utilization for server in servers
        ) / len(servers),
        "average_memory_utilization_percent": sum(
            server.memory_utilization for server in servers
        ) / len(servers),
        "maximum_cpu_utilization_percent": max(
            server.cpu_utilization for server in servers
        ),
        "maximum_memory_utilization_percent": max(
            server.memory_utilization for server in servers
        ),
        "average_temperature_c": (
            sum(temperature_readings) / len(temperature_readings)
        ),
        "maximum_temperature_c": max(temperature_readings),
        "average_rack_inlet_temperature_c": (
            sum(rack_temperature_readings)
            / len(rack_temperature_readings)
        ),
        "maximum_rack_inlet_temperature_c": max(
            rack_temperature_readings
        ),
        "it_energy_kwh": total_it_energy,
        "facility_overhead_kwh": calculate_facility_overhead_kwh(
            total_it_energy,
            pue,
        ),
        "total_facility_energy_kwh": calculate_facility_energy_kwh(
            total_it_energy,
            pue,
        ),
        "pue": pue,
        "average_it_energy_per_interval_kwh": (
            total_it_energy / len(energy_readings)
            if energy_readings else 0.0
        ),
        "hotspot_server_count": len(hotspot_server_ids),
        "used_servers": sum(bool(server.vms) for server in servers),
    }



def collect_server_details(
    scheduler_name: str,
    servers: list[Server],
) -> list[dict]:
    """Collect final resource allocation details for every server."""

    details = []

    for server in servers:
        details.append({
            "scheduler": scheduler_name,
            "rack_id": server.rack_id,
            "server_id": server.server_id,
            "vm_count": len(server.vms),
            "vm_ids": ";".join(vm.vm_id for vm in server.vms),
            "allocated_vcpus": server.allocated_vcpus,
            "remaining_vcpus": (
                server.total_vcpus - server.allocated_vcpus
            ),
            "total_vcpus": server.total_vcpus,
            "allocated_memory_gb": server.allocated_memory_gb,
            "remaining_memory_gb": (
                server.total_memory_gb - server.allocated_memory_gb
            ),
            "total_memory_gb": server.total_memory_gb,
            "cpu_utilization_percent": server.cpu_utilization,
            "memory_utilization_percent": server.memory_utilization,
            "temperature_c": server.temperature_c,
            "thermal_zone": server.thermal_zone,
        })

    return details


def run_first_fit(
    vms: list[VM],
    infrastructure_config: InfrastructureConfig | None = None,
    pue: float = PUE,
    server_details: list[dict] | None = None,
) -> dict:
    """Place VMs using First-Fit and advance the thermal model."""

    config = infrastructure_config or INFRASTRUCTURE_CONFIG
    racks, servers = build_infrastructure(config)

    placed = 0
    rejected = 0
    temperature_readings = []
    hotspot_server_ids = set()
    rack_temperature_readings = []
    energy_readings = []

    for vm in clone_vms(vms):
        for server in servers:
            if server.place_vm(vm):
                placed += 1
                break
        else:
            rejected += 1

        # One configured thermal interval per scheduling decision.
        record_energy(
            servers,
            energy_readings,
            config.thermal_step_minutes,
        )

        advance_and_record_thermal(
            racks,
            servers,
            temperature_readings,
            hotspot_server_ids,
            rack_temperature_readings,
            config,
        )

    if server_details is not None:
        server_details.extend(
            collect_server_details("First-Fit", servers)
        )

    return calculate_metrics(
        "First-Fit",
        servers,
        placed,
        rejected,
        len(vms),
        temperature_readings,
        hotspot_server_ids,
        rack_temperature_readings,
        energy_readings,
        pue,
    )



def validate_training_metadata(
    q_table_file: Path,
    infrastructure_config: InfrastructureConfig,
) -> None:
    """Validate saved training infrastructure against evaluation infrastructure."""

    metadata_file = q_table_file.with_name(
        f"{q_table_file.stem}_config.json"
    )

    if not metadata_file.is_file():
        warnings.warn(
            f"No training metadata found for {q_table_file.name}. "
            "Infrastructure compatibility cannot be verified for this "
            "older Q-table.",
            RuntimeWarning,
            stacklevel=2,
        )
        return

    try:
        with metadata_file.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(
            f"Training metadata contains invalid JSON or cannot be read: "
            f"{metadata_file}"
        ) from exc

    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported or invalid training metadata format: {metadata_file}"
        )

    saved_infrastructure = metadata.get("infrastructure")
    if not isinstance(saved_infrastructure, dict):
        raise ValueError(
            "Training metadata must contain an infrastructure object."
        )

    saved_training = metadata.get("training")
    if not isinstance(saved_training, dict):
        raise ValueError(
            "Training metadata must contain a training object."
        )

    current_infrastructure = json.loads(
        json.dumps(asdict(infrastructure_config))
    )

    if saved_infrastructure != current_infrastructure:
        differing_fields = sorted(
            key
            for key in set(saved_infrastructure) | set(current_infrastructure)
            if saved_infrastructure.get(key) != current_infrastructure.get(key)
        )
        raise ValueError(
            "Q-table infrastructure configuration is incompatible with "
            "the current comparison configuration. Mismatched fields: "
            + ", ".join(differing_fields)
            + ". Retrain the policy using the comparison infrastructure."
        )


def load_trained_scheduler(
    q_table_file: Path = Q_TABLE_FILE,
    infrastructure_config: InfrastructureConfig | None = None,
    seed: int = 42,
) -> QLearningScheduler:
    """Load and validate a saved Q-table into a greedy scheduler."""

    config = infrastructure_config or INFRASTRUCTURE_CONFIG
    q_table_file = Path(q_table_file)

    if not q_table_file.is_file():
        raise FileNotFoundError(
            f"Trained Q-table not found: {q_table_file}"
        )

    try:
        with q_table_file.open("r", encoding="utf-8") as file:
            saved_table = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Q-table contains invalid JSON: {q_table_file}"
        ) from exc

    if not isinstance(saved_table, dict) or not saved_table:
        raise ValueError(
            "The saved Q-table must be a non-empty JSON object."
        )

    validate_training_metadata(
        q_table_file=q_table_file,
        infrastructure_config=config,
    )

    racks = build_racks(config)
    servers = flatten_servers(racks)

    scheduler = QLearningScheduler(
        config=QLearningConfig(
            epsilon=0.0,
            warm_temperature_c=config.warm_threshold_c,
            hot_temperature_c=config.hot_threshold_c,
            hotspot_temperature_c=config.hotspot_threshold_c,
        ),
        seed=seed,
    )

    probe_vm = VM(
        vm_id="q-table-validation-vm",
        vcpus=1,
        memory_gb=1.0,
        cpu_utilization=0.0,
    )

    expected_dimensions = len(
        scheduler.state(
            probe_vm,
            servers,
            racks,
            candidate_server=servers[0],
        )
    )

    valid_server_ids = {
        server.server_id for server in servers
    }

    validated_table = {}

    for state_key, actions in saved_table.items():
        if not isinstance(state_key, str):
            raise ValueError(
                "Every Q-table state key must be a string."
            )

        try:
            state = tuple(
                int(value.strip())
                for value in state_key.split(",")
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid Q-table state key: {state_key!r}"
            ) from exc

        if len(state) != expected_dimensions:
            raise ValueError(
                f"Incompatible Q-table state dimensions: "
                f"found {len(state)}, expected {expected_dimensions}. "
                "Retrain the Q-Learning policy using the current "
                "scheduler implementation."
            )

        if not isinstance(actions, dict) or not actions:
            raise ValueError(
                f"State {state_key!r} must contain at least one action."
            )

        validated_actions = {}

        for action_id, q_value in actions.items():
            if action_id not in valid_server_ids:
                raise ValueError(
                    f"Unknown server action {action_id!r} in state "
                    f"{state_key!r}. The Q-table and infrastructure "
                    "server configuration must match."
                )

            if (
                isinstance(q_value, bool)
                or not isinstance(q_value, (int, float))
                or not math.isfinite(q_value)
            ):
                raise ValueError(
                    f"Invalid Q-value for action {action_id!r} "
                    f"in state {state_key!r}."
                )

            validated_actions[action_id] = float(q_value)

        validated_table[state] = validated_actions

    scheduler.q_table = validated_table

    print(
        f"Validated Q-table: {len(validated_table)} states, "
        f"{expected_dimensions} features, "
        f"{len(valid_server_ids)} configured servers."
    )

    return scheduler



def run_q_learning(
    vms: list[VM],
    infrastructure_config: InfrastructureConfig | None = None,
    q_table_file: Path = Q_TABLE_FILE,
    seed: int = 42,
    pue: float = PUE,
    server_details: list[dict] | None = None,
) -> dict:
    """Place VMs using a trained greedy Q-Learning scheduler."""

    config = infrastructure_config or INFRASTRUCTURE_CONFIG

    scheduler = load_trained_scheduler(
        q_table_file=q_table_file,
        infrastructure_config=config,
        seed=seed,
    )

    racks, servers = build_infrastructure(config)

    placed = 0
    rejected = 0
    temperature_readings = []
    hotspot_server_ids = set()
    rack_temperature_readings = []
    energy_readings = []

    for vm in clone_vms(vms):
        selected_server = scheduler.choose_server(
            vm,
            servers,
            explore=False,
            racks=racks,
        )

        if selected_server is not None and selected_server.place_vm(vm):
            placed += 1
        else:
            rejected += 1

        # Advance time after every decision, including rejected VMs.
        record_energy(
            servers,
            energy_readings,
            config.thermal_step_minutes,
        )

        advance_and_record_thermal(
            racks,
            servers,
            temperature_readings,
            hotspot_server_ids,
            rack_temperature_readings,
            config,
        )

    if server_details is not None:
        server_details.extend(
            collect_server_details("Q-Learning", servers)
        )

    return calculate_metrics(
        "Q-Learning",
        servers,
        placed,
        rejected,
        len(vms),
        temperature_readings,
        hotspot_server_ids,
        rack_temperature_readings,
        energy_readings,
        pue,
    )




def main(
    max_vms: int = VM_LIMIT,
    seed: int = 42,
    infrastructure_config: InfrastructureConfig | None = None,
    q_table_file: Path = Q_TABLE_FILE,
    output_dir: Path = OUTPUT_DIR,
    output_file: str = "scheduler_comparison.csv",
    pue: float = PUE,
) -> pd.DataFrame:
    """Run a fair First-Fit versus trained Q-Learning comparison."""

    validate_comparison_parameters(max_vms, seed, pue)

    config = infrastructure_config or INFRASTRUCTURE_CONFIG

    if not isinstance(q_table_file, Path):
        q_table_file = Path(q_table_file)

    if not isinstance(output_dir, Path):
        output_dir = Path(output_dir)

    if not isinstance(output_file, str) or not output_file.strip():
        raise ValueError("output_file must be a non-empty filename.")

    if Path(output_file).name != output_file:
        raise ValueError("output_file must be a filename, not a path.")

    output_dir.mkdir(parents=True, exist_ok=True)

    result_file = output_dir / output_file

    vms = load_vms(max_vms=max_vms)

    if not vms:
        raise ValueError("No VMs available for comparison.")

    server_count = config.server_count

    print("=== Thermal-aware scheduler comparison ===")
    print(f"VMs: {len(vms)}")
    print(f"Servers: {server_count}")
    print(f"Racks: {len(config.servers_per_rack)}")
    print(
        f"Server capacity: {config.server_vcpus} vCPUs, "
        f"{config.server_memory_gb:.2f} GB memory"
    )
    print("Same VM order and fresh infrastructure for both methods.")
    print(
        f"Thermal interval: {config.thermal_step_minutes} minutes "
        "per scheduling decision"
    )
    print(
        f"Temperature thresholds: warm={config.warm_threshold_c} C, "
        f"hot={config.hot_threshold_c} C, "
        f"hotspot={config.hotspot_threshold_c} C"
    )
    print(f"PUE: {pue}")
    print(f"Q-table: {q_table_file}")

    server_details = []

    results = [
        run_first_fit(
            vms,
            infrastructure_config=config,
            pue=pue,
            server_details=server_details,
        ),
        run_q_learning(
            vms,
            infrastructure_config=config,
            q_table_file=q_table_file,
            seed=seed,
            pue=pue,
            server_details=server_details,
        ),
    ]

    results_df = pd.DataFrame(results)
    results_df.to_csv(result_file, index=False)

    server_details_file = output_dir / "server_utilization_details.csv"
    server_details_df = pd.DataFrame(server_details)
    server_details_df.to_csv(server_details_file, index=False)

    display_columns = [
        "scheduler",
        "placed_vms",
        "rejected_vms",
        "placement_success_percent",
        "it_energy_kwh",
        "facility_overhead_kwh",
        "total_facility_energy_kwh",
        "pue",
        "average_it_energy_per_interval_kwh",
        "average_temperature_c",
        "maximum_temperature_c",
        "average_rack_inlet_temperature_c",
        "maximum_rack_inlet_temperature_c",
        "hotspot_server_count",
        "average_cpu_utilization_percent",
        "average_memory_utilization_percent",
        "maximum_cpu_utilization_percent",
        "maximum_memory_utilization_percent",
        "used_servers",
    ]

    print("\n=== Results ===")
    print(
        results_df[display_columns].round(2).to_string(index=False)
    )

    print(f"\nResults saved to: {result_file}")
    print(f"Server details saved to: {server_details_file}")

    return results_df


def main_from_cli():
    """Run comparison using command-line configuration."""

    args = parse_arguments()
    validate_comparison_parameters(args.vms, args.seed, args.pue)

    infrastructure_config = build_cli_configs(args)

    main(
        max_vms=args.vms,
        seed=args.seed,
        infrastructure_config=infrastructure_config,
        q_table_file=args.q_table,
        output_dir=args.output_dir,
        pue=args.pue,
    )


if __name__ == "__main__":
    main_from_cli()
