import json
from dataclasses import asdict

import pytest

from src.compare_schedulers import (
    collect_server_details,
    load_trained_scheduler,
)
from src.infrastructure import InfrastructureConfig


def write_q_table(tmp_path, content, *, metadata=True):
    q_table_file = tmp_path / "q_table.json"
    q_table_file.write_text(content, encoding="utf-8")

    if metadata:
        metadata_file = tmp_path / "q_table_config.json"
        metadata_content = {
            "schema_version": 1,
            "infrastructure": json.loads(
                json.dumps(asdict(InfrastructureConfig()))
            ),
            "training": {},
        }
        metadata_file.write_text(
            json.dumps(metadata_content),
            encoding="utf-8",
        )

    return q_table_file


def valid_q_table():
    state = ",".join(["0"] * 14)
    return {
        state: {
            "server-01": 1.25,
            "server-02": 0.50,
        }
    }


def test_load_valid_q_table(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )

    scheduler = load_trained_scheduler(
        q_table_file=q_table_file,
        infrastructure_config=InfrastructureConfig(),
        seed=42,
    )

    assert len(scheduler.q_table) == 1
    state = tuple([0] * 14)
    assert state in scheduler.q_table
    assert scheduler.q_table[state]["server-01"] == 1.25
    assert scheduler.q_table[state]["server-02"] == 0.50
    assert scheduler.config.epsilon == 0.0


def test_missing_q_table_raises_file_not_found(tmp_path):
    missing_file = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_trained_scheduler(q_table_file=missing_file)


def test_invalid_json_raises_value_error(tmp_path):
    q_table_file = write_q_table(tmp_path, "{invalid json")

    with pytest.raises(ValueError, match="invalid JSON"):
        load_trained_scheduler(q_table_file=q_table_file)


@pytest.mark.parametrize("content", ["{}", "[]", "null", ""])
def test_empty_or_non_object_q_table_is_rejected(tmp_path, content):
    q_table_file = write_q_table(
        tmp_path,
        content if content else "{}",
    )

    with pytest.raises(ValueError, match="non-empty JSON object"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_invalid_state_key_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({"not,a,valid,state": {"server-01": 1.0}}),
    )

    with pytest.raises(ValueError, match="Invalid Q-table state key"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_incompatible_state_dimensions_are_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({"1,2,3": {"server-01": 1.0}}),
    )

    with pytest.raises(ValueError, match="state dimensions"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_empty_action_dictionary_is_rejected(tmp_path):
    state = ",".join(["0"] * 14)
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({state: {}}),
    )

    with pytest.raises(ValueError, match="at least one action"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_unknown_server_action_is_rejected(tmp_path):
    state = ",".join(["0"] * 14)
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({state: {"server-99": 1.0}}),
    )

    with pytest.raises(ValueError, match="Unknown server action"):
        load_trained_scheduler(q_table_file=q_table_file)


@pytest.mark.parametrize(
    "q_value",
    [True, "1.5", float("nan"), float("inf"), float("-inf")],
)
def test_invalid_q_values_are_rejected(tmp_path, q_value):
    state = ",".join(["0"] * 14)
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({state: {"server-01": q_value}}),
    )

    with pytest.raises(ValueError, match="Invalid Q-value"):
        load_trained_scheduler(q_table_file=q_table_file)

def test_legacy_q_table_without_metadata_warns_and_loads(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
        metadata=False,
    )

    with pytest.warns(RuntimeWarning, match="compatibility cannot be verified"):
        scheduler = load_trained_scheduler(
            q_table_file=q_table_file,
            infrastructure_config=InfrastructureConfig(),
        )

    assert len(scheduler.q_table) == 1


def test_mismatched_thermal_threshold_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )

    incompatible_config = InfrastructureConfig(
        warm_threshold_c=30.0,
    )

    with pytest.raises(ValueError, match="warm_threshold_c"):
        load_trained_scheduler(
            q_table_file=q_table_file,
            infrastructure_config=incompatible_config,
        )


def test_mismatched_rack_distribution_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )

    incompatible_config = InfrastructureConfig(
        servers_per_rack=(4, 6),
    )

    with pytest.raises(ValueError, match="servers_per_rack"):
        load_trained_scheduler(
            q_table_file=q_table_file,
            infrastructure_config=incompatible_config,
        )


def test_malformed_training_metadata_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )
    metadata_file = tmp_path / "q_table_config.json"
    metadata_file.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Training metadata contains invalid JSON"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_unsupported_training_metadata_schema_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )
    metadata_file = tmp_path / "q_table_config.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["schema_version"] = 99
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported or invalid training metadata"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_missing_infrastructure_metadata_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )
    metadata_file = tmp_path / "q_table_config.json"
    metadata_file.write_text(
        json.dumps({"schema_version": 1, "training": {}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must contain an infrastructure object"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_missing_training_metadata_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )
    metadata_file = tmp_path / "q_table_config.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    del metadata["training"]
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a training object"):
        load_trained_scheduler(q_table_file=q_table_file)


@pytest.mark.parametrize("training_value", [None, [], "invalid"])
def test_non_object_training_metadata_is_rejected(tmp_path, training_value):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )
    metadata_file = tmp_path / "q_table_config.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["training"] = training_value
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a training object"):
        load_trained_scheduler(q_table_file=q_table_file)



def test_collect_server_details_reports_allocations():
    from src.models import Server, VM

    server = Server(
        server_id="server-01",
        rack_id="rack-01",
        total_vcpus=32,
        total_memory_gb=128,
    )
    vm = VM(
        vm_id="vm-test-01",
        vcpus=4,
        memory_gb=16,
        cpu_utilization=50,
    )
    assert server.place_vm(vm)

    details = collect_server_details("First-Fit", [server])

    assert len(details) == 1
    row = details[0]
    assert row["scheduler"] == "First-Fit"
    assert row["rack_id"] == "rack-01"
    assert row["server_id"] == "server-01"
    assert row["vm_count"] == 1
    assert row["vm_ids"] == "vm-test-01"
    assert row["allocated_vcpus"] == 4
    assert row["remaining_vcpus"] == 28
    assert row["allocated_memory_gb"] == 16
    assert row["remaining_memory_gb"] == 112
    assert row["cpu_utilization_percent"] == 6.25
    assert row["memory_utilization_percent"] == 12.5


def test_collect_server_details_includes_unused_servers():
    from src.models import Server

    server = Server(
        server_id="server-empty",
        rack_id="rack-02",
        total_vcpus=32,
        total_memory_gb=128,
    )

    details = collect_server_details("Q-Learning", [server])

    assert len(details) == 1
    assert details[0]["vm_count"] == 0
    assert details[0]["vm_ids"] == ""
    assert details[0]["allocated_vcpus"] == 0
    assert details[0]["remaining_vcpus"] == 32
    assert details[0]["allocated_memory_gb"] == 0
    assert details[0]["remaining_memory_gb"] == 128
    assert details[0]["cpu_utilization_percent"] == 0
    assert details[0]["memory_utilization_percent"] == 0


def test_q_table_with_consolidation_training_weight_loads(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )

    metadata_file = q_table_file.with_name("q_table_config.json")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    metadata["training"]["consolidation_weight"] = 2.5
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")

    scheduler = load_trained_scheduler(
        q_table_file=q_table_file,
        infrastructure_config=InfrastructureConfig(),
        seed=42,
    )

    assert scheduler.config.epsilon == 0.0
    assert len(scheduler.q_table) == 1


def test_main_writes_server_utilization_details_for_both_schedulers(
    tmp_path,
    monkeypatch,
):
    import pandas as pd

    import src.compare_schedulers as comparison
    from src.models import VM

    config = InfrastructureConfig(
        servers_per_rack=(1, 1),
        server_vcpus=8,
        server_memory_gb=16.0,
    )

    workload = [
        VM(
            vm_id="vm-01",
            vcpus=1,
            memory_gb=1.0,
            cpu_utilization=10.0,
        ),
        VM(
            vm_id="vm-02",
            vcpus=1,
            memory_gb=1.0,
            cpu_utilization=10.0,
        ),
    ]

    q_table_file = tmp_path / "q_table.json"
    q_table_file.write_text(
        json.dumps(valid_q_table()),
        encoding="utf-8",
    )

    metadata_file = tmp_path / "q_table_config.json"
    metadata_file.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "infrastructure": json.loads(
                    json.dumps(asdict(config))
                ),
                "training": {},
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        comparison,
        "load_vms",
        lambda max_vms: workload,
    )

    comparison.main(
        max_vms=2,
        seed=42,
        infrastructure_config=config,
        q_table_file=q_table_file,
        output_dir=tmp_path / "comparison",
        pue=1.5,
    )

    details_file = (
        tmp_path
        / "comparison"
        / "server_utilization_details.csv"
    )

    assert details_file.exists()

    details = pd.read_csv(details_file)

    assert len(details) == 4
    assert set(details["scheduler"]) == {
        "First-Fit",
        "Q-Learning",
    }

    assert details.groupby("scheduler").size().to_dict() == {
        "First-Fit": 2,
        "Q-Learning": 2,
    }

    assert set(details["server_id"]) == {
        "server-01",
        "server-02",
    }

    assert {
        "vm_count",
        "allocated_vcpus",
        "remaining_vcpus",
        "allocated_memory_gb",
        "remaining_memory_gb",
        "cpu_utilization_percent",
        "memory_utilization_percent",
        "temperature_c",
        "thermal_zone",
    }.issubset(details.columns)
