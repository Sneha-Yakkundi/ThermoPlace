import json
from dataclasses import asdict

import pytest

from src.compare_schedulers import load_trained_scheduler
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
    state = ",".join(["0"] * 13)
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
    state = tuple([0] * 13)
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
    state = ",".join(["0"] * 13)
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({state: {}}),
    )

    with pytest.raises(ValueError, match="at least one action"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_unknown_server_action_is_rejected(tmp_path):
    state = ",".join(["0"] * 13)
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
    state = ",".join(["0"] * 13)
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
