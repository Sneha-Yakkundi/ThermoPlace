
import json

import pytest

from src.compare_schedulers_timeseries import (
    build_infrastructure_config,
    load_trained_scheduler,
    validate_comparison_parameters,
)
from src.infrastructure import InfrastructureConfig


def write_q_table(tmp_path, content):
    q_table_file = tmp_path / "q_table.json"
    q_table_file.write_text(content, encoding="utf-8")
    return q_table_file


def valid_q_table():
    state = ",".join(["0"] * 14)
    return {
        state: {
            "server-01": 1.25,
            "server-02": 0.50,
        }
    }


def test_load_valid_temporal_q_table(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps(valid_q_table()),
    )

    scheduler = load_trained_scheduler(
        q_table_file=q_table_file,
        infrastructure_config=InfrastructureConfig(),
        seed=42,
    )

    state = tuple([0] * 14)

    assert len(scheduler.q_table) == 1
    assert state in scheduler.q_table
    assert scheduler.q_table[state]["server-01"] == 1.25
    assert scheduler.q_table[state]["server-02"] == 0.50
    assert scheduler.config.epsilon == 0.0


def test_missing_q_table_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_trained_scheduler(
            q_table_file=tmp_path / "missing.json"
        )


def test_invalid_json_raises_value_error(tmp_path):
    q_table_file = write_q_table(tmp_path, "{invalid json")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_trained_scheduler(q_table_file=q_table_file)


@pytest.mark.parametrize("content", ["{}", "[]", "null"])
def test_empty_or_non_object_q_table_is_rejected(tmp_path, content):
    q_table_file = write_q_table(tmp_path, content)

    with pytest.raises(ValueError, match="non-empty JSON object"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_invalid_state_key_is_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({"not,a,valid,state": {"server-01": 1.0}}),
    )

    with pytest.raises(ValueError, match="Invalid Q-table state"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_incompatible_state_dimensions_are_rejected(tmp_path):
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({"1,2,3": {"server-01": 1.0}}),
    )

    with pytest.raises(ValueError, match="dimensions"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_empty_action_dictionary_is_rejected(tmp_path):
    state = ",".join(["0"] * 14)
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({state: {}}),
    )

    with pytest.raises(ValueError, match="empty actions"):
        load_trained_scheduler(q_table_file=q_table_file)


def test_unknown_server_action_is_rejected(tmp_path):
    state = ",".join(["0"] * 14)
    q_table_file = write_q_table(
        tmp_path,
        json.dumps({state: {"server-99": 1.0}}),
    )

    with pytest.raises(ValueError, match="unknown server"):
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


def test_build_default_infrastructure_config():
    config = build_infrastructure_config()

    assert config.servers_per_rack == (5, 5)
    assert config.server_count == 10
    assert config.server_vcpus == 32
    assert config.server_memory_gb == 128.0


def test_build_custom_infrastructure_config():
    config = build_infrastructure_config(
        server_count=12,
        rack_count=3,
        server_vcpus=16,
        server_memory_gb=64.0,
    )

    assert config.servers_per_rack == (4, 4, 4)
    assert config.server_count == 12
    assert config.server_vcpus == 16
    assert config.server_memory_gb == 64.0
    assert config.rack_ambient_temperatures_c == (24.0, 30.0, 25.0)
    assert config.rack_inlet_temperatures_c == (25.0, 32.0, 25.0)


@pytest.mark.parametrize(
    "max_vms, seed, pue",
    [
        (0, 42, 1.5),
        (-1, 42, 1.5),
        (True, 42, 1.5),
        (100, 1.5, 1.5),
        (100, 42, 0.9),
        (100, 42, float("nan")),
        (100, 42, float("inf")),
        (100, 42, True),
    ],
)
def test_invalid_comparison_parameters_are_rejected(
    max_vms,
    seed,
    pue,
):
    with pytest.raises(ValueError):
        validate_comparison_parameters(max_vms, seed, pue)


def test_valid_comparison_parameters():
    validate_comparison_parameters(
        max_vms=100,
        seed=42,
        pue=1.5,
    )
