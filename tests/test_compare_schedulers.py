import json

import pytest

from src.compare_schedulers import load_trained_scheduler
from src.infrastructure import InfrastructureConfig


def write_q_table(tmp_path, content):
    q_table_file = tmp_path / "q_table.json"
    q_table_file.write_text(content, encoding="utf-8")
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
