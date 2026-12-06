
import pandas as pd
import pytest

from src.azure_adapter import (
    CPU_BUCKET,
    MEMORY_BUCKET,
    load_azure_workload,
    row_to_vm,
)


def create_workload_csv(tmp_path, rows, columns=None):
    if columns is None:
        columns = [
            "timestamp",
            "vm id",
            "avg cpu",
            CPU_BUCKET,
            MEMORY_BUCKET,
            "timestamp vm created",
            "timestamp vm deleted",
        ]

    path = tmp_path / "azure_workload.csv"
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
    return path


def valid_row(timestamp, vm_id, cpu=25, vcpus=2, memory=4):
    return [
        timestamp,
        vm_id,
        cpu,
        vcpus,
        memory,
        0,
        3600,
    ]


def test_load_supported_and_overflow_records(tmp_path):
    path = create_workload_csv(
        tmp_path,
        [
            valid_row(0, "vm-1", vcpus=2, memory=4),
            valid_row(300, "vm-1", vcpus=2, memory=4),
            valid_row(0, "vm-2", vcpus=32, memory=128),
        ],
    )

    supported, overflow = load_azure_workload(path)

    assert len(supported) == 2
    assert supported["vm id"].nunique() == 1
    assert len(overflow) == 1
    assert overflow.iloc[0]["vm id"] == "vm-2"


def test_load_workload_preserves_all_readings_for_selected_vms(tmp_path):
    path = create_workload_csv(
        tmp_path,
        [
            valid_row(0, "vm-1"),
            valid_row(300, "vm-1"),
            valid_row(600, "vm-1"),
            valid_row(0, "vm-2"),
            valid_row(300, "vm-2"),
        ],
    )

    supported, overflow = load_azure_workload(path, max_vms=1)

    assert supported["vm id"].nunique() == 1
    assert len(supported) == 3
    assert overflow.empty


def test_load_workload_does_not_limit_by_default(tmp_path):
    path = create_workload_csv(
        tmp_path,
        [
            valid_row(0, "vm-1"),
            valid_row(0, "vm-2"),
            valid_row(0, "vm-3"),
        ],
    )

    supported, _ = load_azure_workload(path)

    assert supported["vm id"].nunique() == 3


def test_load_workload_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Workload file not found"):
        load_azure_workload(tmp_path / "missing.csv")


@pytest.mark.parametrize("max_vms", [0, -1])
def test_load_workload_rejects_nonpositive_vm_limit(tmp_path, max_vms):
    with pytest.raises(ValueError, match="max_vms must be positive"):
        load_azure_workload(tmp_path / "unused.csv", max_vms=max_vms)


def test_load_workload_rejects_missing_required_columns(tmp_path):
    path = create_workload_csv(
        tmp_path,
        [[0, "vm-1", 25]],
        columns=["timestamp", "vm id", "avg cpu"],
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        load_azure_workload(path)


def test_load_workload_excludes_invalid_records(tmp_path):
    path = create_workload_csv(
        tmp_path,
        [
            valid_row(0, "vm-valid", cpu=25),
            valid_row(-1, "vm-negative-time"),
            valid_row(300, "vm-invalid-cpu", cpu=101),
            valid_row(600, None),
            valid_row(900, "vm-invalid-text", cpu="invalid"),
        ],
    )

    supported, _ = load_azure_workload(path)

    assert supported["vm id"].tolist() == ["vm-valid"]


def test_load_workload_accepts_numeric_bucket_strings(tmp_path):
    row = valid_row(0, "vm-1")
    row[3] = " 2 "
    row[4] = " 4 "

    path = create_workload_csv(tmp_path, [row])

    supported, _ = load_azure_workload(path)

    assert supported.iloc[0][CPU_BUCKET] == 2
    assert supported.iloc[0][MEMORY_BUCKET] == 4


def test_row_to_vm_converts_resources_and_lifecycle():
    row = pd.Series(
        {
            "vm id": "vm-123",
            CPU_BUCKET: 4,
            MEMORY_BUCKET: 8,
            "avg cpu": 37.5,
            "timestamp vm created": 300,
            "timestamp vm deleted": 7200,
        }
    )

    vm = row_to_vm(row)

    assert vm.vm_id == "vm-123"
    assert vm.vcpus == 4
    assert vm.memory_gb == 8.0
    assert vm.cpu_utilization == 37.5
    assert vm.created_at == 300
    assert vm.deleted_at == 7200


def test_row_to_vm_handles_missing_lifecycle_timestamps():
    row = pd.Series(
        {
            "vm id": "vm-456",
            CPU_BUCKET: 2,
            MEMORY_BUCKET: 4,
            "avg cpu": 10,
            "timestamp vm created": None,
            "timestamp vm deleted": None,
        }
    )

    vm = row_to_vm(row)

    assert vm.created_at is None
    assert vm.deleted_at is None


@pytest.mark.parametrize("cpu_bucket", [1, 16, 32])
def test_row_to_vm_rejects_unsupported_cpu_bucket(cpu_bucket):
    row = pd.Series(
        {
            "vm id": "vm-1",
            CPU_BUCKET: cpu_bucket,
            MEMORY_BUCKET: 4,
            "avg cpu": 10,
        }
    )

    with pytest.raises(ValueError, match="Unsupported vCPU bucket"):
        row_to_vm(row)


@pytest.mark.parametrize("memory_bucket", [1, 16, 128])
def test_row_to_vm_rejects_unsupported_memory_bucket(memory_bucket):
    row = pd.Series(
        {
            "vm id": "vm-1",
            CPU_BUCKET: 2,
            MEMORY_BUCKET: memory_bucket,
            "avg cpu": 10,
        }
    )

    with pytest.raises(ValueError, match="Unsupported memory bucket"):
        row_to_vm(row)
