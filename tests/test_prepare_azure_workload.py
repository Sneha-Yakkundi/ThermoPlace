
import gzip

import pandas as pd
import pytest

from src import prepare_azure_workload as preparation


def write_cpu_file(path, rows, columns=None):
    if columns is None:
        columns = [
            "timestamp",
            "vm id",
            "min cpu",
            "max cpu",
            "avg cpu",
        ]

    pd.DataFrame(rows, columns=columns).to_csv(
        path,
        index=False,
    )


def write_metadata_file(path, rows):
    metadata = pd.DataFrame(
        rows,
        columns=preparation.VM_COLUMNS,
    )

    metadata.to_csv(
        path,
        index=False,
        header=False,
        compression="gzip",
    )


def configure_paths(monkeypatch, tmp_path):
    cpu_file = tmp_path / "cpu.csv"
    vm_file = tmp_path / "metadata.csv.gz"
    output_file = tmp_path / "output" / "workload.csv"

    monkeypatch.setattr(preparation, "CPU_FILE", cpu_file)
    monkeypatch.setattr(preparation, "VM_FILE", vm_file)
    monkeypatch.setattr(preparation, "OUTPUT_FILE", output_file)

    return cpu_file, vm_file, output_file


def metadata_row(vm_id, created=0, deleted=1000):
    return [
        vm_id,
        "subscription-1",
        "deployment-1",
        created,
        deleted,
        90,
        50,
        95,
        "Delay-insensitive",
        4,
        8,
    ]


def test_main_joins_cpu_readings_with_vm_metadata(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, output_file = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [
            [0, "vm-1", 10, 80, 40],
            [300, "vm-1", 20, 90, 50],
            [0, "vm-2", 5, 60, 30],
        ],
    )

    write_metadata_file(
        vm_file,
        [
            metadata_row("vm-1", 0, 900),
            metadata_row("vm-2", 100, 1200),
        ],
    )

    preparation.main()

    result = pd.read_csv(
        output_file,
        dtype={"vm id": "string"},
    )

    assert len(result) == 3
    assert result["vm id"].nunique() == 2
    assert result["vm id"].tolist() == [
        "vm-1",
        "vm-1",
        "vm-2",
    ]

    assert result["timestamp vm created"].tolist() == [
        0, 0, 100
    ]

    assert result["timestamp vm deleted"].tolist() == [
        900, 900, 1200
    ]


def test_main_preserves_cpu_records_without_matching_metadata(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, output_file = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [
            [0, "vm-1", 10, 80, 40],
            [300, "vm-missing", 20, 90, 50],
        ],
    )

    write_metadata_file(
        vm_file,
        [metadata_row("vm-1")],
    )

    preparation.main()

    result = pd.read_csv(
        output_file,
        dtype={"vm id": "string"},
    )

    assert len(result) == 2

    unmatched = result[result["vm id"] == "vm-missing"]

    assert len(unmatched) == 1
    assert pd.isna(
        unmatched.iloc[0]["timestamp vm created"]
    )
    assert pd.isna(
        unmatched.iloc[0]["timestamp vm deleted"]
    )


def test_main_rejects_missing_cpu_file(
    monkeypatch,
    tmp_path,
):
    cpu_file, _, _ = configure_paths(
        monkeypatch,
        tmp_path,
    )

    with pytest.raises(FileNotFoundError, match="CPU data not found"):
        preparation.main()


def test_main_rejects_missing_metadata_file(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, _ = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [[0, "vm-1", 10, 80, 40]],
    )

    with pytest.raises(
        FileNotFoundError,
        match="VM metadata not found",
    ):
        preparation.main()


def test_main_rejects_missing_cpu_columns(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, _ = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [[0, "vm-1", 10, 80]],
        columns=[
            "timestamp",
            "vm id",
            "min cpu",
            "max cpu",
        ],
    )

    write_metadata_file(
        vm_file,
        [metadata_row("vm-1")],
    )

    with pytest.raises(
        ValueError,
        match="CPU data missing columns",
    ):
        preparation.main()


def test_main_rejects_duplicate_cpu_vm_timestamp_pairs(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, _ = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [
            [0, "vm-1", 10, 80, 40],
            [0, "vm-1", 20, 90, 50],
        ],
    )

    write_metadata_file(
        vm_file,
        [metadata_row("vm-1")],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate VM-timestamp pairs",
    ):
        preparation.main()


def test_main_rejects_duplicate_metadata_ids(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, _ = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [[0, "vm-1", 10, 80, 40]],
    )

    write_metadata_file(
        vm_file,
        [
            metadata_row("vm-1"),
            metadata_row("vm-1", 10, 900),
        ],
    )

    with pytest.raises(
        ValueError,
        match="duplicate metadata IDs",
    ):
        preparation.main()


def test_main_rejects_when_no_selected_vms_match_metadata(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, _ = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [[0, "vm-1", 10, 80, 40]],
    )

    write_metadata_file(
        vm_file,
        [metadata_row("vm-2")],
    )

    with pytest.raises(
        ValueError,
        match="No selected VMs matched",
    ):
        preparation.main()


def test_main_creates_output_directory(
    monkeypatch,
    tmp_path,
):
    cpu_file, vm_file, output_file = configure_paths(
        monkeypatch,
        tmp_path,
    )

    write_cpu_file(
        cpu_file,
        [[0, "vm-1", 10, 80, 40]],
    )

    write_metadata_file(
        vm_file,
        [metadata_row("vm-1")],
    )

    assert not output_file.parent.exists()

    preparation.main()

    assert output_file.is_file()
