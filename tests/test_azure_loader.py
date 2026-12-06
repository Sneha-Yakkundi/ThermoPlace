
import gzip

import pandas as pd
import pytest

from src import azure_loader


def create_cpu_shard(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as file:
        for row in rows:
            file.write(",".join(map(str, row)) + "\n")
    return path


def test_find_cpu_files_returns_sorted_shards(tmp_path, monkeypatch):
    first = tmp_path / "trace_data_vm_cpu_readings_vm_cpu_readings-file-2-of-195.csv.gz"
    second = tmp_path / "trace_data_vm_cpu_readings_vm_cpu_readings-file-1-of-195.csv.gz"

    first.touch()
    second.touch()

    monkeypatch.setattr(azure_loader, "AZURE_DATA_DIR", tmp_path)

    files = azure_loader.find_cpu_files()

    assert files == [second, first]


def test_find_cpu_files_raises_when_no_shards_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(azure_loader, "AZURE_DATA_DIR", tmp_path)

    with pytest.raises(FileNotFoundError):
        azure_loader.find_cpu_files()


def test_select_vm_ids_is_deterministic(tmp_path):
    shard = create_cpu_shard(
        tmp_path / "cpu.csv.gz",
        [
            [0, "vm-1", 1, 10, 5],
            [300, "vm-2", 2, 20, 10],
            [600, "vm-3", 3, 30, 15],
            [900, "vm-1", 1, 15, 8],
        ],
    )

    first = azure_loader.select_vm_ids([shard], 2, 42, 2)
    second = azure_loader.select_vm_ids([shard], 2, 42, 2)

    assert first == second
    assert len(first) == 2


def test_select_vm_ids_changes_selection_with_seed(tmp_path):
    shard = create_cpu_shard(
        tmp_path / "cpu.csv.gz",
        [
            [0, f"vm-{i}", 1, 10, 5]
            for i in range(20)
        ],
    )

    first = azure_loader.select_vm_ids([shard], 5, 42, 3)
    second = azure_loader.select_vm_ids([shard], 5, 99, 3)

    assert len(first) == 5
    assert len(second) == 5
    assert first != second


@pytest.mark.parametrize("max_vms", [0, -1])
def test_select_vm_ids_rejects_nonpositive_limit(tmp_path, max_vms):
    with pytest.raises(ValueError, match="max_vms must be positive"):
        azure_loader.select_vm_ids([], max_vms, 42, 10)


def test_select_vm_ids_rejects_empty_shards(tmp_path):
    shard = create_cpu_shard(tmp_path / "empty.csv.gz", [])

    with pytest.raises(ValueError, match="No VM IDs found"):
        azure_loader.select_vm_ids([shard], 5, 42, 10)


def test_load_cpu_sample_reads_all_selected_vm_records(
    tmp_path, monkeypatch
):
    shard = create_cpu_shard(
        tmp_path / "cpu.csv.gz",
        [
            [0, "vm-1", 1, 10, 5],
            [300, "vm-1", 2, 20, 10],
            [0, "vm-2", 1, 15, 8],
            [300, "vm-2", 2, 25, 12],
        ],
    )

    monkeypatch.setattr(
        azure_loader,
        "find_cpu_files",
        lambda: [shard],
    )

    result = azure_loader.load_cpu_sample(
        max_vms=1,
        chunk_size=2,
        seed=42,
    )

    assert result["vm id"].nunique() == 1
    assert len(result) == 2
    assert result["timestamp"].is_monotonic_increasing


def test_load_cpu_sample_excludes_invalid_records(tmp_path, monkeypatch):
    shard = create_cpu_shard(
        tmp_path / "cpu.csv.gz",
        [
            [0, "vm-1", 1, 10, 5],
            [300, "vm-1", -1, 20, 10],
            [600, "vm-1", 1, 101, 50],
            [900, "vm-1", 20, 10, 15],
            [-300, "vm-1", 1, 10, 5],
            [1200, "vm-1", 1, 20, 10],
        ],
    )

    monkeypatch.setattr(
        azure_loader,
        "find_cpu_files",
        lambda: [shard],
    )

    result = azure_loader.load_cpu_sample(
        max_vms=1,
        chunk_size=2,
        seed=42,
    )

    assert len(result) == 2
    assert result["timestamp"].tolist() == [0, 1200]


def test_load_cpu_sample_reports_but_preserves_duplicates(
    tmp_path, monkeypatch, capsys
):
    shard = create_cpu_shard(
        tmp_path / "cpu.csv.gz",
        [
            [0, "vm-1", 1, 10, 5],
            [0, "vm-1", 1, 10, 5],
        ],
    )

    monkeypatch.setattr(
        azure_loader,
        "find_cpu_files",
        lambda: [shard],
    )

    result = azure_loader.load_cpu_sample(
        max_vms=1,
        chunk_size=10,
        seed=42,
    )

    assert len(result) == 2
    assert result.duplicated(["vm id", "timestamp"]).sum() == 1
    assert "Duplicate VM-timestamp pairs: 1" in capsys.readouterr().out


def test_load_cpu_sample_rejects_nonpositive_chunk_size():
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        azure_loader.load_cpu_sample(chunk_size=0)
