
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AZURE_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "azure"

CPU_COLUMNS = [
    "timestamp",
    "vm id",
    "min cpu",
    "max cpu",
    "avg cpu",
]

VM_COLUMNS = [
    "vm id",
    "subscription id",
    "deployment id",
    "timestamp vm created",
    "timestamp vm deleted",
    "max cpu",
    "avg cpu",
    "p95 max cpu",
    "vm category",
    "vm virtual core count bucket",
    "vm memory (gb) bucket",
]


def main() -> None:
    if not AZURE_DATA_DIR.exists():
        raise FileNotFoundError(
            f"Azure data folder not found: {AZURE_DATA_DIR}"
        )

    files = sorted(
        path for path in AZURE_DATA_DIR.iterdir()
        if path.is_file()
    )

    print(f"Azure dataset folder: {AZURE_DATA_DIR}")
    print(f"Number of files: {len(files)}\n")

    for path in files:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"{path.name} — {size_mb:.2f} MB")

        if path.name.startswith(
            "trace_data_vm_cpu_readings_vm_cpu_readings-file-"
        ) and path.name.endswith(".csv.gz"):
            columns = CPU_COLUMNS

        elif path.name == "trace_data_vmtable_vmtable.csv.gz":
            columns = VM_COLUMNS

        else:
            continue

        try:
            sample = pd.read_csv(
                path,
                compression="gzip",
                header=None,
                names=columns,
                nrows=5,
            )

            print("  Columns:", list(sample.columns))
            print(sample.head(3).to_string(index=False))
            print()

        except (OSError, ValueError, pd.errors.ParserError) as exc:
            print(f"  Could not inspect sample: {exc}")


if __name__ == "__main__":
    main()
