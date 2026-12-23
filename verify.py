"""Rebuild summary tables from recorded model outputs in isolated temporary folders."""
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent / "experiments"


def compare(reference, generated):
    """Check column order, row order, labels and numeric values."""
    with reference.open(encoding="utf-8-sig", newline="") as a, generated.open(
        encoding="utf-8-sig", newline=""
    ) as b:
        for i, (expected, actual) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            if i == 1:
                columns = expected
                if columns != actual:
                    raise ValueError(f"Changed columns in {reference.name}")
                continue
            for key, x, y in zip(columns, expected, actual, strict=True):
                if x == y:
                    continue
                try:
                    if math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-10):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{reference.name} row {i} column {key}: expected {x}, got {y}")
    print(f"  OK  {reference.relative_to(ROOT)}")


def verify(name, script, inputs, tables):
    print(f"Recomputing {name} ...", flush=True)
    source = ROOT / name
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for pattern in inputs:
            for file in source.glob(pattern):
                dest = work / file.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, dest)
        # Exclude published tables from the working directory. Each must be recreated.
        subprocess.run([sys.executable, script], cwd=work, stdout=subprocess.DEVNULL, check=True)
        for table in tables:
            compare(source / table, work / table)


if __name__ == "__main__":
    verify("wic", "reproduce.py",
           ["reproduce.py", "src/*.py", "baseline/*.npz", "results/*.npz"],
           [f"results/{name}.csv" for name in
            ("summary", "by_word", "by_triple", "checks", "sensitivity")])
    # same_ids.py imports summary.py, which first recalculates all six conditions.
    verify("swords", "same_ids.py", ["summary.py", "same_ids.py", "per_item.csv"],
           ["summary.csv", "same_ids.csv"])
    print("All 7 tables match. This check does not run model inference.")
