"""Read the measurement ledger and locate the shared runtime route definitions."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "plain" / "fp8"))


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
