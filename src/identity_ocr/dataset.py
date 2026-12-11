"""Read the supplied CSV correctly and verify the immutable source archive."""
from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from .io import MissingPrivateData, project_root, sha256_file


def load_ground_truth(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise MissingPrivateData("Ground-truth CSV lokal belum tersedia.")
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        if header != ["filename", "name", "birth_date", "address"]:
            raise ValueError("Unexpected ground-truth schema.")
        for number, row in enumerate(reader, 2):
            if len(row) == 1:
                row = next(csv.reader([row[0]]))
            if len(row) != 4:
                raise ValueError(f"Invalid CSV quoting at row {number}.")
            records.append(dict(zip(header, row)))
    frame = pd.DataFrame(records)
    if frame.filename.duplicated().any():
        raise ValueError("Duplicate ground-truth filename.")
    return frame


def audit_archive(root: Path | None = None) -> dict:
    root = (root or project_root()).resolve()
    original = root / "original_project"
    if not (original / "dataset/ground_truth.csv").is_file():
        raise MissingPrivateData("Audit membutuhkan original archive privat yang dipulihkan secara lokal.")
    inventory = root / "archive/provenance/archive_inventory.csv"
    if not inventory.exists():
        inventory = root / "docs/archive_inventory.csv"
    with inventory.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    expected = {row["path"] for row in records}
    actual = {str(path.relative_to(original)) for path in original.rglob("*") if path.is_file()}
    if expected != actual:
        raise ValueError(f"Archive file set differs: {len(expected - actual)} missing, {len(actual - expected)} extra")
    for row in records:
        path = original / row["path"]
        if path.stat().st_size != int(row["bytes"]) or sha256_file(path) != row["sha256"]:
            raise ValueError(f"Original artifact checksum differs: {row['path']}")
    truth = load_ground_truth(original / "dataset/ground_truth.csv")
    return {"verification": "passed", "original_files": len(records), "original_bytes": sum(int(row["bytes"]) for row in records),
            "labeled_records": len(truth), "address_present_records": int(truth.address.str.strip().ne("").sum())}
