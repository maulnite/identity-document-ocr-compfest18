"""Artifact paths, schemas and deterministic serialization."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class MissingPrivateData(FileNotFoundError):
    """A deliberately excluded private input is required for this operation."""

    def __init__(self, detail: str = ""):
        message = ("Dataset/evidence privat tidak disertakan dalam repository public. "
                   "Letakkan data yang berhak Anda gunakan secara lokal sesuai docs/DATASET.md.")
        super().__init__(message + (" " + detail if detail else ""))


def natural_key(value: str) -> list:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", str(value))]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_table(path: Path, required: tuple[str, ...] = ()) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Artifact tidak ditemukan: {path}")
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, keep_default_na=False)
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"Schema {path.name} tidak memiliki columns: {sorted(missing)}")
    if "filename" in frame and frame.filename.duplicated().any():
        raise ValueError(f"Duplicate filename pada {path.name}")
    return frame


def write_frame(directory: Path, frame: pd.DataFrame, stem: str = "predictions") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / f"{stem}.parquet", index=False)
    frame.drop(columns=[column for column in frame if column.endswith("_detail")], errors="ignore").to_csv(directory / f"{stem}.csv", index=False)


def project_root() -> Path:
    candidates = [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / "archive/provenance/inputs.json").is_file():
            return candidate
    raise FileNotFoundError("Jalankan dari checkout proyek; archive/provenance/inputs.json tidak ditemukan.")


@dataclass(frozen=True)
class Evidence:
    root: Path
    paths: dict[str, Path]

    @classmethod
    def load(cls, root: Path | None = None) -> "Evidence":
        root = (root or project_root()).resolve()
        config = json.loads((root / "archive/provenance/inputs.json").read_text())
        base = root / config["directory"]
        return cls(root, {key: base / relative for key, relative in config["files"].items()})

    def read(self, name: str, required: tuple[str, ...] = ()) -> pd.DataFrame:
        return read_table(self.paths[name], required)

    def missing_inputs(self) -> list[str]:
        return [name for name, path in self.paths.items() if not path.is_file()]

    def require_available(self) -> None:
        missing = self.missing_inputs()
        if missing:
            raise MissingPrivateData(f"Research reproduction memerlukan {len(missing)} input privat yang belum tersedia.")

    def manifest(self) -> dict[str, dict[str, Any]]:
        return {name: {"path": str(path.relative_to(self.root)), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for name, path in self.paths.items()}
