"""Validated raw-inference settings; no project/data access is required."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class InferenceConfig:
    size: str = "medium"
    max_image_side: int = 1600
    detector_max_side: int = 960
    recognition_batch_size: int = 8
    cpu_threads: int = 2

    def __post_init__(self) -> None:
        if self.size not in {"small", "medium"}:
            raise ValueError("OCR size harus small atau medium.")
        if min(self.max_image_side, self.detector_max_side) < 64 or min(self.recognition_batch_size, self.cpu_threads) < 1:
            raise ValueError("Invalid inference dimensions/batch/thread configuration.")

    @classmethod
    def load(cls, path: Path | None) -> "InferenceConfig":
        return cls(**json.loads(path.read_text())) if path else cls()
