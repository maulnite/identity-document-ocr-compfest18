"""Train and export the field ranker; inference never receives ground-truth text."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit

from .io import sha256_file, write_json
from .name_spans import build_candidates

FEATURE_COLUMNS = [f"feature_{index}" for index in range(15)]
FEATURE_DESCRIPTIONS = [
    "line_count", "mean_y / max_y", "y_spread / max_y", "mean_x / max_x", "x_spread / max_x",
    "mean_width / max_x", "mean_height / max_y", "mean_ocr_confidence", "min(1, character_count / 80)",
    "letter_fraction", "digit_fraction", "min(1, token_count / 8)", "street_keyword_indicator",
    "distance_from_identity_number_y / max_y", "identity_number_anchor_available",
]
PARAMETERS = dict(n_estimators=500, max_depth=10, min_samples_leaf=2, max_features=0.8, n_jobs=2, random_state=61)


@dataclass
class NameRanker:
    model: RandomForestRegressor

    @classmethod
    def fit(cls, candidates: pd.DataFrame, training_files: set[str]) -> "NameRanker":
        training = candidates.loc[candidates.filename.isin(training_files) & candidates.target_similarity.notna()]
        if training.empty:
            raise ValueError("Training candidate set kosong.")
        return cls(RandomForestRegressor(**PARAMETERS).fit(training[FEATURE_COLUMNS], training.target_similarity))

    def predict(self, candidates: pd.DataFrame) -> pd.DataFrame:
        if candidates.empty:
            return candidates.assign(rank_score=pd.Series(dtype=float))
        predicted = candidates.copy()
        # Explicit column selection excludes labels, identity_group and candidate text.
        predicted["rank_score"] = self.model.predict(predicted[FEATURE_COLUMNS])
        return predicted.sort_values(["filename", "rank_score"], ascending=[True, False]).groupby("filename", as_index=False).head(1)

    def save(self, directory: Path, *, training_documents: int, candidate_spans: int, validation: dict, role: str = "final_refit") -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / "name_ranker.joblib"
        joblib.dump(self.model, destination, compress=3)
        write_json(directory / "name_ranker.json", {
            "artifact": destination.name, "sha256": sha256_file(destination),
            "format": "joblib", "sklearn_version": importlib.metadata.version("scikit-learn"),
            "purpose": "MyKad name-span ranking from 15 geometry/confidence/text-shape features",
            "feature_columns": FEATURE_COLUMNS, "parameters": PARAMETERS,
            "feature_descriptions": dict(zip(FEATURE_COLUMNS, FEATURE_DESCRIPTIONS)),
            "training_documents": training_documents, "candidate_spans": candidate_spans, "role": role,
            "validation": validation,
            "evaluation_scope": "Final refit uses all labeled MyKad documents. Generalization evidence comes only from the separate group-disjoint holdout model." if role == "final_refit" else "Trained on the group-disjoint training partition only; used to generate holdout validation predictions.",
        })
        return destination

    @classmethod
    def load(cls, path: Path) -> "NameRanker":
        metadata = json.loads(path.with_suffix(".json").read_text())
        if sha256_file(path) != metadata["sha256"]:
            raise ValueError("Model checksum tidak cocok.")
        if metadata["sklearn_version"] != importlib.metadata.version("scikit-learn"):
            raise ValueError("Gunakan scikit-learn yang dipin dalam pyproject.toml untuk model ini.")
        # Only load project-produced artifacts with a verified, trusted manifest.
        return cls(joblib.load(path))


def identity_split(frame: pd.DataFrame, *, seed: int, test_size: float = 0.25) -> tuple[set[str], set[str]]:
    groups = frame.identity_group.fillna("").astype(str)
    if groups.str.strip().eq("").any():
        raise ValueError("Identity-disjoint split memerlukan non-empty identity groups.")
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(frame, groups=groups))
    assert set(groups.iloc[train]).isdisjoint(set(groups.iloc[validation]))
    return set(frame.iloc[train].filename), set(frame.iloc[validation].filename)
