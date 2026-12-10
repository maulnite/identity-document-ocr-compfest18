"""Geometry, confidence and text-shape candidates; no identity/label features."""
from __future__ import annotations
import json
import re
from typing import Any
import numpy as np
import pandas as pd
from rapidfuzz.fuzz import ratio
from .text import output_text

BAD_LABELS = (
    "MALAYSIA", "MYKAD", "KAD PENGENALAN", "WARGANEGARA", "LELAKI",
    "PEREMPUAN", "ISLAM", "CITIZEN", "MALE", "FEMALE",
)


STREET = re.compile(r"\b(JALAN|JL\.?|LORONG|KAMPUNG|TAMAN|DESA|RT\.?|RW\.?|BLOK|BLK\.?|PT\s*\d|NO\.?\s*\d|KOTA|KUALA)\b", re.I)


ID = re.compile(r"\d{6}[- ]?\d{2}[- ]?\d{4}")


def text(value: Any) -> str:
    return re.sub(r"\s+", " ", output_text(value).upper()).strip()


def item_box(value: Any) -> np.ndarray | None:
    try:
        return np.asarray(value, dtype=float).reshape(4, 2)
    except (TypeError, ValueError):
        try:
            return np.vstack([np.asarray(point, dtype=float).reshape(1, 2) for point in value]).reshape(4, 2)
        except (TypeError, ValueError):
            return None


def document_lines(row: Any, tables: dict[str, pd.DataFrame]) -> tuple[list[tuple[float, float, float, float, str, float]], float | None]:
    table = tables.get(str(getattr(row, "selected_preprocessing_method", "raw")), tables["raw"])
    source = table.loc[str(row.filename)]
    items = source.ocr_items
    if isinstance(items, str):
        items = json.loads(items)
    lines: list[tuple[float, float, float, float, str, float]] = []
    id_positions: list[float] = []
    for item in items:
        item = dict(item)
        value = text(item.get("text", ""))
        box = item_box(item.get("bbox"))
        if box is None:
            continue
        x, y = float(box[:, 0].mean()), float(box[:, 1].mean())
        width, height = float(np.ptp(box[:, 0])), float(np.ptp(box[:, 1]))
        if ID.search(value):
            id_positions.append(y)
        alpha = sum(char.isalpha() for char in value)
        alnum = sum(char.isalnum() for char in value)
        if (
            len(value) < 3 or any(label in value for label in BAD_LABELS)
            or ID.search(value) or alpha / max(1, alnum) < 0.60
        ):
            continue
        lines.append((y, x, width, height, value, float(item.get("confidence", 0.0))))
    return sorted(lines), (min(id_positions) if id_positions else None)


def features(part: list[tuple[float, float, float, float, str, float]], id_y: float | None, max_x: float, max_y: float) -> list[float]:
    joined = " ".join(line[4] for line in part)
    letters, digits = sum(char.isalpha() for char in joined), sum(char.isdigit() for char in joined)
    ys, xs = [line[0] for line in part], [line[1] for line in part]
    return [
        float(len(part)), float(np.mean(ys) / max_y), float((max(ys) - min(ys)) / max_y),
        float(np.mean(xs) / max_x), float((max(xs) - min(xs)) / max_x),
        float(np.mean([line[2] for line in part]) / max_x), float(np.mean([line[3] for line in part]) / max_y),
        float(np.mean([line[5] for line in part])), float(min(1.0, len(joined) / 80)),
        float(letters / max(1, letters + digits)), float(digits / max(1, letters + digits)),
        float(min(1.0, len(joined.split()) / 8)), float(bool(STREET.search(joined))),
        float((np.mean(ys) - id_y) / max_y if id_y is not None else 0.0), float(id_y is not None),
    ]


def build_candidates(frame: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in frame.loc[frame.document_family.eq("MYKAD")].itertuples(index=False):
        lines, id_y = document_lines(row, tables)
        max_x = max(1.0, max((line[1] + line[2] for line in lines), default=1.0))
        max_y = max(1.0, max((line[0] + line[3] for line in lines), default=1.0))
        for start in range(len(lines)):
            for count in (1, 2):
                part = lines[start:start + count]
                if len(part) < count or (count == 2 and part[-1][0] - part[0][0] > 0.22 * max_y):
                    continue
                value = text(" ".join(line[4] for line in part))
                record = {
                    "filename": str(row.filename), "candidate_text": value,
                    "target_similarity": ratio(value, text(getattr(row, "name_gt", ""))) / 100
                    if bool(getattr(row, "has_ground_truth", False)) else np.nan,
                }
                record.update({f"feature_{index}": value for index, value in enumerate(features(part, id_y, max_x, max_y))})
                records.append(record)
    return pd.DataFrame(records)
