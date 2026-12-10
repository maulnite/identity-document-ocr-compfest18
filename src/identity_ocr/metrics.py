"""Field and record evaluation; only labeled records contribute to aggregate metrics."""
from __future__ import annotations
import pandas as pd
from .text import metric_text
from typing import Any

def levenshtein_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for left_index, left_char in enumerate(left, 1):
        current = [left_index]
        for right_index, right_char in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[right_index] + 1, previous[right_index - 1] + (left_char != right_char)))
        previous = current
    return previous[-1]


def text_metrics(truth: str, prediction: str) -> tuple[float, float, bool]:
    truth, prediction = metric_text(truth), metric_text(prediction)
    distance = levenshtein_distance(truth, prediction)
    return float(distance / max(1, len(truth))), float(max(0, 1 - distance / max(1, len(truth), len(prediction)))), truth == prediction


def score_prediction_rows(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for truth_column, prediction_column, prefix in (("name_gt", "name_pred", "name"), ("birth_date_gt", "birth_date_pred", "dob"), ("address_gt", "address_pred", "address")):
        metrics = [text_metrics(truth, prediction) for truth, prediction in zip(output[truth_column].fillna(""), output[prediction_column].fillna(""))]
        output[f"{prefix}_cer"] = [item[0] for item in metrics]
        output[f"{prefix}_similarity"] = [item[1] for item in metrics]
        output[f"{prefix}_exact"] = [item[2] for item in metrics]
    output["macro_field_exact"] = (output.name_exact.astype(float) + output.dob_exact.astype(float) + output.address_exact.astype(float)) / 3
    output["full_record_correct"] = output.name_exact & output.dob_exact & output.address_exact
    output["address_present_gt"] = output.address_gt.fillna("").map(lambda value: bool(metric_text(value)))
    output["address_present_pred"] = output.address_pred.fillna("").map(lambda value: bool(metric_text(value)))
    output["record_cer"] = (output.name_cer + output.dob_cer + output.address_cer) / 3
    output["normalized_edit_similarity"] = (output.name_similarity + output.dob_similarity + output.address_similarity) / 3
    return output


def aggregate(frame: pd.DataFrame) -> dict[str, Any]:
    labeled = frame.loc[frame.has_ground_truth.astype(bool)]
    if labeled.empty:
        raise ValueError("Evaluation memerlukan labeled records.")
    present = labeled.loc[labeled.address_present_gt.astype(bool)]
    return {
        "Name EM": float(labeled.name_exact.mean()),
        "DOB EM": float(labeled.dob_exact.mean()),
        "Address EM": float(labeled.address_exact.mean()),
        "Macro Field EM": float(labeled.macro_field_exact.mean()),
        "Full Record Accuracy": float(labeled.full_record_correct.mean()),
        "CER": float(labeled.record_cer.mean()),
        "Normalized Edit Similarity": float(labeled.normalized_edit_similarity.mean()),
        "Labeled N": len(labeled),
        "Address-present N": len(present),
        "Address-present EM": float(present.address_exact.mean()) if len(present) else None,
        "Address-present similarity": float(present.address_similarity.mean()) if len(present) else None,
    }


def field_summary(frame: pd.DataFrame, filenames: set[str], field: str, *, surface: bool = False) -> dict:
    subset = frame.loc[frame.filename.isin(filenames) & frame.has_ground_truth.astype(bool)]
    if subset.empty:
        return {"images": 0, "exact_match": None, "mean_similarity": None}
    prefix = "name" if field == "name" else "dob"
    if surface:
        from rapidfuzz.fuzz import ratio
        prediction, truth = ("name_pred", "name_gt") if field == "name" else ("birth_date_pred", "birth_date_gt")
        exact = float(subset[prediction].eq(subset[truth]).mean())
        similarity = sum(ratio(str(p), str(g)) for p, g in zip(subset[prediction], subset[truth])) / len(subset) / 100
    else:
        exact = float(subset[f"{prefix}_exact"].mean())
        similarity = float(subset[f"{prefix}_similarity"].mean())
    return {"images": len(subset), "exact_match": exact, "mean_similarity": float(similarity)}


def verify_reference(actual: pd.DataFrame, reference: pd.DataFrame, label: str) -> dict:
    columns = ["filename", "name_pred", "birth_date_pred", "address_pred", "name_exact", "dob_exact", "address_exact",
               "macro_field_exact", "full_record_correct", "record_cer", "normalized_edit_similarity"]
    left = actual[columns].sort_values("filename").reset_index(drop=True)
    right = reference[columns].sort_values("filename").reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_exact=True)
    return {"reference": label, "records": len(left), "prediction_and_metric_columns": len(columns), "passed": True}
