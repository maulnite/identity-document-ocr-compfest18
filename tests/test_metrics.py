import pandas as pd
import pytest

from identity_ocr.metrics import aggregate, score_prediction_rows, text_metrics


def test_empty_ground_truth_does_not_hide_insertions():
    cer, similarity, exact = text_metrics("", "EXTRA TEXT")
    assert cer == 10
    assert similarity == 0
    assert exact is False


def test_unicode_and_separator_normalization():
    assert text_metrics(" D’ANGELO  /  ALI ", "d'angelo/ali")[2]


def test_unlabeled_test_rows_do_not_enter_metrics():
    frame = pd.DataFrame([
        {"has_ground_truth": True, "name_gt": "A", "name_pred": "A", "birth_date_gt": "2000-01-01", "birth_date_pred": "2000-01-01", "address_gt": "", "address_pred": ""},
        {"has_ground_truth": False, "name_gt": "", "name_pred": "B", "birth_date_gt": "", "birth_date_pred": "1999-01-01", "address_gt": "", "address_pred": "X"},
    ])
    metrics = aggregate(score_prediction_rows(frame))
    assert metrics["Labeled N"] == 1
    assert metrics["Macro Field EM"] == 1
    assert metrics["Address-present N"] == 0
    assert metrics["Address-present EM"] is None
