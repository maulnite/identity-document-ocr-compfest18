from pathlib import Path
import pytest

from identity_ocr.dataset import load_ground_truth
from identity_ocr.mrz import parse_mrz
from identity_ocr.inference import extract_fields
from identity_ocr.config import InferenceConfig


def test_quoted_whole_record_is_unwrapped(tmp_path):
    source = tmp_path / "truth.csv"
    source.write_text('filename,name,birth_date,address\n"image_001.jpg,SYNTHETIC,2000-01-01,"\n')
    result = load_ground_truth(source)
    assert len(result) == 1
    assert result.iloc[0]["name"] == "SYNTHETIC"
    assert result.iloc[0]["address"] == ""


def test_mrz_requires_birth_date_check_digit():
    # Published specimen format; all input is synthetic test evidence.
    first = "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<"
    first = first.ljust(44, "<")
    second = "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
    items = [{"text": first}, {"text": second}]
    result = parse_mrz(items)
    assert result["name"] == "ANNA MARIA ERIKSSON"
    assert result["birth_date"] == "1974-08-12"
    invalid = second[:19] + "0" + second[20:]
    assert parse_mrz([{"text": first}, {"text": invalid}]) is None


def test_unknown_layout_does_not_invent_name_or_dob():
    result = extract_fields([{"text": "UNRECOGNIZED HEADER", "confidence": 0.99, "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]]}])
    assert result["route"] == "UNKNOWN_ROUTE"
    assert result["name"] == ""
    assert result["birth_date"] == ""


def test_invalid_image_configuration_fails_before_loading_models():
    with pytest.raises(ValueError):
        InferenceConfig(cpu_threads=0)
