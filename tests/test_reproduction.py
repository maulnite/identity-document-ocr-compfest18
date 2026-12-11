import json
from pathlib import Path

import pandas as pd
import pytest

from identity_ocr.io import Evidence
from identity_ocr.ranker import NameRanker
from identity_ocr.reproduce import run


@pytest.mark.integration
def test_complete_reproduction_and_persisted_model(tmp_path):
    evidence = Evidence.load()
    if evidence.missing_inputs():
        pytest.skip("Dataset/evidence privat tidak disertakan; lihat docs/DATASET.md untuk local setup.")
    output = tmp_path / "reproduction"
    report = run(output)
    evidence = Evidence.load()
    actual = pd.read_parquet(output / "final/predictions.parquet")
    expected = evidence.read("reference_final")
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert report["verification"] == "passed"
    assert report["final_metrics"]["Address-present N"] == 112
    assert report["final_metrics"]["Address-present EM"] == 0.25
    directory = output / "name_span_ranking"
    candidates = pd.read_csv(directory / "name_span_candidates.csv")
    loaded = NameRanker.load(directory / "models/final/name_ranker.joblib")
    first = loaded.predict(candidates).reset_index(drop=True)
    # Ground truth and identity grouping cannot influence inference scores.
    changed = candidates.assign(target_similarity=-999, identity_group="WRONG", name_gt="DO NOT USE")
    second = loaded.predict(changed).reset_index(drop=True)
    pd.testing.assert_series_equal(first.rank_score, second.rank_score)
    assert first.candidate_text.equals(second.candidate_text)
    metadata = json.loads((directory / "models/holdout/name_ranker.json").read_text())
    assert metadata["role"] == "holdout_validation"
    assert metadata["training_documents"] < 100
    with pytest.raises(FileExistsError):
        run(output)
