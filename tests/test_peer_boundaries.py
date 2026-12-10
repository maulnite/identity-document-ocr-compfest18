import pandas as pd

from identity_ocr.consensus import unknown_peer_candidates
from identity_ocr.ranker import identity_split


def test_target_prediction_cannot_vote_for_itself():
    frame = pd.DataFrame([
        {"filename": "a", "identity_group": "one", "name_pred": "TARGET ONLY", "birth_date_pred": "2000-01-01"},
        {"filename": "b", "identity_group": "one", "name_pred": "PEER", "birth_date_pred": "1990-01-01"},
        {"filename": "c", "identity_group": "one", "name_pred": "PEER", "birth_date_pred": "1990-01-01"},
        {"filename": "d", "identity_group": "different", "name_pred": "UNRELATED", "birth_date_pred": "1980-01-01"},
    ])
    candidate = unknown_peer_candidates(frame).set_index("filename").loc["a"]
    assert candidate.name_peer_support == 2
    assert candidate.name_peer_medoid == "PEER"
    assert candidate.dob_peer_medoid == "1990-01-01"
    changed = frame.copy()
    changed.loc[0, "name_pred"] = "CHANGED TARGET"
    pd.testing.assert_series_equal(candidate, unknown_peer_candidates(changed).set_index("filename").loc["a"])


def test_identity_split_has_no_shared_groups():
    frame = pd.DataFrame([{"filename": str(index), "identity_group": str(index // 3)} for index in range(24)])
    train, holdout = identity_split(frame, seed=61)
    assert train.isdisjoint(holdout)
    assert set(frame.loc[frame.filename.isin(train), "identity_group"]).isdisjoint(set(frame.loc[frame.filename.isin(holdout), "identity_group"]))
