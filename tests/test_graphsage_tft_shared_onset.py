import numpy as np
import pandas as pd
import pytest

from src.evaluation.graphsage_tft_shared_onset import align_shared


def test_align_shared_matches_keys_and_enforces_labels():
    shared = pd.DataFrame({
        "snapshot_time": [1, 2], "icao24_a": ["a", "a"], "icao24_b": ["b", "c"],
        "future_conflict": [1, 0],
    })
    scores = shared.iloc[::-1].copy()
    scores["probability"] = [0.2, 0.9]
    assert align_shared(shared, scores)["probability"].tolist() == [0.9, 0.2]
    with pytest.raises(ValueError, match="no GraphSAGE prediction"):
        align_shared(shared, scores.iloc[:1])
    scores.loc[scores["snapshot_time"] == 1, "future_conflict"] = 0
    with pytest.raises(ValueError, match="labels disagree"):
        align_shared(shared, scores)
    scores.loc[scores["snapshot_time"] == 1, "future_conflict"] = 1
    scores.loc[scores["snapshot_time"] == 1, "probability"] = np.inf
    with pytest.raises(ValueError, match="probabilities"):
        align_shared(shared, scores)
