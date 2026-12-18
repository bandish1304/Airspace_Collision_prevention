import numpy as np
import pandas as pd
import pytest

from src.evaluation.history_runtime import prepare_inputs, select_current_pairs, select_windows
from src.features.model_inputs import MODEL_FEATURES


def test_current_pairs_are_aligned_to_requested_case_order():
    observations = pd.DataFrame({
        "snapshot_time": [1, 1],
        "icao24_a": [1, 0],
        "icao24_b": [0, 2],
        "collision_risk": [0, 0],
        **{name: [10.0, 20.0] for name in MODEL_FEATURES},
    })
    shared = pd.DataFrame({
        "snapshot_time": [1, 1],
        "icao24_a": ["a", "a"],
        "icao24_b": ["c", "b"],
    })
    result = select_current_pairs(shared, observations, np.array(["a", "b", "c"]))
    assert result[MODEL_FEATURES[0]].tolist() == [20.0, 10.0]
    with pytest.raises(ValueError, match="no rebuilt current"):
        select_current_pairs(shared.assign(icao24_b=["c", "d"]), observations, np.array(["a", "b", "c"]))


def test_history_alignment_rejects_missing_cases():
    shared = pd.DataFrame({"snapshot_time": [1, 2], "icao24_a": ["a", "a"], "icao24_b": ["b", "b"]})
    metadata = pd.DataFrame({"snapshot_time": [1], "icao24_a": ["b"], "icao24_b": ["a"], "window_index": [3]})
    with pytest.raises(ValueError, match="no rebuilt input history"):
        select_windows(shared, metadata)


def test_logistic_preparation_does_not_build_unneeded_history(monkeypatch):
    import src.evaluation.history_runtime as benchmark

    calls = []

    def build(groups, times, codes):
        calls.append(list(times))
        return "observations"

    monkeypatch.setattr(benchmark, "build_observations", build)
    monkeypatch.setattr(benchmark, "select_current_pairs", lambda shared, observations, codes: shared)
    shared = pd.DataFrame({"snapshot_time": [2, 4, 2]})
    frame, windows = prepare_inputs("Logistic regression", shared, None, [1, 2, 3, 4], None, {}, "session")
    assert frame is shared
    assert windows is None
    assert calls == [[2, 4]]


def test_synthetic_cases_have_complete_history():
    from src.evaluation.history_runtime_scaling import synthetic_cases, synthetic_history

    states = synthetic_history(100)
    groups = states.groupby("snapshot_time", sort=True)
    times = sorted(groups.groups)
    assert len(times) == 30
    assert np.diff(times).tolist() == [1] * 29
    cases, nodes, edges = synthetic_cases(groups.get_group(times[-1]))
    codes = np.array(sorted(states["icao24"].unique()))
    frame, windows = prepare_inputs(
        "TFT", cases, groups, times, codes,
        {icao: code for code, icao in enumerate(codes)}, "synthetic",
    )
    assert nodes == 100
    assert 0 < len(frame) <= edges
    assert windows.gather(frame["window_index"].to_numpy(dtype=int)).shape == (len(frame), 30, 6)
