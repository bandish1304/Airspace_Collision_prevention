import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from src.evaluation.controlled_runtime import NamedTFTTransforms, select_graph_pairs, shared_predictions


def test_named_tft_transforms_preserve_values_and_reject_wrong_schema():
    class Dataset:
        def __init__(self):
            self.scaler = StandardScaler().fit(pd.DataFrame({"speed": [1.0, 3.0]}))

        def get_transformer(self, name):
            return self.scaler

        def transform_values(self, name, values):
            return self.scaler.transform(values.to_frame()).reshape(-1)

    adapter = NamedTFTTransforms(Dataset())
    assert np.allclose(adapter.transform_values("speed", np.array([[1.0, 3.0]])), [-1, 1])
    with pytest.raises(ValueError, match="schema mismatch"):
        adapter.transform_values("altitude", np.array([1.0]))


def test_select_graph_pairs_keeps_neighbor_context_and_requested_order():
    graph = Data(
        pair_ids=[("b", "a"), ("a", "c"), ("b", "c")],
        snapshot_time=100,
        edge_label_index=torch.tensor([[0, 0, 1], [1, 2, 2]]),
        pair_attr=torch.tensor([[1.0], [2.0], [3.0]]),
        edge_index=torch.tensor([[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]]),
    )
    messages = graph.edge_index.clone()
    frame = pd.DataFrame({
        "snapshot_time": [100, 100], "icao24_a": ["b", "a"], "icao24_b": ["c", "b"],
    })
    selected = select_graph_pairs(graph, frame)
    assert selected.pair_attr[:, 0].tolist() == [3.0, 1.0]
    assert torch.equal(selected.edge_index, messages)


def test_select_graph_pairs_rejects_missing_case():
    graph = Data(
        pair_ids=[("a", "b")], snapshot_time=100,
        edge_label_index=torch.tensor([[0], [1]]), pair_attr=torch.tensor([[1.0]]),
    )
    frame = pd.DataFrame({"snapshot_time": [100], "icao24_a": ["a"], "icao24_b": ["c"]})
    with pytest.raises(ValueError, match="absent from graph"):
        select_graph_pairs(graph, frame)


def test_shared_predictions_rejects_conflicting_labels(tmp_path, monkeypatch):
    import src.evaluation.controlled_runtime as benchmark

    (tmp_path / "tft_onset_history").mkdir()
    (tmp_path / "future_predictions").mkdir()
    frame = pd.DataFrame({
        "snapshot_time": [100, 101], "icao24_a": ["b", "a"], "icao24_b": ["a", "c"],
        "future_conflict": [1, 0], "probability": [0.8, 0.1],
    })
    frame.to_csv(tmp_path / "tft_onset_history" / "test.csv", index=False)
    frame.to_csv(tmp_path / "future_predictions" / "logreg_test_predictions.csv", index=False)
    graph_path = tmp_path / "gnn.csv"
    graph_frame = frame.iloc[::-1].copy()
    graph_frame.to_csv(graph_path, index=False)
    monkeypatch.setattr(benchmark, "DATA_DIR", tmp_path)
    monkeypatch.setattr(benchmark, "TEST_PREDICTIONS_PATH", graph_path)
    shared = shared_predictions("test")
    assert len(shared) == 2
    assert np.array_equal(shared["future_conflict"].to_numpy(), [1, 0])
    graph_frame.loc[graph_frame["snapshot_time"] == 100, "future_conflict"] = 0
    graph_frame.to_csv(graph_path, index=False)
    with pytest.raises(ValueError, match="labels disagree"):
        shared_predictions("test")
