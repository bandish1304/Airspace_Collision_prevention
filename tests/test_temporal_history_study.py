import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from src.features.sequences import WindowSet
from src.gnn.temporal_history_study import HistoryGraphSAGE, attach_histories


def test_attach_histories_preserves_message_edges_and_pair_alignment():
    graph = Data(
        x=torch.ones((3, 6)),
        edge_index=torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]]),
        edge_label_index=torch.tensor([[0, 0], [1, 2]]),
        pair_attr=torch.ones((2, 6)), edge_label=torch.tensor([1., 0.]),
        pair_ids=[("a", "b"), ("a", "c")], snapshot_time=100,
    )
    windows = WindowSet(
        features=np.arange(360, dtype=np.float32).reshape(60, 6),
        feature_names=list("abcdef"), window_frames=30, ends=np.array([29, 59]),
        y_future=np.zeros(2), y_now=np.zeros(2), pair_id=np.array([0, 1]),
        end_time=np.array([100, 100]), session="test",
    )
    metadata = pd.DataFrame({
        "snapshot_time": [100], "icao24_a": ["a"], "icao24_b": ["c"], "window_index": [1],
    })
    result = attach_histories(graph, windows, metadata)
    assert torch.equal(result.edge_index, graph.edge_index)
    assert result.pair_ids == [("a", "c")]
    assert result.edge_label.tolist() == [0.]
    assert np.array_equal(result.pair_history.numpy()[0], windows.gather(np.array([1]))[0])


def test_history_model_uses_history_and_rejects_bad_shape():
    torch.manual_seed(42)
    model = HistoryGraphSAGE().eval()
    graph = Data(
        x=torch.ones((2, 6)), edge_index=torch.tensor([[0, 1], [1, 0]]),
        edge_label_index=torch.tensor([[0], [1]]), pair_attr=torch.ones((1, 6)),
        pair_history=torch.zeros((1, 30, 6)),
    )
    with torch.no_grad():
        original = model(graph)
        graph.pair_history[:, -1, 0] = 10
        changed = model(graph)
    assert not torch.allclose(original, changed)
    graph.pair_history = torch.zeros((1, 29, 6))
    with pytest.raises(ValueError, match="Pair histories"):
        model(graph)
