import torch
from torch_geometric.data import Data

from src.gnn.edge_history_study import EdgeHistoryGraphSAGE, attach_message_features
from src.gnn.temporal_history_study import HistoryGraphSAGE


def test_zero_edge_contributions_match_baseline_and_learn():
    torch.manual_seed(42)
    baseline = HistoryGraphSAGE().eval()
    baseline_rng = torch.get_rng_state()
    torch.manual_seed(42)
    edge_model = EdgeHistoryGraphSAGE().eval()
    assert torch.equal(torch.get_rng_state(), baseline_rng)
    graph = Data(
        x=torch.tensor([[34., -118., 3000., 200., 0., 1.],
                        [34.1, -118.1, 3200., 180., 1., 0.],
                        [34.2, -118.2, 3300., 170., 0., -1.]]),
        edge_index=torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]]),
        edge_label_index=torch.tensor([[0], [1]]),
        pair_attr=torch.ones((1, 6)), pair_history=torch.zeros((1, 30, 6)),
        snapshot_time=100,
    )
    attach_message_features(graph)
    assert graph.message_attr.shape == (4, 6)
    graph.x = graph.x / torch.tensor([40., 120., 4000., 250., 1., 1.])
    graph.message_attr = graph.message_attr / torch.tensor([20., 1000., 200., 180., 10., 1.])
    assert torch.allclose(baseline(graph), edge_model(graph), atol=1e-6)
    edge_model(graph).sum().backward()
    assert edge_model.edge_projections[0].weight.grad.abs().sum() > 0
    with torch.no_grad():
        edge_model.edge_projections[0].weight.fill_(0.001)
        original = edge_model(graph)
        graph.message_attr[1, 0] += 10
        changed = edge_model(graph)
    assert not torch.allclose(original, changed)
