import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

from src.evaluation.compare_models import metrics
from src.gnn.data import FeatureScaler
from src.gnn.model import GraphSAGEEdgeClassifier
from src.gnn.multiseed_ablation import predictions, summarize, variant_graphs, SEEDS, SETTINGS, METRICS
from src.gnn.pair_only_ablation import isolate_pairs
from src.gnn.training_study import evaluate, graph_without_neighbors, run_config


class TrainingStudyTests(unittest.TestCase):
    def test_isolated_pairs_keep_targets_and_exclude_other_aircraft(self):
        torch.manual_seed(42)
        graph = Data(
            x=torch.tensor([[1.], [2.], [3.], [4.]]),
            edge_index=torch.tensor([[0, 1, 0, 2, 1, 3], [1, 0, 2, 0, 3, 1]]),
            edge_label_index=torch.tensor([[0, 0], [1, 2]]),
            pair_attr=torch.tensor([[10.], [20.]]),
            edge_label=torch.tensor([1., 0.]),
        )
        isolated = isolate_pairs(graph)
        self.assertTrue(torch.equal(isolated.x[:, 0], torch.tensor([1., 2., 1., 3.])))
        self.assertTrue(torch.equal(isolated.edge_label_index, torch.tensor([[0, 2], [1, 3]])))
        self.assertTrue(torch.equal(isolated.edge_index, torch.tensor([[0, 2, 1, 3], [1, 3, 0, 2]])))
        self.assertTrue(torch.equal(isolated.pair_attr, graph.pair_attr))
        self.assertTrue(torch.equal(isolated.edge_label, graph.edge_label))

        model = GraphSAGEEdgeClassifier(1, 1, hidden_channels=8, dropout=0)
        model.eval()
        modified = graph.clone()
        modified.x[2:] += 100
        with torch.no_grad():
            before = model(isolated)
            after = model(isolate_pairs(modified))
        self.assertTrue(torch.equal(before[0], after[0]))

    def test_isolated_pairs_reject_misaligned_inputs(self):
        graph = Data(
            x=torch.ones((2, 1)),
            edge_label_index=torch.tensor([[0], [1]]),
            pair_attr=torch.empty((0, 1)),
            edge_label=torch.tensor([1.]),
        )
        with self.assertRaisesRegex(ValueError, "Pair features"):
            isolate_pairs(graph)

    def test_graph_without_neighbors_keeps_pair_inputs_and_labels(self):
        graph = Data(
            x=torch.ones((2, 6)),
            edge_index=torch.tensor([[0, 1], [1, 0]]),
            edge_label_index=torch.tensor([[0], [1]]),
            pair_attr=torch.ones((1, 6)),
            edge_label=torch.tensor([1.]),
        )

        result = graph_without_neighbors(graph)

        self.assertEqual(result.edge_index.shape, (2, 0))
        self.assertTrue(torch.equal(result.x, graph.x))
        self.assertTrue(torch.equal(result.edge_label_index, graph.edge_label_index))
        self.assertTrue(torch.equal(result.pair_attr, graph.pair_attr))
        self.assertTrue(torch.equal(result.edge_label, graph.edge_label))
        self.assertEqual(graph.edge_index.shape[1], 2)

    def test_saves_curves_and_best_checkpoint_for_labeled_graphs(self):
        torch.set_num_threads(1)
        graph = Data(
            x=torch.tensor([[1., 0., 1., 0., 1., 0.], [0., 1., 0., 1., 0., 1.], [1., 1., 0., 0., 1., 1.]]),
            edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            edge_label_index=torch.tensor([[0, 1], [1, 2]]),
            pair_attr=torch.tensor([[1., 0., 1., 0., 1., 0.], [0., 1., 0., 1., 0., 1.]]),
            edge_label=torch.tensor([1., 0.]),
        )
        scaler = FeatureScaler().fit([graph])
        graphs = scaler.transform([graph])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = run_config(graphs, graphs, scaler, 1, 4, output, max_epochs=2, patience=2, seed=43)
            history = pd.read_csv(output / "layers1_hidden4_history.csv")
            checkpoint = torch.load(output / "layers1_hidden4_best.pt", weights_only=True)
            self.assertEqual(len(history), 2)
            self.assertEqual(result["best_epoch"], checkpoint["best_epoch"])
            self.assertEqual(checkpoint["config"]["seed"], 43)
            self.assertAlmostEqual(result["validation_ap"], history["validation_ap"].max())
            self.assertTrue(history[["train_loss", "validation_loss", "validation_ap"]].notna().all().all())

    def test_evaluate_rejects_graphs_without_labels(self):
        graph = Data(edge_label=torch.empty(0))
        with self.assertRaisesRegex(ValueError, "No labeled pairs"):
            evaluate(torch.nn.Linear(1, 1), [graph], torch.nn.BCEWithLogitsLoss())

    def test_predictions_preserve_original_pair_ids_for_isolated_pairs(self):
        graph = Data(
            x=torch.tensor([[1.], [2.], [3.]]),
            edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            edge_label_index=torch.tensor([[0, 1], [1, 2]]),
            pair_attr=torch.tensor([[1.], [2.]]),
            edge_label=torch.tensor([1., 0.]),
            pair_ids=[("B", "a"), ("b", "c")],
            snapshot_time=100,
        )
        model = GraphSAGEEdgeClassifier(1, 1, hidden_channels=4, dropout=0)
        frame = predictions(model, [graph], variant_graphs([graph], "pair_only"))
        self.assertEqual(frame["icao24_a"].tolist(), ["a", "b"])
        self.assertEqual(frame["icao24_b"].tolist(), ["b", "c"])
        self.assertEqual(frame["future_conflict"].tolist(), [1., 0.])
        broken = isolate_pairs(graph)
        broken.edge_label = broken.edge_label.flip(0)
        with self.assertRaisesRegex(ValueError, "labels do not match"):
            predictions(model, [graph], [broken])

    def test_summary_requires_all_runs_and_uses_sample_standard_deviation(self):
        rows = [
            {"seed": seed, "setting": setting, "split": split,
             **{metric: float(seed - 42) for metric in METRICS}}
            for seed in SEEDS for setting in SETTINGS for split in ("validation", "test")
        ]
        result = summarize(pd.DataFrame(rows))
        self.assertEqual(len(result), 6)
        self.assertAlmostEqual(result.iloc[0][("average_precision", "mean")], 2.0)
        self.assertAlmostEqual(result.iloc[0][("average_precision", "std")], 1.58113883008)
        with self.assertRaisesRegex(ValueError, "exactly one row"):
            summarize(pd.DataFrame(rows[:-1]))

    def test_recall_at_k_ranks_within_each_snapshot(self):
        frame = pd.DataFrame([
            (timestamp, "a", f"b{i:02}", int(i in (0, 5, 10)), 1.0 - i / 20)
            for timestamp in (100, 200) for i in range(11)
        ], columns=["snapshot_time", "icao24_a", "icao24_b", "future_conflict", "probability"])
        result = metrics("model", frame, threshold=0.5)
        self.assertAlmostEqual(result["recall_at_5"], 1 / 3)
        self.assertAlmostEqual(result["recall_at_10"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
