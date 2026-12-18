"""Repeat the GraphSAGE neighbor ablation and evaluate each best checkpoint."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from src.evaluation.compare_models import metrics
from src.gnn.data import FeatureScaler, NODE_FEATURES
from src.gnn.future_tuning import load_graphs
from src.gnn.model import GraphSAGEEdgeClassifier
from src.gnn.pair_only_ablation import isolate_pairs
from src.gnn.training_study import graph_without_neighbors, run_config

SEEDS = (42, 43, 44, 45, 46)
SETTINGS = ("full_neighbor", "no_message_passing", "pair_only")
METRICS = ("average_precision", "precision", "recall", "f1", "recall_at_5", "recall_at_10")
OUTPUT_DIR = Path("experiments") / "eda" / "graphsage_multiseed_ablation"
CHECKPOINT_DIR = Path("data") / "processed" / "graphsage_multiseed_ablation"


def variant_graphs(graphs, setting):
    if setting == "full_neighbor":
        return graphs
    if setting == "no_message_passing":
        return [graph_without_neighbors(graph) for graph in graphs]
    if setting == "pair_only":
        return [isolate_pairs(graph) for graph in graphs]
    raise ValueError(f"Unknown ablation setting: {setting}")


def predictions(model, original_graphs, evaluated_graphs):
    """Keep original pair IDs while scoring equivalent variant-specific targets."""
    if len(original_graphs) != len(evaluated_graphs):
        raise ValueError("Original and evaluated graph counts differ.")
    rows = []
    model.eval()
    with torch.no_grad():
        for original, evaluated in zip(original_graphs, evaluated_graphs):
            if not torch.equal(original.edge_label, evaluated.edge_label):
                raise ValueError("Variant graph labels do not match the original graph.")
            if len(original.pair_ids) != original.edge_label.numel():
                raise ValueError("Pair IDs and labels are not aligned.")
            if not original.edge_label.numel():
                continue
            scores = torch.sigmoid(model(evaluated)).cpu().numpy()
            if len(scores) != len(original.pair_ids):
                raise ValueError("Model scores and pair IDs are not aligned.")
            for (a, b), label, score in zip(
                original.pair_ids, original.edge_label.tolist(), scores
            ):
                first, second = sorted((str(a).lower(), str(b).lower()))
                rows.append((int(original.snapshot_time), first, second, label, float(score)))
    frame = pd.DataFrame(
        rows, columns=["snapshot_time", "icao24_a", "icao24_b", "future_conflict", "probability"]
    )
    if frame.empty or frame["future_conflict"].nunique() != 2:
        raise ValueError("Evaluation data must contain positive and negative pairs.")
    if frame.duplicated(["snapshot_time", "icao24_a", "icao24_b"]).any():
        raise ValueError("Evaluation data contains duplicate snapshot/pair keys.")
    return frame


def summarize(results):
    expected = {(seed, setting, split) for seed in SEEDS for setting in SETTINGS
                for split in ("validation", "test")}
    actual = list(zip(results["seed"], results["setting"], results["split"]))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Results must contain exactly one row per seed, setting, and split.")
    return (
        results.groupby(["split", "setting"], sort=True)[list(METRICS)]
        .agg(["mean", "std"])
        .reset_index()
    )


def main():
    torch.set_num_threads(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading shared training, validation, and test graphs...", flush=True)
    original = {split: load_graphs(split) for split in ("train", "validation", "test")}
    scaler = FeatureScaler().fit(original["train"])
    scaled = {split: scaler.transform(graphs) for split, graphs in original.items()}

    for seed in SEEDS:
        for setting in SETTINGS:
            result_path = OUTPUT_DIR / f"{setting}_seed{seed}.csv"
            if result_path.exists():
                existing = pd.read_csv(result_path)
                if (len(existing) != 2 or set(existing["split"]) != {"validation", "test"}
                        or not existing["seed"].eq(seed).all()
                        or not existing["setting"].eq(setting).all()):
                    raise ValueError(f"Invalid completed run: {result_path}")
                print(f"Keeping completed run {setting}, seed {seed}.", flush=True)
                continue
            print(f"Training {setting}, seed {seed}...", flush=True)
            train = variant_graphs(scaled["train"], setting)
            validation = variant_graphs(scaled["validation"], setting)
            name = f"{setting}_seed{seed}"
            result = run_config(
                train, validation, scaler, 2, 64, CHECKPOINT_DIR,
                name_suffix=name, seed=seed, use_neighbors=setting != "no_message_passing",
            )
            checkpoint = torch.load(
                CHECKPOINT_DIR / f"{name}_layers2_hidden64_best.pt", weights_only=True
            )
            model = GraphSAGEEdgeClassifier(
                node_features=len(NODE_FEATURES),
                pair_features=train[0].pair_attr.size(1),
                hidden_channels=64, num_layers=2, dropout=0.2, aggr="mean",
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            rows = []
            for split in ("validation", "test"):
                evaluated = validation if split == "validation" else variant_graphs(scaled[split], setting)
                frame = predictions(model, original[split], evaluated)
                row = metrics(setting, frame, threshold=0.5)
                row.update(seed=seed, setting=setting, split=split,
                           best_epoch=result["best_epoch"], epochs_run=result["epochs_run"],
                           training_seconds=result["elapsed_seconds"])
                rows.append(row)
            temporary = result_path.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(temporary, index=False)
            temporary.replace(result_path)

    results = pd.concat(
        [pd.read_csv(OUTPUT_DIR / f"{setting}_seed{seed}.csv")
         for seed in SEEDS for setting in SETTINGS],
        ignore_index=True,
    )
    results.to_csv(OUTPUT_DIR / "runs.csv", index=False)
    summary = summarize(results)
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    summary.to_csv(OUTPUT_DIR / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
