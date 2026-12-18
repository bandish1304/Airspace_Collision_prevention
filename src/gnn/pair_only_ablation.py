"""Train GraphSAGE on isolated target pairs, without surrounding traffic."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch_geometric.data import Data

from src.gnn.data import FeatureScaler
from src.gnn.future_tuning import load_graphs
from src.gnn.training_study import run_config

OUTPUT_DIR = Path("data") / "processed" / "graphsage_pair_only_ablation"


def isolate_pairs(graph: Data) -> Data:
    """Make an independent two-node graph for each labeled target pair."""
    endpoints = graph.edge_label_index
    pair_count = endpoints.size(1)
    if endpoints.shape != (2, graph.edge_label.numel()):
        raise ValueError("Pair indices and labels must have matching lengths.")
    if graph.pair_attr.size(0) != pair_count:
        raise ValueError("Pair features and indices must have matching lengths.")

    nodes = graph.x[endpoints.t().reshape(-1)]
    first = torch.arange(pair_count, device=endpoints.device, dtype=torch.long) * 2
    label_index = torch.stack((first, first + 1))
    return Data(
        x=nodes,
        edge_index=torch.cat((label_index, label_index.flip(0)), dim=1),
        edge_label_index=label_index,
        pair_attr=graph.pair_attr,
        edge_label=graph.edge_label,
        num_nodes=2 * pair_count,
    )


def main() -> None:
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(f"Ablation output directory is not empty: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    print("Loading training and validation graphs...", flush=True)
    train_graphs = load_graphs("train")
    validation_graphs = load_graphs("validation")
    scaler = FeatureScaler().fit(train_graphs)
    train = [isolate_pairs(g) for g in scaler.transform(train_graphs)]
    validation = [isolate_pairs(g) for g in scaler.transform(validation_graphs)]
    print(
        f"Loaded {len(train)} training and {len(validation)} validation graphs.",
        flush=True,
    )
    result = run_config(
        train, validation, scaler, layers=2, hidden=64,
        output_dir=OUTPUT_DIR, name_suffix="pair_only",
    )
    pd.DataFrame([result]).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    print(f"Pair-only ablation saved to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
