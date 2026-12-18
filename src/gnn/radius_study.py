"""Run one GraphSAGE message-radius/seed experiment at a time."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.compare_models import metrics
from src.gnn.data import FeatureScaler, NODE_FEATURES
from src.gnn.future_tuning import load_graphs
from src.gnn.model import GraphSAGEEdgeClassifier
from src.gnn.multiseed_ablation import METRICS, predictions
from src.gnn.training_study import run_config

RADII = (10, 15, 20)
SEEDS = (42, 43, 44, 45, 46)
OUTPUT_DIR = Path("experiments") / "eda" / "graphsage_radius_study"
CHECKPOINT_DIR = Path("data") / "processed" / "graphsage_radius_study"


def graph_statistics(graphs):
    rows = []
    for graph in graphs:
        nodes = graph.num_nodes
        directed_edges = graph.edge_index.size(1)
        if directed_edges % 2:
            raise ValueError("Expected paired directed message edges.")
        edges = directed_edges // 2
        possible = nodes * (nodes - 1) // 2
        rows.append({
            "snapshot_time": int(graph.snapshot_time),
            "nodes": nodes,
            "edges": edges,
            "average_degree": 2 * edges / nodes if nodes else 0.0,
            "density": edges / possible if possible else 0.0,
        })
    return pd.DataFrame(rows)


def pair_fingerprint(graphs):
    digest = hashlib.sha256()
    for graph in graphs:
        if len(graph.pair_ids) != graph.edge_label.numel():
            raise ValueError("Pair IDs and labels are not aligned.")
        rows = sorted(
            (min(str(a).lower(), str(b).lower()), max(str(a).lower(), str(b).lower()), int(label))
            for (a, b), label in zip(graph.pair_ids, graph.edge_label.tolist())
        )
        digest.update((json.dumps([int(graph.snapshot_time), rows]) + "\n").encode())
    return digest.hexdigest()


def inference_time(model, graphs, repeats=3):
    model.eval()
    with torch.inference_mode():
        for graph in graphs:
            if graph.edge_label.numel():
                model(graph)
        timings = []
        for _ in range(repeats):
            started = time.perf_counter()
            for graph in graphs:
                if graph.edge_label.numel():
                    model(graph)
            timings.append(time.perf_counter() - started)
    return float(np.mean(timings))


def update_summary():
    paths = sorted(OUTPUT_DIR.glob("radius*_seed*.csv"))
    if not paths:
        return
    results = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    if results.duplicated(["radius_nm", "seed", "split"]).any():
        raise ValueError("Duplicate radius/seed/split results.")
    for split, rows in results.groupby("split"):
        if rows["pair_fingerprint"].nunique() != 1 or rows["train_pair_fingerprint"].nunique() != 1:
            raise ValueError(f"Candidate pairs differ across runs for {split}.")
    results.to_csv(OUTPUT_DIR / "runs.csv", index=False)
    grouped = results.groupby(["radius_nm", "split"])
    columns = [*METRICS, "mean_nodes", "mean_edges", "total_edges", "mean_degree",
               "mean_density", "graph_build_ms_per_snapshot",
               "inference_seconds_per_pass", "training_seconds"]
    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.insert(0, "seeds_completed", grouped.size())
    summary.reset_index().to_csv(OUTPUT_DIR / "summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", required=True, type=int, choices=RADII)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"radius{args.radius}_seed{args.seed}"
    result_path = OUTPUT_DIR / f"{name}.csv"
    if result_path.exists():
        print(f"Run already completed: {result_path}", flush=True)
        update_summary()
        return

    original, build_times, stats = {}, {}, {}
    for split in ("train", "validation", "test"):
        print(f"Loading {split} graphs at {args.radius} NM...", flush=True)
        build_times[split] = []
        original[split] = load_graphs(split, args.radius, build_times[split])
        stats[split] = graph_statistics(original[split])
        if len(stats[split]) != len(build_times[split]):
            raise ValueError("Graph construction timings do not match snapshots.")
    fingerprints = {split: pair_fingerprint(graphs) for split, graphs in original.items()}
    for path in OUTPUT_DIR.glob("radius*_seed*.csv"):
        previous = pd.read_csv(path)
        for split in ("validation", "test"):
            matches = previous.loc[previous["split"].eq(split), "pair_fingerprint"]
            train_matches = previous.loc[previous["split"].eq(split), "train_pair_fingerprint"]
            if (len(matches) != 1 or matches.iloc[0] != fingerprints[split]
                    or len(train_matches) != 1 or train_matches.iloc[0] != fingerprints["train"]):
                raise ValueError(f"Candidate-pair mismatch with {path} for {split}.")

    scaler = FeatureScaler().fit(original["train"])
    scaled = {split: scaler.transform(graphs) for split, graphs in original.items()}
    result = run_config(
        scaled["train"], scaled["validation"], scaler, 2, 64, CHECKPOINT_DIR,
        name_suffix=name, seed=args.seed,
    )
    checkpoint = torch.load(
        CHECKPOINT_DIR / f"{name}_layers2_hidden64_best.pt", weights_only=True
    )
    model = GraphSAGEEdgeClassifier(
        node_features=len(NODE_FEATURES),
        pair_features=scaled["train"][0].pair_attr.size(1),
        hidden_channels=64, num_layers=2, dropout=0.2, aggr="mean",
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    rows = []
    for split in ("validation", "test"):
        frame = predictions(model, original[split], scaled[split])
        row = metrics(name, frame, threshold=0.5)
        row.update(
            radius_nm=args.radius, seed=args.seed, split=split,
            best_epoch=result["best_epoch"], epochs_run=result["epochs_run"],
            training_seconds=result["elapsed_seconds"],
            snapshots=len(stats[split]),
            mean_nodes=stats[split]["nodes"].mean(),
            mean_edges=stats[split]["edges"].mean(),
            total_edges=stats[split]["edges"].sum(),
            mean_degree=stats[split]["average_degree"].mean(),
            mean_density=stats[split]["density"].mean(),
            graph_build_seconds=sum(build_times[split]),
            graph_build_ms_per_snapshot=1000 * np.mean(build_times[split]),
            inference_seconds_per_pass=inference_time(model, scaled[split]),
            pair_fingerprint=fingerprints[split], train_pair_fingerprint=fingerprints["train"],
            platform=platform.platform(), processor=platform.processor(),
            torch_version=torch.__version__, torch_threads=torch.get_num_threads(),
        )
        rows.append(row)
    temporary = result_path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(result_path)
    update_summary()
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
