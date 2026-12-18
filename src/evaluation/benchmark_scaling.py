"""Benchmark exhaustive and sparse conflict-scoring pipelines on controlled traffic."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from src.evaluation.future_label_splits import PROJECT_ROOT
from src.features.model_inputs import MODEL_FEATURES
from src.gnn.data import NODE_FEATURES
from src.gnn.future_tuning import MODEL_PATH, OUTPUT_DIR
from src.gnn.model import GraphSAGEEdgeClassifier
from src.graph.sparse_graph import build_edge_features, build_graph, build_nodes

AIRCRAFT_COUNTS = (100, 250, 500, 1000)
REPEATS = 7
SEED = 42
LOGREG_PATH = PROJECT_ROOT / "models" / "future_logistic_regression.joblib"
PLOT_PATH = OUTPUT_DIR / "scaling_benchmark.png"


def synthetic_snapshot(aircraft_count: int, seed: int) -> pd.DataFrame:
    """Create reproducible uniform traffic over a 250-by-250-NM area."""
    rng = np.random.default_rng(seed)
    latitude = 33.0 + rng.uniform(0, 250 / 60, aircraft_count)
    longitude = -120.0 + rng.uniform(
        0,
        250 / (60 * np.cos(np.radians(34.0))),
        aircraft_count,
    )
    return pd.DataFrame(
        {
            "icao24": [f"{i:06x}" for i in range(aircraft_count)],
            "latitude": latitude,
            "longitude": longitude,
            "baro_altitude": rng.uniform(6_000, 12_000, aircraft_count),
            "geo_altitude": np.nan,
            "velocity": rng.uniform(120, 260, aircraft_count),
            "true_track": rng.uniform(0, 360, aircraft_count),
            "on_ground": False,
            "snapshot_time": 1_800_000_000,
            "time_position": 1_800_000_000,
        }
    )


def timed_call(function):
    start = time.perf_counter()
    result = function()
    return result, time.perf_counter() - start


def exhaustive_run(snapshot, model):
    nodes, construction_time = timed_call(lambda: build_nodes(snapshot))
    indices, edge_time = timed_call(
        lambda: np.triu_indices(len(nodes), k=1)
    )
    pair_features, feature_time = timed_call(
        lambda: build_edge_features(nodes, *indices)
    )
    inference_start = time.perf_counter()
    model.predict_proba(pair_features[MODEL_FEATURES])
    inference_time = time.perf_counter() - inference_start
    counts = len(indices[0])
    return {
        "exhaustive_pairs": counts,
        "candidate_edges": counts,
        "construction_seconds": construction_time + edge_time + feature_time,
        "inference_seconds": inference_time,
        "end_to_end_seconds": construction_time + edge_time + feature_time + inference_time,
    }


def sparse_run(snapshot, model, scaler) -> dict:
    graph, construction_time = timed_call(lambda: build_graph(snapshot))
    graph_data, conversion_time = timed_call(
        lambda: _to_model_graph(graph, scaler)
    )
    construction_time += conversion_time
    inference_start = time.perf_counter()
    with torch.no_grad():
        model(graph_data)
    inference_time = time.perf_counter() - inference_start
    return {
        "exhaustive_pairs": len(graph["nodes"]) * (len(graph["nodes"]) - 1) // 2,
        "candidate_edges": len(graph["index_a"]),
        "construction_seconds": construction_time,
        "inference_seconds": inference_time,
        "end_to_end_seconds": construction_time + inference_time,
    }


def _to_model_graph(graph: dict, scaler: dict) -> Data:
    nodes = graph["nodes"]
    edge_a, edge_b = graph["index_a"], graph["index_b"]
    node_values = torch.tensor(nodes[NODE_FEATURES].to_numpy(), dtype=torch.float32)
    pair_values = torch.tensor(
        graph["edge_features"][MODEL_FEATURES].to_numpy(), dtype=torch.float32
    )
    node_values = ((node_values.double() - scaler["node_mean"]) / scaler["node_std"]).float()
    pair_values = ((pair_values.double() - scaler["pair_mean"]) / scaler["pair_std"]).float()
    forward = torch.tensor(np.vstack([edge_a, edge_b]), dtype=torch.long).reshape(2, -1)
    return Data(
        x=node_values,
        edge_index=torch.cat([forward, forward.flip(0)], dim=1),
        edge_label_index=forward,
        pair_attr=pair_values,
    )


def run_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not LOGREG_PATH.is_file() or not MODEL_PATH.is_file():
        raise FileNotFoundError("Run Phase 5 and Phase 6 training/finalization before benchmarking.")
    exhaustive_model = joblib.load(LOGREG_PATH)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    scaler = checkpoint["scaler"]
    pair_width = len(checkpoint["pair_features"])
    sparse_model = GraphSAGEEdgeClassifier(
        node_features=len(NODE_FEATURES),
        pair_features=pair_width,
        hidden_channels=config["hidden_channels"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        aggr=config["aggr"],
    )
    sparse_model.load_state_dict(checkpoint["model_state_dict"])
    sparse_model.eval()
    torch.set_num_threads(1)

    measurements = []
    for aircraft_count in AIRCRAFT_COUNTS:
        snapshot = synthetic_snapshot(aircraft_count, SEED + aircraft_count)
        exhaustive_run(snapshot, exhaustive_model)
        sparse_run(snapshot, sparse_model, scaler)
        for repeat in range(REPEATS):
            for pipeline, function in (
                ("Exhaustive + logistic regression", exhaustive_run),
                ("Sparse graph + GraphSAGE", sparse_run),
            ):
                if pipeline.startswith("Exhaustive"):
                    result = function(snapshot, exhaustive_model)
                else:
                    result = function(snapshot, sparse_model, scaler)
                measurements.append(
                    {
                        "aircraft": aircraft_count,
                        "repeat": repeat + 1,
                        "pipeline": pipeline,
                        **result,
                    }
                )

    runs = pd.DataFrame(measurements)
    summary = (
        runs.groupby(["aircraft", "pipeline"], as_index=False)
        .agg(
            repeats=("repeat", "count"),
            exhaustive_pairs=("exhaustive_pairs", "first"),
            candidate_edges_mean=("candidate_edges", "mean"),
            candidate_edges_std=("candidate_edges", "std"),
            construction_seconds_mean=("construction_seconds", "mean"),
            construction_seconds_std=("construction_seconds", "std"),
            inference_seconds_mean=("inference_seconds", "mean"),
            inference_seconds_std=("inference_seconds", "std"),
            end_to_end_seconds_mean=("end_to_end_seconds", "mean"),
            end_to_end_seconds_std=("end_to_end_seconds", "std"),
        )
    )
    return runs, summary


def plot_results(summary: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sparse = summary.loc[summary["pipeline"].eq("Sparse graph + GraphSAGE")]
    exhaustive = summary.loc[summary["pipeline"].eq("Exhaustive + logistic regression")]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(
        exhaustive["aircraft"],
        exhaustive["exhaustive_pairs"],
        marker="o",
        label="Exhaustive pairs",
    )
    axes[0].errorbar(
        sparse["aircraft"],
        sparse["candidate_edges_mean"],
        yerr=sparse["candidate_edges_std"].fillna(0),
        marker="o",
        label="Sparse candidate edges",
    )
    axes[0].set(xlabel="Aircraft per synthetic snapshot", ylabel="Pairs / edges", title="Candidate counts")
    axes[0].legend()
    for row, label in ((exhaustive, "Exhaustive + logistic regression"), (sparse, "Sparse graph + GraphSAGE")):
        axes[1].errorbar(
            row["aircraft"],
            row["end_to_end_seconds_mean"],
            yerr=row["end_to_end_seconds_std"].fillna(0),
            marker="o",
            capsize=3,
            label=label,
        )
    axes[1].set(
        xlabel="Aircraft per synthetic snapshot",
        ylabel="Seconds per snapshot",
        title="End-to-end runtime",
    )
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=160)
    plt.close(figure)


def main() -> None:
    runs, summary = run_benchmark()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(OUTPUT_DIR / "scaling_benchmark_runs.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "scaling_benchmark_summary.csv", index=False)
    plot_results(summary)
    print(summary.round(4).to_string(index=False))
    print(f"Saved plot: {PLOT_PATH}")


if __name__ == "__main__":
    main()
