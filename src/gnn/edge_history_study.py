"""Test pair-feature messages in a history-aware GraphSAGE model."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.utils import scatter

from src.evaluation.compare_models import metrics
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_test_set import sha256
from src.features.model_inputs import MODEL_FEATURES
from src.gnn.data import FeatureScaler, NODE_FEATURES
from src.gnn.temporal_history_study import (
    MAX_EPOCHS, PATIENCE, SCALER_SOURCE, SEED, HistoryGraphSAGE, atomic_save,
    evaluate, make_dataset, scale_graphs, source_hashes,
)
from src.graph.sparse_graph import build_edge_features

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "graphsage_edge_history"
REPORT_DIR = PROJECT_ROOT / "experiments" / "eda" / "graphsage_edge_history"


class EdgeHistoryGraphSAGE(HistoryGraphSAGE):
    """Add the mean learned edge-feature contribution to each SAGE layer."""

    def __init__(self) -> None:
        super().__init__()
        rng = torch.get_rng_state()
        self.edge_projections = nn.ModuleList([
            nn.Linear(len(MODEL_FEATURES), 64, bias=False) for _ in self.graph.convs
        ])
        for projection in self.edge_projections:
            nn.init.zeros_(projection.weight)
        torch.set_rng_state(rng)

    def forward(self, graph):
        x, edge_index = graph.x, graph.edge_index
        if graph.message_attr.shape != (edge_index.size(1), len(MODEL_FEATURES)):
            raise ValueError("Message features must match the directed graph edges.")
        for conv, projection in zip(self.graph.convs, self.edge_projections):
            edge_messages = projection(graph.message_attr)
            neighbor_edges = scatter(
                edge_messages, edge_index[1], dim=0, dim_size=x.size(0), reduce="mean"
            )
            x = (conv(x, edge_index) + neighbor_edges).relu()
            x = nn.functional.dropout(x, p=self.graph.dropout, training=self.training)
        first = x[graph.edge_label_index[0]]
        second = x[graph.edge_label_index[1]]
        pair = torch.cat(
            [first + second, (first - second).abs(), first * second, graph.pair_attr], dim=-1
        )
        if graph.pair_history.shape != (len(pair), 30, len(MODEL_FEATURES)):
            raise ValueError("Pair histories must have shape (pairs, 30, 6).")
        _, state = self.history_encoder(graph.pair_history)
        return self.graph.classify_pair_representations(torch.cat([pair, state[-1]], dim=-1))


def attach_message_features(graph):
    """Calculate directed relationship features from current raw aircraft states."""
    nodes = pd.DataFrame(graph.x.numpy(), columns=NODE_FEATURES)
    source, target = graph.edge_index.numpy()
    values = build_edge_features(nodes, source, target)[MODEL_FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite message features at snapshot {graph.snapshot_time}.")
    graph.message_attr = torch.from_numpy(values)
    return graph


def prepare_graphs(split: str, scaler: FeatureScaler):
    raw = make_dataset(split)
    for graph in raw:
        attach_message_features(graph)
    scaled = scale_graphs(raw, scaler)
    for graph, original in zip(scaled, raw):
        graph.message_attr = (
            (original.message_attr.double() - scaler.pair_mean) / scaler.pair_std
        ).float()
    return scaled


def run(resume: bool, seed: int = SEED):
    torch.set_num_threads(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    last_path = OUTPUT_DIR / f"seed{seed}_last.pt"
    best_path = OUTPUT_DIR / f"seed{seed}_best.pt"
    report_path = REPORT_DIR / f"seed{seed}_metrics.json"
    history_path = REPORT_DIR / f"seed{seed}_history.csv"
    if report_path.exists():
        raise FileExistsError(f"Completed run exists: {report_path}")
    if resume != last_path.exists():
        raise ValueError("Use --resume only when an existing last checkpoint is available.")
    if not resume and (best_path.exists() or history_path.exists()):
        raise FileExistsError("Partial output exists without a last checkpoint; inspect it before starting.")
    saved_scaler = torch.load(SCALER_SOURCE, map_location="cpu", weights_only=True)
    scaler = FeatureScaler()
    for name in ("node_mean", "node_std", "pair_mean", "pair_std"):
        setattr(scaler, name, saved_scaler["scaler"][name])
    scaler_hash = sha256(SCALER_SOURCE)
    sources = source_hashes()
    sources[str(Path(__file__).relative_to(PROJECT_ROOT))] = sha256(Path(__file__))
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["scaler_sha256"] != scaler_hash or state["source_sha256"] != sources:
            raise ValueError("Study source files changed since the saved run.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print("Preparing training and validation histories and message features...", flush=True)
    train = prepare_graphs("train", scaler)
    validation = prepare_graphs("validation", scaler)
    positive = sum(int(graph.edge_label.sum()) for graph in train)
    count = sum(graph.edge_label.numel() for graph in train)
    if not 0 < positive < count:
        raise ValueError("Training data must include both classes.")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((count - positive) / positive))
    model = EdgeHistoryGraphSAGE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history, best_ap, best_epoch, stale = [], -1.0, 0, 0
    if resume:
        if not best_path.exists():
            raise FileNotFoundError("Best checkpoint missing; cannot safely resume.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        history, best_ap, best_epoch, stale = (
            state["history"], state["best_ap"], state["best_epoch"], state["stale"]
        )
    for epoch in range(len(history) + 1, MAX_EPOCHS + 1):
        if stale >= PATIENCE:
            break
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        for index in torch.randperm(len(train)).tolist():
            graph = train[index]
            optimizer.zero_grad()
            loss = loss_fn(model(graph), graph.edge_label)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * graph.edge_label.numel()
        validation_frame = evaluate(model, validation)
        ap = float(average_precision_score(validation_frame["future_conflict"], validation_frame["probability"]))
        if ap > best_ap:
            best_ap, best_epoch, stale = ap, epoch, 0
            atomic_save({"model": model.state_dict(), "epoch": epoch, "validation_ap": ap,
                         "scaler_sha256": scaler_hash}, best_path)
        else:
            stale += 1
        history.append({"epoch": epoch, "train_loss": total_loss / count, "validation_ap": ap,
                        "epoch_seconds": time.perf_counter() - started})
        atomic_save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
            "history": history, "best_ap": best_ap, "best_epoch": best_epoch, "stale": stale,
            "scaler_sha256": scaler_hash, "source_sha256": sources,
        }, last_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"Epoch {epoch}: validation AP={ap:.5f}; {history[-1]['epoch_seconds']:.1f}s", flush=True)
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    if best["epoch"] != best_epoch or best["scaler_sha256"] != scaler_hash:
        raise ValueError("Best checkpoint does not match last training state.")
    model.load_state_dict(best["model"])
    validation_frame = evaluate(model, validation)
    threshold = fit_threshold(
        validation_frame["future_conflict"].to_numpy(dtype=int),
        validation_frame["probability"].to_numpy(dtype=float),
    )
    del train, validation
    gc.collect()
    print("Preparing held-out test histories and message features...", flush=True)
    test_frame = evaluate(model, prepare_graphs("test", scaler))
    result = {
        "seed": seed, "best_epoch": best_epoch, "epochs_completed": len(history),
        "train_pairs": count, "train_positives": positive,
        "method": "30-observation history GraphSAGE plus mean learned relative-feature contributions in each neighbor aggregation layer.",
        "message_features": MODEL_FEATURES,
        "message_feature_precision": "Computed from float32 raw node states before scaling, separately for each direction.",
        "training_target": "60-second observed onset, current outside 5 NM and 1000 ft.",
        "threshold_policy": "Validation-only 5:1 cost threshold applied unchanged to test.",
        "limitations": "Single seed, previously examined test session, observation-gap caveats; TFT was trained on a different target.",
        "scaler_sha256": scaler_hash, "best_checkpoint_sha256": sha256(best_path), "source_sha256": sources,
        "validation": metrics("Edge-history GraphSAGE", validation_frame, threshold),
        "test": metrics("Edge-history GraphSAGE", test_frame, threshold),
    }
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Resume from the last completed epoch.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(args.resume, args.seed)


if __name__ == "__main__":
    main()
