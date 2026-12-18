"""Compare GraphSAGE training duration and capacity on the validation split."""

from __future__ import annotations

import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.gnn.data import FeatureScaler, NODE_FEATURES
from src.gnn.future_tuning import SEED, load_graphs
from src.gnn.model import GraphSAGEEdgeClassifier

OUTPUT_DIR = Path("data") / "processed" / "graphsage_training_study"
CONFIGS = ((1, 32), (2, 32), (2, 64), (2, 128), (3, 64))
MAX_EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 0.001


def evaluate(model, graphs, loss_fn):
    """Evaluate the same weighted loss per pair and return labels and scores."""
    model.eval()
    loss_sum, count = 0.0, 0
    labels, probabilities = [], []
    with torch.no_grad():
        for graph in graphs:
            n = graph.edge_label.numel()
            if not n:
                continue
            logits = model(graph)
            loss_sum += loss_fn(logits, graph.edge_label).item() * n
            count += n
            labels.append(graph.edge_label.numpy())
            probabilities.append(torch.sigmoid(logits).numpy())
    if not count:
        raise ValueError("No labeled pairs available for evaluation.")
    return loss_sum / count, np.concatenate(labels), np.concatenate(probabilities)


def run_config(
    train,
    validation,
    scaler,
    layers,
    hidden,
    output_dir,
    max_epochs=MAX_EPOCHS,
    patience=PATIENCE,
    use_neighbors=True,
    name_suffix=None,
    seed=SEED,
):
    if not use_neighbors:
        train = [graph_without_neighbors(graph) for graph in train]
        validation = [graph_without_neighbors(graph) for graph in validation]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GraphSAGEEdgeClassifier(
        node_features=len(NODE_FEATURES),
        pair_features=train[0].pair_attr.size(1),
        hidden_channels=hidden,
        num_layers=layers,
        dropout=0.2,
        aggr="mean",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    positives = sum(int(g.edge_label.sum()) for g in train)
    total = sum(g.edge_label.numel() for g in train)
    if not 0 < positives < total:
        raise ValueError("Training labels must contain both classes.")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((total - positives) / positives))
    name = f"layers{layers}_hidden{hidden}"
    if name_suffix:
        name = f"{name_suffix}_{name}"
    history = []
    best_ap, best_epoch, stale = -1.0, 0, 0
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for index in torch.randperm(len(train)).tolist():
            graph = train[index]
            if not graph.edge_label.numel():
                continue
            optimizer.zero_grad()
            loss = loss_fn(model(graph), graph.edge_label)
            loss.backward()
            optimizer.step()

        train_loss, _, _ = evaluate(model, train, loss_fn)
        val_loss, labels, probabilities = evaluate(model, validation, loss_fn)
        if np.unique(labels).size != 2:
            raise ValueError("Validation labels must contain both classes.")
        ap = float(average_precision_score(labels, probabilities))
        predicted = probabilities >= 0.5
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_ap": ap,
            "precision": precision_score(labels, predicted, zero_division=0),
            "recall": recall_score(labels, predicted, zero_division=0),
            "f1": f1_score(labels, predicted, zero_division=0),
            "elapsed_seconds": time.perf_counter() - started,
        })
        if ap > best_ap:
            best_ap, best_epoch, stale = ap, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": {"num_layers": layers, "hidden_channels": hidden, "dropout": 0.2,
                           "aggr": "mean", "learning_rate": LEARNING_RATE, "seed": seed,
                           "use_neighbors": use_neighbors},
                "best_epoch": best_epoch,
                "validation_ap": best_ap,
                "scaler": {"node_mean": scaler.node_mean, "node_std": scaler.node_std,
                           "pair_mean": scaler.pair_mean, "pair_std": scaler.pair_std},
            }, output_dir / f"{name}_best.pt")
        else:
            stale += 1
        pd.DataFrame(history).to_csv(output_dir / f"{name}_history.csv", index=False)
        print(f"{name} epoch {epoch}: train loss={train_loss:.4f}, validation loss={val_loss:.4f}, AP={ap:.4f}", flush=True)
        if stale >= patience:
            break
    best = history[best_epoch - 1]
    return {
        "layers": layers, "hidden": hidden, "epochs_run": len(history),
        "best_epoch": best_epoch, "validation_ap": best_ap,
        "validation_loss": best["validation_loss"], "precision": best["precision"],
        "recall": best["recall"], "f1": best["f1"],
        "elapsed_seconds": time.perf_counter() - started,
    }


def graph_without_neighbors(graph):
    """Keep nodes and pair targets, but remove every message-passing edge."""
    graph = graph.clone()
    graph.edge_index = torch.empty((2, 0), dtype=torch.long, device=graph.edge_index.device)
    return graph


def main():
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        raise FileExistsError(f"Study output directory is not empty: {OUTPUT_DIR}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    print("Loading training and validation graphs...", flush=True)
    train_graphs = load_graphs("train")
    validation_graphs = load_graphs("validation")
    scaler = FeatureScaler().fit(train_graphs)
    train, validation = scaler.transform(train_graphs), scaler.transform(validation_graphs)
    print(f"Loaded {len(train)} training and {len(validation)} validation graphs.", flush=True)
    results = []
    for layers, hidden in CONFIGS:
        results.append(run_config(train, validation, scaler, layers, hidden, OUTPUT_DIR))
        pd.DataFrame(results).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    figure, axes = plt.subplots(len(CONFIGS), 1, figsize=(9, 15), constrained_layout=True)
    for ax, (layers, hidden) in zip(axes, CONFIGS):
        history = pd.read_csv(OUTPUT_DIR / f"layers{layers}_hidden{hidden}_history.csv")
        ax.plot(history["epoch"], history["train_loss"], label="Training")
        ax.plot(history["epoch"], history["validation_loss"], label="Validation")
        ax.set_title(f"{layers} layers, {hidden} hidden dimensions")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weighted BCE loss")
        ax.legend()
    figure.savefig(OUTPUT_DIR / "loss_curves.png", dpi=150)
    plt.close(figure)
    print(f"Study results saved to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
