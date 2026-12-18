"""Compare GraphSAGE with and without neighbor message passing."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.gnn.data import FeatureScaler
from src.gnn.future_tuning import load_graphs
from src.gnn.training_study import MAX_EPOCHS, PATIENCE, run_config

OUTPUT_DIR = Path("data") / "processed" / "graphsage_neighbor_ablation"
LAYERS = 2
HIDDEN = 64


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    print("Loading the shared training and validation graphs...", flush=True)
    train_graphs = load_graphs("train")
    validation_graphs = load_graphs("validation")
    scaler = FeatureScaler().fit(train_graphs)
    train = scaler.transform(train_graphs)
    validation = scaler.transform(validation_graphs)
    print(
        f"Loaded {len(train)} training and {len(validation)} validation graphs.",
        flush=True,
    )

    summary_path = OUTPUT_DIR / "summary.csv"
    if summary_path.is_file():
        results = pd.read_csv(summary_path).to_dict(orient="records")
        known_settings = {"with_neighbors", "without_neighbors"}
        if not set(row["setting"] for row in results).issubset(known_settings):
            raise ValueError(f"Unexpected settings in existing summary: {summary_path}")
    else:
        results = []

    for label, use_neighbors in (
        ("with_neighbors", True),
        ("without_neighbors", False),
    ):
        if any(row["setting"] == label for row in results):
            print(f"Keeping completed result for {label}.", flush=True)
            continue
        results.append(
            run_config(
                train,
                validation,
                scaler,
                LAYERS,
                HIDDEN,
                OUTPUT_DIR,
                max_epochs=MAX_EPOCHS,
                patience=PATIENCE,
                use_neighbors=use_neighbors,
                name_suffix=label,
            )
        )
        results[-1]["setting"] = label
        pd.DataFrame(results).to_csv(OUTPUT_DIR / "summary.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for label, axis in zip(("with_neighbors", "without_neighbors"), axes):
        history = pd.read_csv(
            OUTPUT_DIR / f"{label}_layers{LAYERS}_hidden{HIDDEN}_history.csv"
        )
        axis.plot(history["epoch"], history["train_loss"], label="Training")
        axis.plot(history["epoch"], history["validation_loss"], label="Validation")
        axis.set_title(label.replace("_", " ").title())
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Weighted BCE loss")
        axis.legend()
    figure.savefig(OUTPUT_DIR / "loss_curves.png", dpi=150)
    plt.close(figure)
    print(f"Ablation results saved to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
