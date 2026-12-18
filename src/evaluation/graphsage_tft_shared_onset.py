"""Evaluate existing GraphSAGE ablation checkpoints on shared TFT onset cases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.evaluation.compare_models import metrics
from src.evaluation.controlled_runtime import shared_predictions
from src.evaluation.future_label_splits import DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_test_set import PAIR_KEY, TFT_CHECKPOINT, sha256
from src.features.model_inputs import MODEL_FEATURES
from src.gnn.data import FeatureScaler, NODE_FEATURES
from src.gnn.future_tuning import load_graphs
from src.gnn.model import GraphSAGEEdgeClassifier
from src.gnn.multiseed_ablation import CHECKPOINT_DIR, SEEDS, SETTINGS, predictions, variant_graphs

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "eda" / "graphsage_tft_shared_onset"


def align_shared(shared: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Require one agreeing GraphSAGE prediction for every shared case."""
    aligned = shared.merge(
        scores[PAIR_KEY + ["future_conflict", "probability"]],
        on=PAIR_KEY, how="left", validate="one_to_one", suffixes=("", "_graph"),
    )
    if aligned[["future_conflict_graph", "probability"]].isna().any().any():
        raise ValueError("A shared case has no GraphSAGE prediction.")
    if not aligned["future_conflict"].eq(aligned["future_conflict_graph"]).all():
        raise ValueError("GraphSAGE and shared labels disagree.")
    values = aligned["probability"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("GraphSAGE probabilities must be finite and between 0 and 1.")
    return aligned.drop(columns="future_conflict_graph")


def load_checkpoint(path: Path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = GraphSAGEEdgeClassifier(
        node_features=len(NODE_FEATURES), pair_features=len(MODEL_FEATURES),
        hidden_channels=config["hidden_channels"], num_layers=config["num_layers"],
        dropout=config["dropout"], aggr=config["aggr"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    scaler = FeatureScaler()
    for name in ("node_mean", "node_std", "pair_mean", "pair_std"):
        setattr(scaler, name, checkpoint["scaler"][name])
    return model, scaler, checkpoint


def run():
    outputs = [OUTPUT_DIR / name for name in ("runs.csv", "summary.csv", "metadata.json")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Comparison output already exists; refusing to overwrite it.")
    torch.set_num_threads(1)
    shared = {split: shared_predictions(split) for split in ("validation", "test")}
    print("Loading validation and test graphs...", flush=True)
    graphs = {split: load_graphs(split) for split in ("validation", "test")}
    rows = []
    checkpoint_hashes = {}
    for setting in SETTINGS:
        for seed in SEEDS:
            path = PROJECT_ROOT / CHECKPOINT_DIR / f"{setting}_seed{seed}_layers2_hidden64_best.pt"
            model, scaler, checkpoint = load_checkpoint(path)
            if checkpoint["config"]["seed"] != seed:
                raise ValueError(f"Checkpoint seed mismatch: {path}")
            aligned = {}
            previous = pd.read_csv(
                PROJECT_ROOT / "experiments" / "eda" / "graphsage_multiseed_ablation"
                / f"{setting}_seed{seed}.csv"
            ).set_index("split")
            for split in ("validation", "test"):
                scaled = scaler.transform(graphs[split])
                scored = predictions(model, graphs[split], variant_graphs(scaled, setting))
                ap = average_precision_score(scored["future_conflict"], scored["probability"])
                if not np.isclose(ap, previous.loc[split, "average_precision"], atol=1e-6, rtol=0):
                    raise ValueError(f"{setting}, seed {seed}, {split}: saved evaluation AP did not reproduce.")
                aligned[split] = align_shared(shared[split], scored)
            threshold = fit_threshold(
                aligned["validation"]["future_conflict"].to_numpy(dtype=int),
                aligned["validation"]["probability"].to_numpy(dtype=float),
            )
            for split in ("validation", "test"):
                row = metrics(setting, aligned[split], threshold)
                row.update(split=split, setting=setting, seed=seed, best_epoch=checkpoint["best_epoch"])
                rows.append(row)
            checkpoint_hashes[path.name] = sha256(path)
            print(f"Scored {setting}, seed {seed}.", flush=True)
    tft_threshold = fit_threshold(
        shared["validation"]["future_conflict"].to_numpy(dtype=int),
        shared["validation"]["tft_probability"].to_numpy(dtype=float),
    )
    for split in ("validation", "test"):
        frame = shared[split][PAIR_KEY + ["future_conflict"]].copy()
        frame["probability"] = shared[split]["tft_probability"]
        row = metrics("TFT", frame, tft_threshold)
        row.update(split=split, setting="tft", seed=None, best_epoch=None)
        rows.append(row)
    results = pd.DataFrame(rows)
    metric_names = ["average_precision", "precision", "recall", "f1", "recall_at_5", "recall_at_10"]
    summary = results.groupby(["split", "setting"])[metric_names].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    report = {
        "target": "Observed entry within 60 seconds; pair outside 5 NM and 1000 ft at prediction time.",
        "population": "Shared 15 NM graph candidates with eligible 30-observation TFT history.",
        "threshold_policy": "Each model and seed uses 5:1 cost threshold selected on the same validation subset.",
        "seed_policy": "All five existing checkpoints per ablation are included; not selected by test performance.",
        "tft_training_caveat": "TFT was trained on the next six observations, not the 60-second onset target.",
        "other_caveats": "Previously examined test session; positive tracking gaps can obscure actual first entry; seed variability does not measure new-session variability.",
        "counts": {split: {"pairs": len(frame), "positives": int(frame["future_conflict"].sum()),
                           "snapshots": int(frame["snapshot_time"].nunique())}
                   for split, frame in shared.items()},
        "checkpoint_sha256": checkpoint_hashes,
        "source_sha256": {
            "manifest": sha256(DEFAULT_MANIFEST_PATH),
            "tft_checkpoint": sha256(TFT_CHECKPOINT),
            **{f"tft_{split}_predictions": sha256(
                PROJECT_ROOT / "data" / "processed" / "tft_onset_history" / f"{split}.csv"
            ) for split in ("validation", "test")},
        },
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(outputs[0], index=False)
    summary.to_csv(outputs[1], index=False)
    outputs[2].write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
