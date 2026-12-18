"""Train a spatial GraphSAGE with past pair histories on 60-second onset."""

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

from src.evaluation.compare_models import metrics
from src.evaluation.controlled_runtime import shared_predictions
from src.evaluation.future_label_splits import DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.tft_onset_history_evaluation import build_input_windows
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_test_set import PAIR_KEY, load_pair_observations, normalize_pair_ids, sha256
from src.features.model_inputs import MODEL_FEATURES
from src.features.sequence_splits import SESSION_DIR
from src.evaluation.splits import DEFAULT_OUTPUT_PATH
from src.gnn.data import FeatureScaler, NODE_FEATURES
from src.gnn.future_tuning import load_graphs
from src.gnn.model import GraphSAGEEdgeClassifier

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "graphsage_temporal_history"
REPORT_DIR = PROJECT_ROOT / "experiments" / "eda" / "graphsage_temporal_history"
SCALER_SOURCE = (
    PROJECT_ROOT / "data" / "processed" / "graphsage_multiseed_ablation"
    / "full_neighbor_seed42_layers2_hidden64_best.pt"
)
SEED = 42
MAX_EPOCHS = 30
PATIENCE = 5


class HistoryGraphSAGE(nn.Module):
    """Encode the current graph and the target pair's ordered input history."""

    def __init__(self) -> None:
        super().__init__()
        self.graph = GraphSAGEEdgeClassifier(
            node_features=len(NODE_FEATURES), pair_features=len(MODEL_FEATURES),
            hidden_channels=64, num_layers=2, dropout=0.2,
        )
        self.history_encoder = nn.GRU(input_size=len(MODEL_FEATURES), hidden_size=32, batch_first=True)
        self.graph.head = nn.Sequential(
            nn.Linear(3 * 64 + len(MODEL_FEATURES) + 32, 64),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1),
        )

    def forward(self, graph):
        pair = self.graph.pair_representations(graph)
        if graph.pair_history.shape != (len(pair), 30, len(MODEL_FEATURES)):
            raise ValueError("Pair histories must have shape (pairs, 30, 6).")
        _, state = self.history_encoder(graph.pair_history)
        return self.graph.classify_pair_representations(torch.cat([pair, state[-1]], dim=-1))


def attach_histories(graph, windows, metadata: pd.DataFrame):
    """Keep target pairs with histories; retain the complete message graph."""
    pairs = pd.DataFrame(graph.pair_ids, columns=["icao24_a", "icao24_b"])
    pairs["snapshot_time"] = graph.snapshot_time
    pairs["edge_position"] = np.arange(len(pairs))
    pairs = normalize_pair_ids(pairs)
    chosen = pairs.merge(
        metadata[PAIR_KEY + ["window_index"]], on=PAIR_KEY, how="inner", validate="one_to_one"
    )
    index = torch.tensor(chosen["edge_position"].to_numpy(dtype=np.int64))
    result = graph.clone()
    result.edge_label_index = graph.edge_label_index[:, index]
    result.edge_label = graph.edge_label[index]
    result.pair_attr = graph.pair_attr[index]
    result.pair_ids = list(zip(chosen["icao24_a"], chosen["icao24_b"]))
    result.pair_history = torch.from_numpy(
        windows.gather(chosen["window_index"].to_numpy(dtype=np.int64))
    )
    return result


def make_dataset(split: str):
    """Construct 30-observation history cases in each independent session."""
    graphs = load_graphs(split)
    by_timestamp = {graph.snapshot_time: graph for graph in graphs}
    if len(by_timestamp) != len(graphs):
        raise ValueError(f"Duplicate {split} graph timestamps.")
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    selected = manifest.loc[manifest["split"].eq(split)]
    if selected.empty:
        raise ValueError(f"No {split} sessions in manifest.")
    expected = shared_predictions(split) if split in ("validation", "test") else None
    expected_keys = expected[PAIR_KEY] if expected is not None else None
    result = []
    for row in selected.itertuples(index=False):
        session = row.session_file.replace("_future_labels.csv", ".csv")
        print(f"Building {split} histories: {session}", flush=True)
        observations, codes = load_pair_observations(session, split)
        windows, metadata = build_input_windows(observations, codes, session)
        metadata = normalize_pair_ids(metadata)
        if expected_keys is not None:
            metadata = metadata.merge(expected_keys, on=PAIR_KEY, how="inner", validate="one_to_one")
        for timestamp, frame in metadata.groupby("snapshot_time", sort=True):
            if timestamp not in by_timestamp:
                if expected is not None:
                    raise ValueError(f"Missing graph for shared {split} timestamp {timestamp}.")
                continue
            graph = attach_histories(by_timestamp[timestamp], windows, frame)
            if graph.edge_label.numel():
                result.append(graph)
        del observations, windows, metadata
        gc.collect()
    if not result:
        raise ValueError(f"No usable {split} history graphs.")
    if expected is not None:
        rows = [
            (graph.snapshot_time, a, b, int(label))
            for graph in result for (a, b), label in zip(graph.pair_ids, graph.edge_label.tolist())
        ]
        actual = pd.DataFrame(rows, columns=PAIR_KEY + ["label"])
        matched = expected.merge(actual, on=PAIR_KEY, how="outer", validate="one_to_one", indicator=True)
        if matched["_merge"].ne("both").any() or not matched["future_conflict"].eq(matched["label"]).all():
            raise ValueError(f"{split} histories do not match all shared cases and labels.")
    return result


def scale_graphs(graphs, scaler: FeatureScaler):
    scaled = scaler.transform(graphs)
    for original, graph in zip(graphs, scaled):
        graph.pair_history = (
            (original.pair_history.double() - scaler.pair_mean) / scaler.pair_std
        ).float()
    return scaled


def evaluate(model, graphs):
    model.eval()
    rows = []
    with torch.inference_mode():
        for graph in graphs:
            probabilities = torch.sigmoid(model(graph)).numpy()
            if len(probabilities) != len(graph.pair_ids):
                raise ValueError("Predictions and pair IDs do not match.")
            for (a, b), label, probability in zip(graph.pair_ids, graph.edge_label.tolist(), probabilities):
                rows.append((graph.snapshot_time, a, b, int(label), float(probability)))
    frame = pd.DataFrame(rows, columns=PAIR_KEY + ["future_conflict", "probability"])
    if frame.empty or frame.duplicated(PAIR_KEY).any() or frame["future_conflict"].nunique() != 2:
        raise ValueError("Evaluation cases must be unique and include both classes.")
    if not np.isfinite(frame["probability"]).all():
        raise ValueError("Non-finite model prediction.")
    return frame


def atomic_save(value, path: Path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def source_hashes() -> dict[str, str]:
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    paths = [DEFAULT_MANIFEST_PATH, DEFAULT_OUTPUT_PATH, Path(__file__)]
    for row in manifest.itertuples(index=False):
        session = row.session_file.replace("_future_labels.csv", ".csv")
        paths.extend([
            SESSION_DIR / session,
            PROJECT_ROOT / "data" / "processed" / "cleaned_states" / session,
            PROJECT_ROOT / row.label_file,
        ])
    paths.extend([
        PROJECT_ROOT / "data" / "processed" / "tft_onset_history" / f"{split}.csv"
        for split in ("validation", "test")
    ])
    paths.extend([
        PROJECT_ROOT / "data" / "processed" / "future_predictions" / f"logreg_{split}_predictions.csv"
        for split in ("validation", "test")
    ])
    paths.extend([
        PROJECT_ROOT / "data" / "processed" / "week10_comparison" / "gnn_validation_predictions.csv",
        PROJECT_ROOT / "data" / "processed" / "graphsage_tuning" / "test_predictions.csv",
    ])
    return {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in paths}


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
    scaler_checkpoint = torch.load(SCALER_SOURCE, map_location="cpu", weights_only=True)
    scaler = FeatureScaler()
    for name in ("node_mean", "node_std", "pair_mean", "pair_std"):
        setattr(scaler, name, scaler_checkpoint["scaler"][name])
    scaler_hash = sha256(SCALER_SOURCE)
    sources = source_hashes()
    if resume:
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["scaler_sha256"] != scaler_hash or state["source_sha256"] != sources:
            raise ValueError("Study source files changed since the saved run.")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print("Preparing training and validation histories...", flush=True)
    train = scale_graphs(make_dataset("train"), scaler)
    validation = scale_graphs(make_dataset("validation"), scaler)
    positive = sum(int(graph.edge_label.sum()) for graph in train)
    count = sum(graph.edge_label.numel() for graph in train)
    if not 0 < positive < count:
        raise ValueError("Training data must include both classes.")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((count - positive) / positive))
    model = HistoryGraphSAGE()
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
    start_epoch = len(history) + 1
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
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
    print("Preparing held-out test histories...", flush=True)
    test = scale_graphs(make_dataset("test"), scaler)
    test_frame = evaluate(model, test)
    validation_result = metrics("History GraphSAGE", validation_frame, threshold)
    test_result = metrics("History GraphSAGE", test_frame, threshold)
    result = {
        "seed": seed, "best_epoch": best_epoch, "epochs_completed": len(history),
        "train_pairs": count, "train_positives": positive,
        "method": "Current 15 NM graph plus GRU encoding of 30 past/current target-pair observations; no temporal graph edges.",
        "training_target": "60-second observed onset, current outside 5 NM and 1000 ft.",
        "threshold_policy": "Validation-only 5:1 cost threshold applied unchanged to test.",
        "limitations": "Single seed, previously examined test session, observation-gap caveats; TFT was trained on a different target.",
        "scaler_sha256": scaler_hash, "best_checkpoint_sha256": sha256(best_path), "source_sha256": sources,
        "validation": validation_result, "test": test_result,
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
