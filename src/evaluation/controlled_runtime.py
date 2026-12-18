"""Compare saved models on identical 60-second onset cases, one run at a time."""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from pytorch_forecasting import TemporalFusionTransformer
from sklearn.exceptions import InconsistentVersionWarning
from threadpoolctl import threadpool_info, threadpool_limits

from src.evaluation.compare_models import metrics
from src.evaluation.future_label_splits import DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.tft_onset_history_evaluation import build_input_windows
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_test_set import (
    PAIR_KEY, SCORING_BATCH_SIZE, TFT_CHECKPOINT, load_pair_observations,
    normalize_pair_ids, sha256,
)
from src.evaluation.week10_validation_scores import GNN_VALIDATION_PREDICTIONS
from src.features.model_inputs import MODEL_FEATURES
from src.features.tft_final_train import TFTArrayCollator, build_template_from_checkpoint
from src.gnn.data import FeatureScaler, NODE_FEATURES, sparse_snapshot_to_graph
from src.gnn.future_tuning import MODEL_PATH, TEST_PREDICTIONS_PATH
from src.gnn.model import GraphSAGEEdgeClassifier

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "eda" / "controlled_runtime"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
LOGREG_PATH = PROJECT_ROOT / "models" / "future_logistic_regression.joblib"
MODELS = ("Logistic regression", "GraphSAGE", "TFT")


class NamedTFTTransforms:
    """Preserve fitted scaler feature names when the collator transforms arrays."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def transform_values(self, name, values):
        transformer = self.dataset.get_transformer(name)
        fitted_names = getattr(transformer, "feature_names_in_", None)
        if fitted_names is not None:
            if list(fitted_names) != [name]:
                raise ValueError(f"TFT scaler schema mismatch for {name}.")
            values = pd.Series(np.asarray(values).reshape(-1), name=name)
        return self.dataset.transform_values(name, values)


def shared_predictions(split: str) -> pd.DataFrame:
    """Intersect model prediction keys and enforce agreement on onset labels."""
    gnn_path = GNN_VALIDATION_PREDICTIONS if split == "validation" else TEST_PREDICTIONS_PATH
    sources = (
        ("tft", DATA_DIR / "tft_onset_history" / f"{split}.csv"),
        ("gnn", gnn_path),
        ("logreg", DATA_DIR / "future_predictions" / f"logreg_{split}_predictions.csv"),
    )
    frames = []
    for name, path in sources:
        frame = normalize_pair_ids(pd.read_csv(path, dtype={"icao24_a": str, "icao24_b": str}))
        cols = [*PAIR_KEY, "future_conflict", "probability"]
        if frame[cols].isna().any().any():
            raise ValueError(f"Missing prediction keys, labels or scores in {path}.")
        frame = frame[cols].rename(columns={
            "future_conflict": f"{name}_label", "probability": f"{name}_probability",
        })
        frames.append(frame)
    shared = frames[0]
    for frame in frames[1:]:
        shared = shared.merge(frame, on=PAIR_KEY, how="inner", validate="one_to_one")
    if shared.empty or not shared["tft_label"].isin([0, 1]).all():
        raise ValueError(f"No valid shared {split} cases.")
    if not (shared["tft_label"].eq(shared["gnn_label"]) & shared["tft_label"].eq(shared["logreg_label"])).all():
        raise ValueError(f"Model labels disagree on shared {split} cases.")
    for name, _ in sources:
        scores = shared[f"{name}_probability"].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError(f"Invalid {name} probability on {split}.")
    return shared.rename(columns={"tft_label": "future_conflict"}).sort_values(PAIR_KEY).reset_index(drop=True)


def select_graph_pairs(graph, frame: pd.DataFrame):
    """Select prediction edges without removing other message-passing edges."""
    pairs = pd.DataFrame(graph.pair_ids, columns=["icao24_a", "icao24_b"])
    pairs["snapshot_time"] = graph.snapshot_time
    pairs["edge_position"] = np.arange(len(pairs))
    pairs = normalize_pair_ids(pairs)
    matched = frame[PAIR_KEY].merge(pairs, on=PAIR_KEY, how="left", validate="one_to_one")
    if matched["edge_position"].isna().any():
        raise ValueError(f"Shared cases absent from graph at {graph.snapshot_time}.")
    idx = torch.tensor(matched["edge_position"].to_numpy(dtype=np.int64))
    graph.edge_label_index = graph.edge_label_index[:, idx]
    graph.pair_attr = graph.pair_attr[idx]
    return graph


def load_models(windows):
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        logistic = joblib.load(LOGREG_PATH)
    if list(logistic.feature_names_in_) != MODEL_FEATURES:
        raise ValueError("Logistic regression feature schema differs from benchmark.")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    if checkpoint["node_features"] != NODE_FEATURES or checkpoint["pair_features"] != MODEL_FEATURES:
        raise ValueError("GraphSAGE feature schema differs from benchmark.")
    config = checkpoint["config"]
    graph_model = GraphSAGEEdgeClassifier(
        node_features=len(NODE_FEATURES), pair_features=len(MODEL_FEATURES),
        hidden_channels=config["hidden_channels"], num_layers=config["num_layers"],
        dropout=config["dropout"], aggr=config["aggr"],
    )
    graph_model.load_state_dict(checkpoint["model_state_dict"])
    graph_model.eval()
    scaler = FeatureScaler()
    for name, value in checkpoint["scaler"].items():
        setattr(scaler, name, value)
    sample = torch.from_numpy(windows.gather(np.arange(min(32, len(windows)))))
    template = build_template_from_checkpoint(
        TFT_CHECKPOINT, sample, torch.zeros(len(sample)), windows.feature_names,
    )
    tft = TemporalFusionTransformer.load_from_checkpoint(
        TFT_CHECKPOINT, map_location="cpu", weights_only=False,
    )
    tft.eval()
    return logistic, graph_model, scaler, tft, TFTArrayCollator(NamedTFTTransforms(template))


def timed_scores(name, frame, graph, windows, models):
    logistic, graph_model, scaler, tft, collator = models
    start = time.perf_counter()
    if name == "Logistic regression":
        values = windows.features[windows.ends[frame["window_index"].to_numpy(dtype=int)]]
        result = logistic.predict_proba(pd.DataFrame(values, columns=MODEL_FEATURES))[:, 1]
    elif name == "GraphSAGE":
        scaled = scaler.transform([graph])[0]
        with torch.inference_mode():
            result = torch.sigmoid(graph_model(scaled)).numpy()
    elif name == "TFT":
        result_parts = []
        indices = frame["window_index"].to_numpy(dtype=int)
        with torch.inference_mode():
            for start_index in range(0, len(indices), SCORING_BATCH_SIZE):
                values = windows.gather(indices[start_index:start_index + SCORING_BATCH_SIZE])
                samples = [(torch.from_numpy(value), torch.tensor(0.0)) for value in values]
                x, _ = collator(samples)
                result_parts.append(tft.loss.to_prediction(tft(x)["prediction"]).reshape(-1).numpy())
        result = np.concatenate(result_parts)
    else:
        raise ValueError(f"Unknown model: {name}")
    elapsed = time.perf_counter() - start
    if len(result) != len(frame) or not np.isfinite(result).all():
        raise ValueError(f"Incomplete or invalid {name} scores.")
    return result, elapsed


def run(run_number: int) -> None:
    if run_number < 1:
        raise ValueError("Run number must be positive.")
    output = OUTPUT_DIR / f"run_{run_number}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        validation = shared_predictions("validation")
        test = shared_predictions("test")
        thresholds = {
            model: fit_threshold(validation["future_conflict"].to_numpy(dtype=int),
                                 validation[f"{column}_probability"].to_numpy(dtype=float))
            for model, column in zip(MODELS, ("logreg", "gnn", "tft"))
        }
        manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
        selected = manifest.loc[manifest["split"].eq("test")]
        if len(selected) != 1:
            raise ValueError("Expected one test session.")
        session = selected.iloc[0]["session_file"].replace("_future_labels.csv", ".csv")
        print("Rebuilding test histories from input observations...", flush=True)
        observations, codes = load_pair_observations(session, "test")
        windows, metadata = build_input_windows(observations, codes, session)
        metadata = normalize_pair_ids(metadata)
        test = test.merge(metadata[[*PAIR_KEY, "window_index"]], on=PAIR_KEY, how="left", validate="one_to_one")
        if test["window_index"].isna().any():
            raise ValueError("Some shared test cases lack input history.")
        del observations, metadata
        states = pd.read_csv(DATA_DIR / "cleaned_states" / session)
        state_groups = states.groupby("snapshot_time", sort=False)
        models = load_models(windows)
        timings = {name: 0.0 for name in MODELS}
        fresh = {name: [] for name in MODELS}
        ordered_frames = []
        aircraft_counts = []
        for number, (timestamp, frame) in enumerate(test.groupby("snapshot_time", sort=True), 1):
            if timestamp not in state_groups.groups:
                raise ValueError(f"Missing aircraft snapshot {timestamp}.")
            graph = select_graph_pairs(sparse_snapshot_to_graph(state_groups.get_group(timestamp)), frame)
            aircraft_counts.append(graph.num_nodes)
            if number == 1:
                for name in MODELS:
                    timed_scores(name, frame, graph, windows, models)
            # Rotate model order to reduce systematic order effects.
            order = MODELS[(number - 1) % len(MODELS):] + MODELS[:(number - 1) % len(MODELS)]
            for name in order:
                scores, seconds = timed_scores(name, frame, graph, windows, models)
                fresh[name].append(scores)
                timings[name] += seconds
            ordered_frames.append(frame)
            if number % 20 == 0:
                print(f"Scored {number} snapshots of {test['snapshot_time'].nunique()}.", flush=True)
        ordered = pd.concat(ordered_frames, ignore_index=True)
        rows = []
        for name, column in zip(MODELS, ("logreg", "gnn", "tft")):
            scores = np.concatenate(fresh[name])
            error = float(np.max(np.abs(scores - ordered[f"{column}_probability"].to_numpy())))
            if error > 1e-5:
                raise ValueError(f"{name} freshly computed scores differ from saved scores: {error:g}.")
            prediction = ordered[[*PAIR_KEY, "future_conflict"]].assign(probability=scores)
            row = metrics(name, prediction, thresholds[name])
            row.update(seconds=timings[name], ms_per_snapshot=1000 * timings[name] / len(aircraft_counts),
                       max_saved_score_error=error,
                       saved_threshold_decision_changes=int(np.count_nonzero(
                           (scores >= thresholds[name])
                           != (ordered[f"{column}_probability"].to_numpy() >= thresholds[name])
                       )))
            rows.append(row)
        result = {
            "run": run_number,
            "scope": "Per-snapshot scoring with model-specific scaling/collation; excludes disk I/O, model loading, raw feature/history/graph construction, and threshold selection.",
            "target": "Observed entry within 60 s; outside 5 NM and 1000 ft at input end. Observation gaps limit certainty of exact onset.",
            "population": "Intersection of 15 NM GraphSAGE candidates and TFT 30-observation history-only eligible onset cases.",
            "training_caveat": "TFT was trained on the next six observations, not the 60-second onset label. Other models were trained on 60-second onset.",
            "validation_cases": len(validation), "validation_positives": int(validation["future_conflict"].sum()),
            "test_cases": len(ordered), "test_positives": int(ordered["future_conflict"].sum()),
            "test_snapshots": len(aircraft_counts), "aircraft_per_snapshot_min": min(aircraft_counts),
            "aircraft_per_snapshot_mean": float(np.mean(aircraft_counts)),
            "aircraft_per_snapshot_max": max(aircraft_counts), "test_session": session,
            "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                         "torch_threads": torch.get_num_threads(), "threadpools": threadpool_info()},
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__},
            "version_caveat": "The TFT checkpoint includes scikit-learn 1.6.1 scalers loaded with 1.9.1; fresh scores were checked against saved predictions. Cross-version loading is not officially supported.",
            "tft_collation": "Fitted scaler feature names are preserved when constructing model inputs, preventing repeated feature-name warnings.",
            "tft_batch_size_max": SCORING_BATCH_SIZE, "warmup": "First snapshot scored once per model, excluded from timing.",
            "score_reference_max_absolute_error_limit": 1e-5,
            "model_sha256": {name: sha256(path) for name, path in
                             (("logreg", LOGREG_PATH), ("graphsage", MODEL_PATH), ("tft", TFT_CHECKPOINT))},
            "results": rows,
        }
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        print(f"Saved {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True, help="Unique run number; existing output is never overwritten.")
    args = parser.parse_args()
    run(args.run)


if __name__ == "__main__":
    main()
