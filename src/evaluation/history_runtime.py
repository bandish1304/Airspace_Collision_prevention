"""Time saved models from raw session observations to shared-case scores."""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from src.evaluation.compare_models import metrics
from src.evaluation.controlled_runtime import (
    DATA_DIR, LOGREG_PATH, load_models, select_graph_pairs, shared_predictions,
    timed_scores,
)
from src.evaluation.future_label_splits import DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.tft_onset_history_evaluation import build_input_windows
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_test_set import (
    PAIR_KEY, TFT_CHECKPOINT, load_pair_observations, normalize_pair_ids, sha256,
)
from src.features.build_pipeline import build_pair_features
from src.features.model_inputs import MODEL_FEATURES, prepare_model_inputs
from src.features.sequence_splits import SESSION_DIR
from src.gnn.data import FeatureScaler, sparse_snapshot_to_graph
from src.gnn.temporal_history_study import (
    SCALER_SOURCE, HistoryGraphSAGE, scale_graphs,
)

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "eda" / "history_runtime"
HISTORY_CHECKPOINT = DATA_DIR / "graphsage_temporal_history" / "seed42_best.pt"
HISTORY_REPORT = PROJECT_ROOT / "experiments" / "eda" / "graphsage_temporal_history" / "seed42_metrics.json"
MODELS = ("Logistic regression", "History GraphSAGE", "TFT")


def build_observations(groups, times, code_by_icao):
    """Rebuild the existing model-ready pair observations from raw snapshots."""
    columns = ["snapshot_time", "icao24_a", "icao24_b", *MODEL_FEATURES, "collision_risk"]
    chunks = []
    for timestamp in times:
        pairs = prepare_model_inputs(build_pair_features(groups.get_group(timestamp)))
        if pairs.empty:
            continue
        pairs["icao24_a"] = pairs["icao24_a"].str.lower().map(code_by_icao)
        pairs["icao24_b"] = pairs["icao24_b"].str.lower().map(code_by_icao)
        chunks.append(pairs[columns].copy())
    if not chunks:
        raise ValueError("No usable pair observations.")
    observations = pd.concat(chunks, ignore_index=True)
    if observations[["icao24_a", "icao24_b"]].isna().any().any():
        raise ValueError("Pair observations contain unknown aircraft IDs.")
    observations[["icao24_a", "icao24_b"]] = observations[["icao24_a", "icao24_b"]].astype(np.int32)
    observations["snapshot_time"] = observations["snapshot_time"].astype(np.int64)
    observations["collision_risk"] = observations["collision_risk"].astype(np.int8)
    return observations


def select_windows(shared, metadata):
    """Align the predefined evaluation keys to histories without using future labels."""
    aligned = shared.merge(
        normalize_pair_ids(metadata)[PAIR_KEY + ["window_index"]],
        on=PAIR_KEY, how="left", validate="one_to_one",
    )
    if aligned["window_index"].isna().any():
        raise ValueError("A shared case has no rebuilt input history.")
    return aligned


def select_current_pairs(shared, observations, icao_by_code):
    pairs = observations.copy()
    pairs["icao24_a"] = icao_by_code[pairs["icao24_a"].to_numpy(dtype=int)]
    pairs["icao24_b"] = icao_by_code[pairs["icao24_b"].to_numpy(dtype=int)]
    pairs = normalize_pair_ids(pairs)
    aligned = shared.merge(pairs[PAIR_KEY + MODEL_FEATURES], on=PAIR_KEY, how="left", validate="one_to_one")
    if aligned[MODEL_FEATURES].isna().any().any():
        raise ValueError("A shared case has no rebuilt current pair features.")
    return aligned


def load_history_model():
    checkpoint = torch.load(HISTORY_CHECKPOINT, map_location="cpu", weights_only=True)
    scaler_checkpoint = torch.load(SCALER_SOURCE, map_location="cpu", weights_only=True)
    if checkpoint["scaler_sha256"] != sha256(SCALER_SOURCE):
        raise ValueError("History checkpoint scaler does not match the saved scaler.")
    scaler = FeatureScaler()
    for name in ("node_mean", "node_std", "pair_mean", "pair_std"):
        setattr(scaler, name, scaler_checkpoint["scaler"][name])
    model = HistoryGraphSAGE()
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, scaler


def prepare_inputs(name, shared, groups, all_times, icao_by_code, code_by_icao, session):
    times = sorted(shared["snapshot_time"].unique()) if name == "Logistic regression" else all_times
    observations = build_observations(groups, times, code_by_icao)
    if name == "Logistic regression":
        return select_current_pairs(shared, observations, icao_by_code), None
    windows, metadata = build_input_windows(observations, icao_by_code, session)
    return select_windows(shared, metadata), windows


def score_pipeline(name, frame, windows, groups, models, history_model, history_scaler):
    scores = []
    for timestamp, cases in frame.groupby("snapshot_time", sort=True):
        if name == "Logistic regression":
            values = cases[MODEL_FEATURES]
            result = models[0].predict_proba(values)[:, 1]
        elif name == "History GraphSAGE":
            graph = select_graph_pairs(sparse_snapshot_to_graph(groups.get_group(timestamp)), cases)
            graph.pair_history = torch.from_numpy(windows.gather(cases["window_index"].to_numpy(dtype=int)))
            graph = scale_graphs([graph], history_scaler)[0]
            with torch.inference_mode():
                result = torch.sigmoid(history_model(graph)).numpy()
        elif name == "TFT":
            result, _ = timed_scores("TFT", cases, None, windows, models)
        else:
            raise ValueError(f"Unknown model: {name}")
        if len(result) != len(cases) or not np.isfinite(result).all():
            raise ValueError(f"Incomplete or invalid {name} scores.")
        scores.append(result)
    return np.concatenate(scores)


def run(run_number):
    if run_number < 1:
        raise ValueError("Run number must be positive.")
    output = OUTPUT_DIR / f"run_{run_number}.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        validation = shared_predictions("validation")
        shared = shared_predictions("test").sort_values(PAIR_KEY).reset_index(drop=True)
        manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
        test = manifest.loc[manifest["split"].eq("test")]
        if len(test) != 1:
            raise ValueError("Expected exactly one test session.")
        session = test.iloc[0]["session_file"].replace("_future_labels.csv", ".csv")
        states = pd.read_csv(SESSION_DIR / session)
        states["icao24"] = states["icao24"].str.lower()
        icao_by_code = np.array(sorted(states["icao24"].dropna().unique()))
        code_by_icao = {icao: code for code, icao in enumerate(icao_by_code)}
        groups = states.groupby("snapshot_time", sort=True)
        all_times = sorted(timestamp for timestamp in groups.groups if timestamp <= shared["snapshot_time"].max())
        if not set(shared["snapshot_time"]).issubset(groups.groups):
            raise ValueError("A shared evaluation snapshot is absent from raw data.")

        print("Preparing untimed model setup and warmup...", flush=True)
        warm_observations, warm_codes = load_pair_observations(session, "test")
        warm_windows, warm_metadata = build_input_windows(warm_observations, warm_codes, session)
        warm_frame = select_windows(shared, warm_metadata)
        models = load_models(warm_windows)
        history_model, history_scaler = load_history_model()
        first = warm_frame.loc[warm_frame["snapshot_time"].eq(warm_frame["snapshot_time"].iloc[0])]
        first_graph = select_graph_pairs(sparse_snapshot_to_graph(groups.get_group(first["snapshot_time"].iloc[0])), first)
        timed_scores("Logistic regression", first, first_graph, warm_windows, models)
        timed_scores("TFT", first, first_graph, warm_windows, models)
        score_pipeline("History GraphSAGE", first, warm_windows, groups, models, history_model, history_scaler)
        del warm_observations, warm_windows, warm_metadata, warm_frame, first, first_graph

        reference = json.loads(HISTORY_REPORT.read_text(encoding="utf-8"))
        thresholds = {
            "Logistic regression": fit_threshold(validation["future_conflict"].to_numpy(dtype=int), validation["logreg_probability"].to_numpy()),
            "History GraphSAGE": reference["test"]["threshold"],
            "TFT": fit_threshold(validation["future_conflict"].to_numpy(dtype=int), validation["tft_probability"].to_numpy()),
        }
        order = MODELS[(run_number - 1) % len(MODELS):] + MODELS[:(run_number - 1) % len(MODELS)]
        rows = []
        for name in order:
            print(f"Timing {name}...", flush=True)
            start = time.perf_counter()
            frame, windows = prepare_inputs(name, shared, groups, all_times, icao_by_code, code_by_icao, session)
            preparation = time.perf_counter() - start
            start = time.perf_counter()
            probabilities = score_pipeline(name, frame, windows, groups, models, history_model, history_scaler)
            scoring = time.perf_counter() - start
            ordered = frame.sort_values(PAIR_KEY).reset_index(drop=True)
            prediction = ordered[PAIR_KEY + ["future_conflict"]].assign(probability=probabilities)
            result = metrics(name, prediction, thresholds[name])
            if name == "History GraphSAGE":
                if abs(result["average_precision"] - reference["test"]["average_precision"]) > 1e-5:
                    raise ValueError("History GraphSAGE test AP does not reproduce the saved report.")
            else:
                column = "logreg_probability" if name == "Logistic regression" else "tft_probability"
                error = float(np.max(np.abs(probabilities - ordered[column].to_numpy())))
                if error > 1e-5:
                    raise ValueError(f"{name} scores differ from saved predictions: {error:g}.")
                result["max_saved_score_error"] = error
            result.update(preparation_seconds=preparation, scoring_seconds=scoring,
                          total_seconds=preparation + scoring)
            rows.append(result)
            print(f"{name}: {preparation + scoring:.2f} seconds.", flush=True)
            del frame, windows

        report = {
            "run": run_number,
            "scope": "Offline raw in-memory session observations to scores on predefined shared test keys. Includes pair construction, cleaning, preprocessing, history building for history models, graph construction for GraphSAGE, and model inference. Excludes file I/O, model loading, ground-truth/key selection, threshold fitting and initial warmup.",
            "population": "Retrospective intersection of 15 NM candidates and 30-observation eligible onset cases; not an operational candidate-discovery benchmark.",
            "history_scope": "History models rebuild all pair observations up to and including the last test snapshot over the full session; logistic regression builds current pair observations only on the 134 scoring snapshots.",
            "limitations": "One previously examined test session. TFT was trained on a different target; observation gaps limit onset certainty. TFT scalers loaded across scikit-learn versions, an unsupported operation.",
            "session": session, "test_cases": len(shared), "test_positives": int(shared["future_conflict"].sum()),
            "scoring_snapshots": int(shared["snapshot_time"].nunique()), "history_input_snapshots": len(all_times),
            "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                         "torch_threads": torch.get_num_threads(), "threadpools": threadpool_info()},
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__},
            "checkpoints": {"logistic": sha256(LOGREG_PATH), "history_graphsage": sha256(HISTORY_CHECKPOINT),
                            "tft": sha256(TFT_CHECKPOINT)},
            "results": rows,
        }
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, required=True)
    run(parser.parse_args().run)


if __name__ == "__main__":
    main()
