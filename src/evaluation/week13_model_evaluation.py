"""Evaluate saved Week 10 GNN and TFT predictions on the Week 13 windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.splits import DEFAULT_OUTPUT_PATH, load_split
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_metrics import METRICS_PATH, METRIC_COLUMNS, THRESHOLDS_PATH, evaluate
from src.evaluation.week10_test_set import (
    ALIGNED_PREDICTIONS,
    GNN_PREDICTIONS,
    PROJECT_ROOT,
    TFT_CHECKPOINT,
    TFT_PREDICTIONS,
    align_predictions,
    sha256,
)
from src.evaluation.week10_validation_scores import (
    ALIGNED_VALIDATION_PREDICTIONS,
    GNN_MODEL,
    GNN_VALIDATION_PREDICTIONS,
    TFT_VALIDATION_PREDICTIONS,
)
from src.evaluation.week13_windows import DEFAULT_WINDOWS_PATH, build_drift_windows
from src.features.sequence_splits import SESSION_DIR

RESULT_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_model_evaluation.csv"
METADATA_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_model_evaluation_metadata.json"
ALIGNMENT_PATH = PROJECT_ROOT / "experiments" / "eda" / "week10_test_alignment.json"
MODEL_COLUMNS = {"GraphSAGE (tuned)": "gnn_probability", "TFT (tuned)": "tft_probability"}


def validate_predictions(frame: pd.DataFrame, label_columns: list[str]) -> None:
    required = {"snapshot_time", "icao24_a", "icao24_b", "probability", *label_columns}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Predictions are missing columns: {sorted(missing)}.")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Predictions contain no rows or missing values.")
    scores = frame["probability"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Predicted probabilities must be finite values between 0 and 1.")
    for column in label_columns:
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain binary labels.")


def evaluate_window(
    aligned: pd.DataFrame, window_id: str, split: str, thresholds: dict[str, float]
) -> list[dict[str, object]]:
    if aligned.empty or set(aligned["future_conflict"].unique()) != {0, 1}:
        raise ValueError(f"{window_id} must have both shared target classes.")
    rows = []
    for model, column in MODEL_COLUMNS.items():
        result = evaluate(
            "shared",
            model,
            "validation_5to1_cost",
            aligned["future_conflict"].to_numpy(dtype=int),
            aligned[column].to_numpy(dtype=float),
            thresholds[model],
        )
        result.update(
            {
                "window_id": window_id,
                "split": split,
                "snapshots": int(aligned["snapshot_time"].nunique()),
            }
        )
        rows.append(result)
    return rows


def load_aligned_window(window: pd.Series, paths: tuple[Path, Path, Path]) -> tuple[pd.DataFrame, dict]:
    gnn, tft, saved_aligned = (pd.read_csv(path) for path in paths)
    validate_predictions(gnn, ["future_conflict"])
    validate_predictions(tft, ["tft_y_future", "tft_y_now"])
    frame_times = pd.read_csv(SESSION_DIR / window["session_file"], usecols=["snapshot_time"])
    times = frame_times["snapshot_time"].drop_duplicates()
    if not load_split(times, DEFAULT_OUTPUT_PATH).eq(window["split"]).all():
        raise ValueError(f"{window['session_file']} does not match the saved split.")
    for name, predictions in [("GNN", gnn), ("TFT", tft)]:
        if not predictions["snapshot_time"].isin(times).all():
            raise ValueError(f"{name} predictions contain timestamps outside {window['session_file']}.")

    aligned, summary = align_predictions(gnn, tft)
    try:
        pd.testing.assert_frame_equal(
            aligned, saved_aligned, check_dtype=False, rtol=1e-12, atol=1e-14
        )
    except AssertionError as error:
        raise ValueError(f"Saved {window['split']} aligned predictions do not match source scores.") from error
    return aligned, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULT_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    args = parser.parse_args()
    if args.output == args.metadata:
        parser.error("--output and --metadata must be different files")
    for path in (args.output, args.metadata):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    windows = pd.read_csv(DEFAULT_WINDOWS_PATH)
    try:
        pd.testing.assert_frame_equal(windows, build_drift_windows())
    except AssertionError as error:
        raise ValueError("Saved Week 13 windows do not match the current split and sessions.") from error
    heldout = windows.loc[windows["split"].isin(["validation", "test"])]
    if heldout["split"].tolist() != ["validation", "test"]:
        raise ValueError("Expected one validation window followed by one test window.")

    alignment = json.loads(ALIGNMENT_PATH.read_text(encoding="utf-8"))
    if sha256(TFT_CHECKPOINT) != alignment["tft_checkpoint_sha256"]:
        raise ValueError("TFT checkpoint no longer matches the recorded Week 10 checkpoint.")
    if sha256(GNN_PREDICTIONS) != alignment["gnn_predictions_sha256"]:
        raise ValueError("GNN test predictions no longer match the recorded Week 10 scores.")
    thresholds_data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    thresholds = {
        model: float(thresholds_data[f"shared:{model}"]["threshold"])
        for model in MODEL_COLUMNS
    }
    files = {
        "validation": (GNN_VALIDATION_PREDICTIONS, TFT_VALIDATION_PREDICTIONS,
                       ALIGNED_VALIDATION_PREDICTIONS),
        "test": (GNN_PREDICTIONS, TFT_PREDICTIONS, ALIGNED_PREDICTIONS),
    }
    rows, summaries = [], {}
    for _, window in heldout.iterrows():
        split = window["split"]
        aligned, summary = load_aligned_window(window, files[split])
        if split == "validation":
            for model, column in MODEL_COLUMNS.items():
                actual = fit_threshold(
                    aligned["future_conflict"].to_numpy(dtype=int),
                    aligned[column].to_numpy(dtype=float),
                )
                if not np.isclose(actual, thresholds[model], rtol=0, atol=1e-12):
                    raise ValueError(f"Saved threshold for {model} does not match validation scores.")
        rows.extend(evaluate_window(aligned, window["window_id"], split, thresholds))
        summaries[split] = summary

    results = pd.DataFrame(rows)
    previous = pd.read_csv(METRICS_PATH)
    previous = previous.loc[
        previous["evaluation_set"].eq("shared")
        & previous["threshold_rule"].eq("validation_5to1_cost")
    ].set_index("model")
    for row in results.loc[results["split"].eq("test")].itertuples(index=False):
        for column in METRIC_COLUMNS:
            if not np.isclose(getattr(row, column), previous.loc[row.model, column], rtol=1e-9, atol=1e-12):
                raise ValueError(f"Test {column} differs from the saved Week 10 metrics for {row.model}.")

    sources = [GNN_MODEL, TFT_CHECKPOINT, THRESHOLDS_PATH, ALIGNMENT_PATH, METRICS_PATH]
    sources.extend(path for group in files.values() for path in group)
    metadata = {
        "source": "Existing Week 10 predictions; no model training or full rescoring",
        "shared_target": "future_conflict",
        "threshold_rule": "5:1 cost selected on aligned validation predictions",
        "thresholds": thresholds,
        "windows": summaries,
        "sha256": {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in sources},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    args.metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(results.to_string(index=False))
    print(f"Saved metrics: {args.output}")
    print(f"Saved provenance and alignment: {args.metadata}")


if __name__ == "__main__":
    main()
