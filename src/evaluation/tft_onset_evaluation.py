"""Evaluate saved TFT window scores against observed 60-second onset labels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.compare_models import metrics as ranking_metrics
from src.evaluation.future_label_splits import DEFAULT_LABEL_AUDIT_PATH, DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.threshold import fit_threshold
from src.evaluation.week10_metrics import evaluate
from src.evaluation.week10_test_set import (
    PAIR_KEY, TFT_CHECKPOINT, TFT_PREDICTIONS, normalize_pair_ids, sha256,
)
from src.evaluation.week10_validation_scores import TFT_VALIDATION_PREDICTIONS
from src.evaluation.week13_model_evaluation import METADATA_PATH as PREVIOUS_METADATA

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "eda" / "tft_onset_evaluation"
PREDICTION_DIR = PROJECT_ROOT / "data" / "processed" / "tft_onset_evaluation"
LABEL_COLUMNS = [
    *PAIR_KEY, "lateral_distance_nm", "vertical_separation_m",
    "future_conflict", "future_conflict_status",
]
STATUSES = {
    "positive", "negative", "ongoing_excluded",
    "unknown_current_separation", "unknown_incomplete_followup",
}


def select_onset_windows(predictions: pd.DataFrame, labels: pd.DataFrame):
    """Align saved window scores to onset labels and audit exclusions."""
    required = {*PAIR_KEY, "tft_y_now", "tft_y_future", "probability"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"TFT predictions missing columns: {sorted(required - set(predictions.columns))}")
    if not set(LABEL_COLUMNS).issubset(labels.columns):
        raise ValueError(f"Onset labels missing columns: {sorted(set(LABEL_COLUMNS) - set(labels.columns))}")
    predictions = predictions.copy()
    labels = labels.copy()
    if predictions[list(required)].isna().any().any() or labels[PAIR_KEY].isna().any().any():
        raise ValueError("Prediction values and pair keys must not be missing.")
    if not predictions["tft_y_now"].isin([0, 1]).all() or not predictions["tft_y_future"].isin([0, 1]).all():
        raise ValueError("TFT window labels must be binary.")
    scores = predictions["probability"].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("TFT probabilities must be finite values between zero and one.")
    predictions = normalize_pair_ids(predictions)
    labels = normalize_pair_ids(labels)
    if not labels["future_conflict_status"].isin(STATUSES).all():
        raise ValueError("Unrecognized onset label status.")
    joined = predictions.merge(labels[LABEL_COLUMNS], on=PAIR_KEY, how="left", validate="one_to_one", indicator=True)
    if joined["_merge"].ne("both").any():
        raise ValueError(f"{int(joined['_merge'].ne('both').sum())} TFT windows have no matching onset label.")
    lateral = joined["lateral_distance_nm"].to_numpy(dtype=float)
    vertical = joined["vertical_separation_m"].to_numpy(dtype=float)
    known_current = np.isfinite(lateral) & np.isfinite(vertical)
    inside = (lateral <= 5.0) & (vertical <= 1000 * 0.3048)
    if (known_current & (inside != joined["tft_y_now"].to_numpy(dtype=bool))).any():
        raise ValueError("TFT current-risk labels disagree with current separation.")
    status = joined["future_conflict_status"]
    if (status.eq("unknown_current_separation") != ~known_current).any():
        raise ValueError("Current separation and onset label status disagree.")
    if (known_current & (status.eq("ongoing_excluded") != inside)).any():
        raise ValueError("Ongoing onset status disagrees with current separation.")
    known = status.isin(["positive", "negative"])
    if not joined.loc[known, "future_conflict"].isin([0, 1]).all():
        raise ValueError("Known onset labels must be binary.")
    if (joined.loc[known, "future_conflict"].astype(int).to_numpy()
            != status.loc[known].eq("positive").to_numpy(dtype=int)).any():
        raise ValueError("Onset label values disagree with status.")
    if joined.loc[~known, "future_conflict"].notna().any():
        raise ValueError("Excluded onset labels must not have a target.")
    selected = joined.loc[known & known_current & ~inside].drop(columns="_merge").copy()
    if selected.empty or set(selected["future_conflict"].unique()) != {0, 1}:
        raise ValueError("Eligible onset windows must contain both classes.")
    selected["future_conflict"] = selected["future_conflict"].astype(int)
    audit = {
        "saved_tft_windows": len(joined),
        "status_counts": {name: int(status.eq(name).sum()) for name in sorted(STATUSES)},
        "eligible_windows": len(selected),
        "eligible_positives": int(selected["future_conflict"].sum()),
        "eligible_negatives": int((selected["future_conflict"] == 0).sum()),
        "eligible_snapshots": int(selected["snapshot_time"].nunique()),
        "tft_original_target_disagreements": int(
            (selected["tft_y_future"] != selected["future_conflict"]).sum()
        ),
    }
    return selected, audit


def main():
    output_paths = [
        OUTPUT_DIR / "metrics.csv", OUTPUT_DIR / "metadata.json",
        PREDICTION_DIR / "validation_onset_predictions.csv",
        PREDICTION_DIR / "test_onset_predictions.csv",
    ]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    label_audit = pd.read_csv(DEFAULT_LABEL_AUDIT_PATH)
    previous = json.loads(PREVIOUS_METADATA.read_text(encoding="utf-8"))
    sources = {"checkpoint": TFT_CHECKPOINT, "validation_scores": TFT_VALIDATION_PREDICTIONS,
               "test_scores": TFT_PREDICTIONS}
    for path in sources.values():
        key = str(path.relative_to(PROJECT_ROOT))
        if sha256(path) != previous["sha256"][key]:
            raise ValueError(f"Saved source differs from recorded provenance: {path}")

    frames, audits, label_paths = {}, {}, {}
    for split, path in (("validation", TFT_VALIDATION_PREDICTIONS), ("test", TFT_PREDICTIONS)):
        selected = manifest.loc[manifest["split"].eq(split)]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one {split} session.")
        session_name = selected.iloc[0]["session_file"].replace("_future_labels.csv", ".csv")
        audit_row = label_audit.loc[label_audit["input_file"].eq(session_name)]
        if len(audit_row) != 1:
            raise ValueError(f"Expected exactly one label audit row for {session_name}.")
        for column, expected in {
            "forecast_horizon_seconds": 60, "max_tracking_gap_seconds": 30,
            "max_distance_nm": 50, "lateral_separation_nm": 5, "vertical_separation_ft": 1000,
        }.items():
            if float(audit_row.iloc[0][column]) != expected:
                raise ValueError(f"Unexpected {column} in label audit for {session_name}.")
        label_path = PROJECT_ROOT / selected.iloc[0]["label_file"]
        label_paths[split] = label_path
        print(f"Aligning {split} TFT windows with onset labels...", flush=True)
        predictions = pd.read_csv(path, dtype={"icao24_a": str, "icao24_b": str})
        labels = pd.read_csv(label_path, usecols=LABEL_COLUMNS, dtype={"icao24_a": str, "icao24_b": str})
        frames[split], audits[split] = select_onset_windows(predictions, labels)
    threshold = fit_threshold(
        frames["validation"]["future_conflict"].to_numpy(dtype=int),
        frames["validation"]["probability"].to_numpy(dtype=float),
    )
    rows = []
    for split, frame in frames.items():
        for rule, cutoff in (("validation_5to1_cost", threshold), ("fixed_0.5", 0.5)):
            row = evaluate(
                "onset_only", "TFT (Week 9 checkpoint)", rule,
                frame["future_conflict"].to_numpy(dtype=int),
                frame["probability"].to_numpy(dtype=float), cutoff,
            )
            ranks = ranking_metrics("TFT", frame, cutoff)
            row.update(split=split, recall_at_5=ranks["recall_at_5"], recall_at_10=ranks["recall_at_10"])
            rows.append(row)
    metadata = {
        "target": "First observed entry after window end and within 60 seconds; current pair outside 5 NM and 1000 ft region.",
        "label_policy": "Existing future_conflict labels: new position for observed positives; negatives require paired follow-up through horizon with no gap over 30 s.",
        "positive_tracking_gap_caveat": "The existing labeler accepts observed positives even if an earlier tracking gap occurred; exact continuous-time onset cannot be verified.",
        "window_selection": "Saved TFT predictions cover 30-observation windows with six subsequent pair observations and <=30 s gaps; future-observation eligibility may bias this evaluation.",
        "training_target": "Existing model trained on any proximity within the next six observations, not the new 60-second onset target; no retraining.",
        "candidate_radius_nm": 50,
        "threshold_rule": "5:1 missed-positive to false-positive cost selected on onset-only validation, applied unchanged to test.",
        "validation_threshold": threshold,
        "audits": audits,
        "sha256": {name: sha256(path) for name, path in {**sources, **{f"{split}_labels": path for split, path in label_paths.items()}, "manifest": DEFAULT_MANIFEST_PATH, "label_audit": DEFAULT_LABEL_AUDIT_PATH}.items()},
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        frame.to_csv(PREDICTION_DIR / f"{split}_onset_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps(audits, indent=2), flush=True)


if __name__ == "__main__":
    main()
