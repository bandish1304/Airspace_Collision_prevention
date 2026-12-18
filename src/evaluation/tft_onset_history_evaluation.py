"""Evaluate onset using TFT windows selected exclusively from input history."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer
from torch.utils.data import DataLoader

from src.evaluation.compare_models import metrics as ranking_metrics
from src.evaluation.future_label_splits import DEFAULT_LABEL_AUDIT_PATH, DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.threshold import fit_threshold
from src.evaluation.tft_onset_evaluation import LABEL_COLUMNS, select_onset_windows
from src.evaluation.week10_metrics import evaluate
from src.evaluation.week10_test_set import (
    PAIR_KEY, SCORING_BATCH_SIZE, TFT_CHECKPOINT, TFT_PREDICTIONS, WindowSetDataset,
    load_pair_observations, normalize_pair_ids, sha256,
)
from src.evaluation.week10_validation_scores import TFT_VALIDATION_PREDICTIONS
from src.features.model_inputs import feature_names
from src.features.sequences import DEFAULT_MAX_GAP_SECONDS, DEFAULT_WINDOW_FRAMES, WindowSet
from src.features.tft_final_train import TFTArrayCollator, build_template_from_checkpoint

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "eda" / "tft_onset_history"
PREDICTION_DIR = PROJECT_ROOT / "data" / "processed" / "tft_onset_history"
OLD_METADATA = PROJECT_ROOT / "experiments" / "eda" / "tft_onset_evaluation" / "metadata.json"


def build_input_windows(observations: pd.DataFrame, icao_by_code: np.ndarray, session: str):
    """Create windows using only observations at or before each end time."""
    names = feature_names()
    required = {*names, "snapshot_time", "icao24_a", "icao24_b", "collision_risk"}
    if not required.issubset(observations.columns) or observations.empty:
        raise ValueError("Pair observations are empty or missing required columns.")
    ordered = observations.assign(
        aircraft_a=np.minimum(observations["icao24_a"], observations["icao24_b"]),
        aircraft_b=np.maximum(observations["icao24_a"], observations["icao24_b"]),
    ).sort_values(["aircraft_a", "aircraft_b", "snapshot_time"]).reset_index(drop=True)
    if ordered.duplicated(["aircraft_a", "aircraft_b", "snapshot_time"]).any():
        raise ValueError("Pair observations contain duplicate pair/timestamp keys.")
    pair_id = ordered.groupby(["aircraft_a", "aircraft_b"], sort=False).ngroup().to_numpy()
    times = ordered["snapshot_time"].to_numpy(dtype=float)
    new_run = np.ones(len(ordered), dtype=bool)
    new_run[1:] = (pair_id[1:] != pair_id[:-1]) | (np.diff(times) > DEFAULT_MAX_GAP_SECONDS)
    run_id = np.cumsum(new_run) - 1
    run_start = np.flatnonzero(new_run)
    position = np.arange(len(ordered)) - run_start[run_id]
    ends = np.flatnonzero(position >= DEFAULT_WINDOW_FRAMES - 1)
    end_rows = ordered.iloc[ends]
    risk = end_rows["collision_risk"].to_numpy(dtype=np.int8)
    windows = WindowSet(
        features=ordered[names].to_numpy(dtype=np.float32), feature_names=names,
        window_frames=DEFAULT_WINDOW_FRAMES, ends=ends, y_future=np.zeros(len(ends), dtype=np.int8),
        y_now=risk, pair_id=pair_id[ends], end_time=times[ends], session=session,
    )
    metadata = pd.DataFrame({
        "snapshot_time": end_rows["snapshot_time"].to_numpy(dtype=np.int64),
        "icao24_a": icao_by_code[end_rows["aircraft_a"].to_numpy(dtype=np.int64)],
        "icao24_b": icao_by_code[end_rows["aircraft_b"].to_numpy(dtype=np.int64)],
        "tft_y_now": risk, "tft_y_future": np.zeros(len(ends), dtype=np.int8),
        "probability": np.zeros(len(ends), dtype=float),
        "window_index": np.arange(len(ends)),
    })
    return windows, metadata


def score_selected(windows: WindowSet, indices: np.ndarray) -> np.ndarray:
    if not len(indices):
        return np.empty(0, dtype=float)
    subset = windows.subset(indices)
    sample = np.arange(min(32, len(subset)))
    template = build_template_from_checkpoint(
        TFT_CHECKPOINT, torch.from_numpy(subset.gather(sample)),
        torch.zeros(len(sample), dtype=torch.float32), subset.feature_names,
    )
    loader = DataLoader(
        WindowSetDataset(subset), batch_size=SCORING_BATCH_SIZE, shuffle=False,
        num_workers=0, collate_fn=TFTArrayCollator(template),
    )
    model = TemporalFusionTransformer.load_from_checkpoint(
        TFT_CHECKPOINT, map_location="cpu", weights_only=False
    )
    model.eval()
    scores = []
    with torch.inference_mode():
        for batch, (x, _) in enumerate(loader, 1):
            scores.append(model.loss.to_prediction(model(x)["prediction"]).reshape(-1).cpu().numpy())
            if batch % 25 == 0:
                print(f"  scored {min(batch * SCORING_BATCH_SIZE, len(subset)):,} windows", flush=True)
    result = np.concatenate(scores)
    if len(result) != len(indices) or not np.isfinite(result).all():
        raise ValueError("TFT scores are incomplete or non-finite.")
    return result


def main():
    paths = [OUTPUT_DIR / "metrics.csv", OUTPUT_DIR / "metadata.json",
             PREDICTION_DIR / "validation.csv", PREDICTION_DIR / "test.csv"]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    prior = json.loads(OLD_METADATA.read_text(encoding="utf-8"))
    sources = {"checkpoint": TFT_CHECKPOINT, "validation_scores": TFT_VALIDATION_PREDICTIONS,
               "test_scores": TFT_PREDICTIONS, "manifest": DEFAULT_MANIFEST_PATH,
               "label_audit": DEFAULT_LABEL_AUDIT_PATH}
    for name, path in sources.items():
        if sha256(path) != prior["sha256"][name]:
            raise ValueError(f"Source differs from recorded onset evaluation: {path}")
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    frames, audits = {}, {}
    torch.set_num_threads(1)
    for split, score_path in (("validation", TFT_VALIDATION_PREDICTIONS), ("test", TFT_PREDICTIONS)):
        selected = manifest.loc[manifest["split"].eq(split)]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one {split} session.")
        row = selected.iloc[0]
        session = row["session_file"].replace("_future_labels.csv", ".csv")
        label_path = PROJECT_ROOT / row["label_file"]
        if sha256(label_path) != prior["sha256"][f"{split}_labels"]:
            raise ValueError(f"Onset labels changed for {split}.")
        print(f"Building {split} windows from input history only...", flush=True)
        observations, icao_by_code = load_pair_observations(session, split)
        windows, metadata = build_input_windows(observations, icao_by_code, session)
        labels = pd.read_csv(label_path, usecols=LABEL_COLUMNS, dtype={"icao24_a": str, "icao24_b": str})
        eligible, audit = select_onset_windows(metadata, labels)
        eligible = eligible.drop(columns=["probability", "tft_y_future"])
        saved = normalize_pair_ids(pd.read_csv(score_path, dtype={"icao24_a": str, "icao24_b": str}))
        original_match = metadata[PAIR_KEY].merge(saved[PAIR_KEY], on=PAIR_KEY, how="right", indicator=True, validate="one_to_one")
        if original_match["_merge"].ne("both").any():
            raise ValueError("Saved scores include windows missing from rebuilt input histories.")
        joined = eligible.merge(saved[[*PAIR_KEY, "probability"]], on=PAIR_KEY, how="left", validate="one_to_one")
        reused = joined["probability"].notna().to_numpy()
        if not reused.any():
            raise ValueError("No matching saved TFT scores available for verification.")
        check_rows = np.flatnonzero(reused)[np.linspace(0, reused.sum() - 1, min(100, reused.sum()), dtype=int)]
        checked = score_selected(windows, joined.iloc[check_rows]["window_index"].to_numpy(dtype=int))
        max_error = float(np.max(np.abs(checked - joined.iloc[check_rows]["probability"].to_numpy())))
        if max_error > 1e-5:
            raise ValueError(f"Rebuilt TFT inputs disagree with saved scores: max error {max_error}.")
        missing = np.flatnonzero(~reused)
        print(f"{split}: scoring {len(missing):,} newly eligible windows; reusing {int(reused.sum()):,}.", flush=True)
        joined.loc[~reused, "probability"] = score_selected(
            windows, joined.iloc[missing]["window_index"].to_numpy(dtype=int)
        )
        if joined["probability"].isna().any():
            raise ValueError("Some eligible windows lack TFT scores.")
        audit.pop("tft_original_target_disagreements")
        audit["history_windows"] = audit.pop("saved_tft_windows")
        audit.update(reused_scores=int(reused.sum()), newly_scored=len(missing),
                     spot_checked=len(check_rows), max_score_error=max_error)
        audits[split] = audit
        frames[split] = joined.drop(columns="window_index")

    threshold = fit_threshold(frames["validation"]["future_conflict"].to_numpy(dtype=int),
                              frames["validation"]["probability"].to_numpy(dtype=float))
    rows = []
    for split, frame in frames.items():
        for rule, cutoff in (("validation_5to1_cost", threshold), ("fixed_0.5", 0.5)):
            row = evaluate("onset_input_history", "TFT (Week 9 checkpoint)", rule,
                           frame["future_conflict"].to_numpy(dtype=int),
                           frame["probability"].to_numpy(dtype=float), cutoff)
            ranks = ranking_metrics("TFT", frame, cutoff)
            row.update(split=split, recall_at_5=ranks["recall_at_5"], recall_at_10=ranks["recall_at_10"])
            rows.append(row)
    report = {
        "target": prior["target"], "label_policy": prior["label_policy"],
        "positive_tracking_gap_caveat": prior["positive_tracking_gap_caveat"],
        "window_selection": "30 past/current observations with at most 30 seconds between observations; no future observation count required.",
        "training_target": prior["training_target"], "candidate_radius_nm": 50,
        "validation_threshold": threshold, "audits": audits, "sha256": prior["sha256"],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        frame.to_csv(PREDICTION_DIR / f"{split}.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    (OUTPUT_DIR / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(json.dumps(audits, indent=2), flush=True)


if __name__ == "__main__":
    main()
