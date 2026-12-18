"""Extract per-time-step variable selection scores from the Week 11 full TFT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer
from torch import Tensor
from torch.utils.data import DataLoader

from src.evaluation.week10_test_set import PROJECT_ROOT, build_session_windows
from src.features.sequences import WindowSet
from src.features.tft_final_train import (
    TFTArrayCollator,
    TFTArrayDataset,
    build_template_from_checkpoint,
)
from src.features.tft_smoke import sample_indices
from src.interpretability.week12_attention import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    MAX_SAMPLES,
    SEED,
    VALIDATION_SESSION,
    checkpoint_sha256,
    validate_checkpoint,
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "week12_interpretability"
    / "validation_variable_selection.csv"
)


def variable_selection_batch(
    model: TemporalFusionTransformer,
    batch: dict[str, Tensor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return encoder/decoder selection scores at each time step and probabilities."""
    output = model(batch)
    encoder = output["encoder_variables"].detach().cpu().numpy()
    decoder = output["decoder_variables"].detach().cpu().numpy()
    probabilities = (
        model.loss.to_prediction(output["prediction"]).reshape(-1).detach().cpu().numpy()
    )
    if encoder.ndim != 4 or encoder.shape[2] != 1:
        raise ValueError(
            "Expected encoder variable scores shaped (batch, time, 1, variables)."
        )
    if decoder.ndim != 4 or decoder.shape[2] != 1:
        raise ValueError(
            "Expected decoder variable scores shaped (batch, time, 1, variables)."
        )
    encoder = encoder[:, :, 0, :]
    decoder = decoder[:, :, 0, :]
    if encoder.shape[0] != len(probabilities) or decoder.shape[0] != len(probabilities):
        raise ValueError("Variable scores and probabilities must align by sample.")
    if encoder.shape[-1] != len(model.encoder_variables):
        raise ValueError("Encoder variable names do not match the score tensor.")
    if decoder.shape[-1] != len(model.decoder_variables):
        raise ValueError("Decoder variable names do not match the score tensor.")
    if not (
        np.isfinite(encoder).all()
        and np.isfinite(decoder).all()
        and np.isfinite(probabilities).all()
    ):
        raise ValueError("Variable scores and probabilities must be finite.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("TFT risk probabilities must be in [0, 1].")
    if not np.allclose(encoder.sum(axis=-1), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Encoder variable selection scores must sum to one per step.")
    if not np.allclose(decoder.sum(axis=-1), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Decoder variable selection scores must sum to one per step.")
    return encoder, decoder, probabilities


def _selection_scope_rows(
    weights: np.ndarray,
    variable_names: list[str],
    scope: str,
    frames_before_prediction: np.ndarray,
    metadata: pd.DataFrame,
    probabilities: np.ndarray,
    window_indices: np.ndarray,
) -> pd.DataFrame:
    batch_size, time_steps, variable_count = weights.shape
    if variable_count != len(variable_names):
        raise ValueError(f"{scope} variable names do not match the score tensor.")
    if len(metadata) != batch_size or len(probabilities) != batch_size:
        raise ValueError(f"{scope} data and metadata must align by sample.")
    if len(frames_before_prediction) != time_steps:
        raise ValueError(f"{scope} frame offsets must match its time dimension.")

    rows_per_window = time_steps * variable_count
    repeat_metadata = lambda column: np.repeat(
        metadata[column].to_numpy(), rows_per_window
    )
    return pd.DataFrame(
        {
            "window_index": np.repeat(window_indices, rows_per_window),
            "snapshot_time": repeat_metadata("snapshot_time"),
            "icao24_a": repeat_metadata("icao24_a"),
            "icao24_b": repeat_metadata("icao24_b"),
            "future_conflict": repeat_metadata("tft_y_future"),
            "already_risky": repeat_metadata("tft_y_now"),
            "model_probability": np.repeat(probabilities, rows_per_window),
            "scope": scope,
            "time_step": np.tile(
                np.repeat(np.arange(1, time_steps + 1, dtype=np.int16), variable_count),
                batch_size,
            ),
            "frames_before_prediction": np.tile(
                np.repeat(frames_before_prediction, variable_count), batch_size
            ),
            "variable": np.tile(variable_names, batch_size * time_steps),
            "selection_weight": weights.reshape(-1),
        }
    )


def variable_selection_rows(
    encoder_weights: np.ndarray,
    decoder_weights: np.ndarray,
    encoder_variables: list[str],
    decoder_variables: list[str],
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
    window_indices: np.ndarray,
) -> pd.DataFrame:
    """Map per-time-step variable scores to aircraft pairs and input variables."""
    required = {
        "snapshot_time",
        "icao24_a",
        "icao24_b",
        "tft_y_future",
        "tft_y_now",
    }
    if not required.issubset(metadata.columns):
        raise ValueError(f"Window metadata needs columns {sorted(required)}.")
    if (
        encoder_weights.ndim != 3
        or decoder_weights.ndim != 3
        or len(encoder_weights) != len(decoder_weights)
        or len(encoder_weights) != len(probabilities)
        or len(encoder_weights) != len(metadata)
        or len(encoder_weights) != len(window_indices)
    ):
        raise ValueError("Variable scores, probabilities, metadata, and indices must align.")
    if not encoder_weights.shape[1] or not decoder_weights.shape[1]:
        raise ValueError("Encoder and decoder scores must each contain a time step.")
    if not np.isfinite(encoder_weights).all() or not np.isfinite(decoder_weights).all():
        raise ValueError("Variable selection scores must be finite.")

    encoder_rows = _selection_scope_rows(
        encoder_weights,
        encoder_variables,
        "encoder",
        np.arange(encoder_weights.shape[1], 0, -1, dtype=np.int16),
        metadata,
        probabilities,
        window_indices,
    )
    decoder_rows = _selection_scope_rows(
        decoder_weights,
        decoder_variables,
        "decoder",
        np.zeros(decoder_weights.shape[1], dtype=np.int16),
        metadata,
        probabilities,
        window_indices,
    )
    return pd.concat([encoder_rows, decoder_rows], ignore_index=True)


def extract_variable_selection_scores(
    windows: WindowSet,
    metadata: pd.DataFrame,
    checkpoint_path: Path = CHECKPOINT_PATH,
    *,
    max_samples: int = MAX_SAMPLES,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Extract deterministic, class-stratified per-time-step selection scores."""
    if max_samples < 1 or batch_size < 1:
        raise ValueError("max_samples and batch_size must be at least one.")
    if not len(windows) or len(metadata) != len(windows):
        raise ValueError("Window data and metadata must be non-empty and aligned.")

    targets = windows.y_future.astype(np.int8)
    selected_indices = sample_indices(
        targets, max_samples, stratified=True, random_state=SEED
    )
    selected_windows = windows.gather(selected_indices)
    selected_targets = targets[selected_indices].astype(np.float32)
    template = build_template_from_checkpoint(
        checkpoint_path,
        torch.from_numpy(selected_windows),
        torch.from_numpy(selected_targets),
        windows.feature_names,
    )
    loader = DataLoader(
        TFTArrayDataset(
            torch.from_numpy(selected_windows),
            torch.from_numpy(selected_targets),
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TFTArrayCollator(template),
    )
    model = TemporalFusionTransformer.load_from_checkpoint(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    model.eval()
    encoder_variables = list(model.encoder_variables)
    decoder_variables = list(model.decoder_variables)

    frames = []
    offset = 0
    with torch.inference_mode():
        for batch, _ in loader:
            encoder, decoder, probabilities = variable_selection_batch(model, batch)
            batch_indices = selected_indices[offset : offset + len(encoder)]
            frames.append(
                variable_selection_rows(
                    encoder,
                    decoder,
                    encoder_variables,
                    decoder_variables,
                    probabilities,
                    metadata.iloc[batch_indices].reset_index(drop=True),
                    batch_indices,
                )
            )
            offset += len(encoder)

    if offset != len(selected_indices):
        raise RuntimeError(
            "Variable selection extraction did not process every selected window."
        )
    return pd.concat(frames, ignore_index=True)


def save_variable_selection(
    scores: pd.DataFrame,
    output_path: Path,
    training_config: dict[str, object],
    total_windows: int,
    max_samples: int,
) -> None:
    """Write per-time-step selection scores and checkpoint provenance."""
    metadata_path = output_path.with_suffix(".metadata.json")
    provenance = {
        "model_variant": "full_tft",
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": checkpoint_sha256(CHECKPOINT_PATH),
        "best_epoch": training_config["best_epoch"],
        "split": "validation",
        "session": VALIDATION_SESSION,
        "total_windows": total_windows,
        "sampled_windows": int(scores["window_index"].nunique()),
        "sample_selection": "deterministic stratified by future-conflict label",
        "sample_seed": SEED,
        "max_samples": max_samples,
        "score_source": "raw TFT encoder_variables and decoder_variables outputs",
        "scores_preserve_time_steps": True,
        "encoder_variables": scores.loc[
            scores["scope"].eq("encoder"), "variable"
        ].drop_duplicates().tolist(),
        "decoder_variables": scores.loc[
            scores["scope"].eq("decoder"), "variable"
        ].drop_duplicates().tolist(),
        "static_variables": [],
        "score_rows": len(scores),
        "interpretation_note": (
            "Variable selection scores describe model behavior and do not establish "
            "causation."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_temp = output_path.with_suffix(output_path.suffix + ".tmp")
    metadata_temp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    scores.to_csv(csv_temp, index=False)
    metadata_temp.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    csv_temp.replace(output_path)
    metadata_temp.replace(metadata_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=MAX_SAMPLES,
        help="Maximum validation windows to sample, stratified by future-risk label.",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    config = validate_checkpoint()
    print(f"Building validation windows from {VALIDATION_SESSION}...", flush=True)
    windows, metadata = build_session_windows(VALIDATION_SESSION, "validation")
    print(
        f"Extracting variable selection scores for up to {args.max_samples:,} of "
        f"{len(windows):,} validation windows...",
        flush=True,
    )
    scores = extract_variable_selection_scores(
        windows,
        metadata,
        CHECKPOINT_PATH,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
    )
    save_variable_selection(
        scores,
        args.output,
        config,
        total_windows=len(windows),
        max_samples=args.max_samples,
    )
    print(f"Saved {len(scores):,} variable selection rows to {args.output}")
    print(f"Saved checkpoint provenance to {args.output.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
