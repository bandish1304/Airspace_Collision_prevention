"""Extract validation-set temporal attention from the Week 11 full TFT."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer
from torch import Tensor
from torch.utils.data import DataLoader

from src.evaluation.week10_test_set import PROJECT_ROOT, build_session_windows
from src.features.sequence_splits import DEFAULT_SESSION_NAMES
from src.features.sequences import WindowSet
from src.features.tft_final_train import (
    TFTArrayCollator,
    TFTArrayDataset,
    build_template_from_checkpoint,
)
from src.features.tft_smoke import sample_indices

MODEL_DIR = PROJECT_ROOT / "models" / "week11_ablations" / "full_tft"
CHECKPOINT_PATH = MODEL_DIR / "full_tft_best.ckpt"
CONFIG_PATH = MODEL_DIR / "training_config.json"
VALIDATION_SESSION = DEFAULT_SESSION_NAMES[3]
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "week12_interpretability"
    / "validation_attention.csv"
)
MAX_SAMPLES = 2_000
BATCH_SIZE = 512
SEED = 42


def interpret_attention_batch(
    model: TemporalFusionTransformer,
    batch: dict[str, Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample mean-head encoder attention and risk probabilities."""
    output = model(batch)
    interpretation = model.interpret_output(output, reduction="none")
    attention = interpretation.get("attention")
    if attention is None:
        raise ValueError("TFT interpretation output does not contain attention.")

    attention_array = attention.detach().cpu().numpy()
    probabilities = (
        model.loss.to_prediction(output["prediction"]).reshape(-1).detach().cpu().numpy()
    )
    if attention_array.ndim != 2 or attention_array.shape[0] != len(probabilities):
        raise ValueError(
            "Expected one encoder attention vector and probability per sample."
        )
    if not np.isfinite(attention_array).all() or not np.isfinite(probabilities).all():
        raise ValueError("TFT attention and probabilities must be finite.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("TFT risk probabilities must be in [0, 1].")
    if not np.allclose(attention_array.sum(axis=1), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("TFT encoder attention weights must sum to one per sample.")
    return attention_array, probabilities


def attention_rows(
    attention: np.ndarray,
    probabilities: np.ndarray,
    metadata: pd.DataFrame,
    window_indices: np.ndarray,
) -> pd.DataFrame:
    """Map each attention vector to its aircraft pair and encoder time steps."""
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
        attention.ndim != 2
        or len(attention) != len(probabilities)
        or len(attention) != len(metadata)
        or len(attention) != len(window_indices)
    ):
        raise ValueError("Attention, probabilities, metadata, and indices must align.")

    encoder_length = attention.shape[1]
    if encoder_length < 1:
        raise ValueError("Encoder attention must contain at least one time step.")
    repeated = lambda column: np.repeat(
        metadata[column].to_numpy(), encoder_length
    )
    return pd.DataFrame(
        {
            "window_index": np.repeat(window_indices, encoder_length),
            "snapshot_time": repeated("snapshot_time"),
            "icao24_a": repeated("icao24_a"),
            "icao24_b": repeated("icao24_b"),
            "future_conflict": repeated("tft_y_future"),
            "already_risky": repeated("tft_y_now"),
            "model_probability": np.repeat(probabilities, encoder_length),
            "encoder_step": np.tile(
                np.arange(1, encoder_length + 1, dtype=np.int16), len(attention)
            ),
            "frames_before_prediction": np.tile(
                np.arange(encoder_length, 0, -1, dtype=np.int16), len(attention)
            ),
            "attention_weight": attention.reshape(-1),
        }
    )


def extract_attention_weights(
    windows: WindowSet,
    metadata: pd.DataFrame,
    checkpoint_path: Path = CHECKPOINT_PATH,
    *,
    max_samples: int = MAX_SAMPLES,
    batch_size: int = BATCH_SIZE,
) -> pd.DataFrame:
    """Extract deterministic, class-stratified attention from validation windows."""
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

    frames = []
    offset = 0
    with torch.inference_mode():
        for batch, _ in loader:
            attention, probabilities = interpret_attention_batch(model, batch)
            batch_indices = selected_indices[offset : offset + len(attention)]
            frames.append(
                attention_rows(
                    attention,
                    probabilities,
                    metadata.iloc[batch_indices].reset_index(drop=True),
                    batch_indices,
                )
            )
            offset += len(attention)

    if offset != len(selected_indices):
        raise RuntimeError("Attention extraction did not process every selected window.")
    return pd.concat(frames, ignore_index=True)


def checkpoint_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a model checkpoint."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_checkpoint() -> dict[str, object]:
    """Require the completed Week 11 full-TFT checkpoint and its config."""
    for path in (CHECKPOINT_PATH, CONFIG_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required full-TFT artifact not found: {path}")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if (
        config.get("status") != "completed"
        or config.get("variant") != "full_tft"
        or int(config.get("encoder_length", -1)) != 30
        or config.get("checkpoint") != CHECKPOINT_PATH.name
    ):
        raise ValueError(f"Unexpected full-TFT training configuration: {CONFIG_PATH}")
    return config


def save_attention(
    attention: pd.DataFrame,
    output_path: Path,
    training_config: dict[str, object],
    total_windows: int,
    max_samples: int,
) -> None:
    """Write attention rows and checkpoint provenance to adjacent files."""
    metadata_path = output_path.with_suffix(".metadata.json")
    provenance = {
        "model_variant": "full_tft",
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "checkpoint_sha256": checkpoint_sha256(CHECKPOINT_PATH),
        "best_epoch": training_config["best_epoch"],
        "split": "validation",
        "session": VALIDATION_SESSION,
        "total_windows": total_windows,
        "sampled_windows": int(attention["window_index"].nunique()),
        "sample_selection": "deterministic stratified by future-conflict label",
        "sample_seed": SEED,
        "max_samples": max_samples,
        "attention_method": "TemporalFusionTransformer.interpret_output(reduction='none')",
        "attention_heads_averaged": True,
        "attention_rows": len(attention),
        "interpretation_note": (
            "Attention weights describe model behavior and do not establish causation."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_temp = output_path.with_suffix(output_path.suffix + ".tmp")
    metadata_temp = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    attention.to_csv(csv_temp, index=False)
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
        f"Extracting attention for up to {args.max_samples:,} of "
        f"{len(windows):,} validation windows...",
        flush=True,
    )
    attention = extract_attention_weights(
        windows,
        metadata,
        CHECKPOINT_PATH,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
    )
    save_attention(
        attention,
        args.output,
        config,
        total_windows=len(windows),
        max_samples=args.max_samples,
    )
    print(f"Saved {len(attention):,} attention rows to {args.output}")
    print(f"Saved checkpoint provenance to {args.output.with_suffix('.metadata.json')}")


if __name__ == "__main__":
    main()
