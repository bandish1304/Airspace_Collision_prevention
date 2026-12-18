"""Plot a time-selected snapshot with saved GraphSAGE conflict scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from src.graph.sparse_graph import NODE_COLUMNS, build_nodes

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WINDOWS_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_drift_windows.csv"
EVALUATION_METADATA = PROJECT_ROOT / "experiments" / "eda" / "week13_model_evaluation_metadata.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "graphsage_tuning" / "test_predictions.csv"
SESSION_DIR = PROJECT_ROOT / "data" / "raw" / "sessions"
FIGURE_PATH = PROJECT_ROOT / "experiments" / "figures" / "week13_position_risk.png"
METADATA_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_position_risk.json"
DISPLAY_WINDOW_SECONDS = 600


def choose_snapshots(times: pd.Series, start: int, end: int) -> list[int]:
    """Choose the first, midpoint-nearest, and last snapshots in the central ten minutes."""
    values = pd.to_numeric(times, errors="raise").to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Session snapshot times must be present and finite.")
    if end - start < DISPLAY_WINDOW_SECONDS:
        raise ValueError("Session is shorter than the ten-minute display window.")
    if (values < start).any() or (values > end).any() or (values != np.floor(values)).any():
        raise ValueError("Session timestamps do not match the saved window bounds.")
    unique = np.unique(values.astype(np.int64))
    if unique[0] != start or unique[-1] != end:
        raise ValueError("Session endpoints do not match the saved window bounds.")
    midpoint = (start + end) / 2
    in_window = unique[
        (unique >= midpoint - DISPLAY_WINDOW_SECONDS / 2)
        & (unique <= midpoint + DISPLAY_WINDOW_SECONDS / 2)
    ]
    if len(in_window) < 3:
        raise ValueError("The ten-minute window contains fewer than three snapshots.")
    selected = [
        int(in_window[0]),
        int(in_window[np.argmin(np.abs(in_window - midpoint))]),
        int(in_window[-1]),
    ]
    if len(set(selected)) != 3:
        raise ValueError("The ten-minute window cannot provide three distinct snapshots.")
    return selected


def prepare_plot_data(
    snapshot: pd.DataFrame, scores: pd.DataFrame, threshold: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("The score threshold must be between zero and one.")
    required = {"snapshot_time", "icao24_a", "icao24_b", "probability"}
    if not required.issubset(scores.columns):
        raise ValueError(f"Scores need columns: {sorted(required)}.")
    if scores.empty or scores[list(required)].isna().any().any():
        raise ValueError("The snapshot has no scores or contains missing score values.")
    if snapshot["snapshot_time"].nunique() != 1 or scores["snapshot_time"].nunique() != 1 \
            or snapshot["snapshot_time"].iloc[0] != scores["snapshot_time"].iloc[0]:
        raise ValueError("Aircraft positions and scores must belong to the same snapshot.")
    probability = scores["probability"].to_numpy(dtype=float)
    if not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Scores must be finite probabilities between zero and one.")

    nodes = build_nodes(snapshot)
    usable = np.isfinite(nodes[NODE_COLUMNS[1:]].to_numpy(dtype=float)).all(axis=1)
    nodes = nodes.loc[usable].reset_index(drop=True)
    if nodes.empty or nodes["icao24"].duplicated().any():
        raise ValueError("The snapshot has no usable aircraft or duplicate aircraft IDs.")
    pairs = scores.copy()
    a = pairs["icao24_a"].astype(str).str.lower().to_numpy()
    b = pairs["icao24_b"].astype(str).str.lower().to_numpy()
    pairs["pair_a"], pairs["pair_b"] = np.minimum(a, b), np.maximum(a, b)
    if pairs.duplicated(["pair_a", "pair_b"]).any() or pairs["pair_a"].eq(pairs["pair_b"]).any():
        raise ValueError("The snapshot contains duplicate or self-pair scores.")
    positions = nodes.set_index("icao24")[["longitude", "latitude"]]
    if not pairs["pair_a"].isin(positions.index).all() or not pairs["pair_b"].isin(positions.index).all():
        raise ValueError("A scored pair has no usable aircraft position.")
    pairs = pairs.loc[pairs["probability"].ge(threshold)].copy()
    return nodes, pairs.sort_values(["probability", "pair_a", "pair_b"]).reset_index(drop=True)


def plot_snapshots(
    frames: list[tuple[int, pd.DataFrame, pd.DataFrame, int]],
    threshold: float, start_utc: str, end_utc: str, output_path: Path,
) -> None:
    if len(frames) != 3:
        raise ValueError("The visualization requires three snapshot frames.")
    norm = Normalize(vmin=threshold if threshold < 1 else 0, vmax=1.0)
    figure, axes = plt.subplots(2, 3, figsize=(19, 11), sharex="row", sharey="row",
                                constrained_layout=True)
    all_nodes = pd.concat([frame[1] for frame in frames], ignore_index=True)
    mean_latitude = all_nodes["latitude"].mean()
    center_latitude = all_nodes["latitude"].median()
    center_longitude = all_nodes["longitude"].median()
    for column, (timestamp, nodes, pairs, scored_count) in enumerate(frames):
        coordinates = nodes.set_index("icao24")[["longitude", "latitude"]]
        segments = np.stack([
            coordinates.loc[pairs["pair_a"]].to_numpy(),
            coordinates.loc[pairs["pair_b"]].to_numpy(),
        ], axis=1)
        flagged_ids = pd.unique(pd.concat([pairs["pair_a"], pairs["pair_b"]]))
        flagged = coordinates.loc[flagged_ids]
        for row in range(2):
            ax = axes[row, column]
            lines = LineCollection(
                segments, cmap="plasma", norm=norm, linewidths=2.2, alpha=0.85, zorder=2
            )
            lines.set_array(pairs["probability"].to_numpy(dtype=float))
            ax.add_collection(lines)
            ax.scatter(nodes["longitude"], nodes["latitude"], s=21, c="#64748b",
                       alpha=0.65, zorder=1)
            ax.scatter(flagged["longitude"], flagged["latitude"], s=38, c="#f8fafc",
                       edgecolors="#111827", linewidths=0.8, zorder=3)
            if pairs.empty:
                ax.text(0.5, 0.05, "No scored pairs met the threshold.",
                        transform=ax.transAxes, ha="center")
            ax.set_aspect(1 / np.cos(np.radians(mean_latitude)))
            ax.margins(0.05)
            ax.grid(alpha=0.2)
        axes[1, column].set_xlim(center_longitude - 0.7, center_longitude + 0.7)
        axes[1, column].set_ylim(center_latitude - 0.5, center_latitude + 0.5)
        axes[1, column].set_xlabel("Longitude (degrees)")
        when = pd.to_datetime(timestamp, unit="s", utc=True).strftime("%H:%M:%S UTC")
        axes[0, column].set_title(
            f"{when}\n{len(nodes)} aircraft | {scored_count} scored pairs | "
            f"{len(pairs)} displayed"
        )
        axes[1, column].set_title("Zoom around median aircraft position")
    axes[0, 0].set_ylabel("Latitude (degrees)")
    axes[1, 0].set_ylabel("Latitude (degrees)")
    axes[0, 0].legend(handles=[
        Line2D([], [], marker="o", linestyle="", color="#64748b", label="Usable aircraft"),
        Line2D([], [], marker="o", linestyle="", markerfacecolor="#f8fafc",
               markeredgecolor="#111827", label="Aircraft in a displayed pair"),
    ], loc="upper right")
    figure.suptitle(
        f"GraphSAGE scores in the central ten-minute window: {start_utc} to {end_utc}\n"
        f"Lines show every scored pair at or above the validation threshold {threshold:.4f}"
    )
    colorbar = figure.colorbar(lines, ax=axes, shrink=0.8)
    scale_label = "scale begins at selected threshold" if threshold < 1 else "full score scale"
    colorbar.set_label(f"GraphSAGE score ({scale_label})")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    args = parser.parse_args()
    if args.figure.resolve() == args.metadata.resolve():
        parser.error("--figure and --metadata must be different files")
    for path in (args.figure, args.metadata):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    windows = pd.read_csv(WINDOWS_PATH)
    test = windows.loc[windows["split"].eq("test") & windows["role"].eq("later_evaluation")]
    if len(test) != 1:
        raise ValueError("Expected one later held-out test session.")
    window = test.iloc[0]
    previous = json.loads(EVALUATION_METADATA.read_text(encoding="utf-8"))
    if sha256(PREDICTIONS_PATH) != previous["sha256"][str(PREDICTIONS_PATH.relative_to(PROJECT_ROOT))]:
        raise ValueError("Saved test scores differ from the Week 13 evaluation scores.")
    threshold = float(previous["thresholds"]["GraphSAGE (tuned)"])
    session_path = SESSION_DIR / window["session_file"]
    states = pd.read_csv(session_path)
    timestamps = choose_snapshots(states["snapshot_time"], int(window["start_timestamp"]),
                                  int(window["end_timestamp"]))
    scores = pd.read_csv(PREDICTIONS_PATH)
    frames = []
    for timestamp in timestamps:
        selected_scores = scores.loc[scores["snapshot_time"].eq(timestamp)]
        nodes, pairs = prepare_plot_data(
            states.loc[states["snapshot_time"].eq(timestamp)], selected_scores, threshold
        )
        frames.append((timestamp, nodes, pairs, len(selected_scores)))

    midpoint = (int(window["start_timestamp"]) + int(window["end_timestamp"])) / 2
    window_start = pd.to_datetime(midpoint - DISPLAY_WINDOW_SECONDS / 2, unit="s", utc=True)
    window_end = pd.to_datetime(midpoint + DISPLAY_WINDOW_SECONDS / 2, unit="s", utc=True)
    metadata = {
        "window_id": window["window_id"],
        "session_file": window["session_file"],
        "selection_rule": (
            "first, midpoint-nearest, and last snapshots within the central ten minutes; "
            "earlier snapshot wins midpoint ties"
        ),
        "display_window_start_utc": window_start.isoformat(),
        "display_window_end_utc": window_end.isoformat(),
        "model": "GraphSAGE (tuned)",
        "threshold": threshold,
        "snapshots": [
            {
                "snapshot_time": timestamp,
                "snapshot_utc": pd.to_datetime(timestamp, unit="s", utc=True).isoformat(),
                "usable_aircraft": len(nodes),
                "scored_known_label_pairs": count,
                "displayed_pairs_at_or_above_threshold": len(pairs),
            }
            for timestamp, nodes, pairs, count in frames
        ],
        "scores_sha256": sha256(PREDICTIONS_PATH),
        "session_sha256": sha256(session_path),
    }
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    plot_snapshots(
        frames, threshold,
        str(window_start).replace("+00:00", " UTC"),
        str(window_end).replace("+00:00", " UTC"),
        args.figure,
    )
    args.metadata.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Saved figure: {args.figure}")
    print(f"Saved example metadata: {args.metadata}")


if __name__ == "__main__":
    main()
