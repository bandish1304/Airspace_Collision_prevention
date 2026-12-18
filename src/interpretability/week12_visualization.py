"""Aggregate and visualize Week 12 TFT attention and variable scores."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import numpy as np
import pandas as pd

from src.evaluation.week10_test_set import PROJECT_ROOT

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "week12_interpretability"
DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR
ATTENTION_FILE = "validation_attention.csv"
VARIABLE_FILE = "validation_variable_selection.csv"
INK, MUTED, GRID, AXIS, SURFACE = "#0f172a", "#64748b", "#e2e8f0", "#cbd5e1", "#ffffff"
BLUE = "#3d74b8"


def aggregate_attention_by_lag(attention: pd.DataFrame) -> pd.DataFrame:
    """Summarize attention across windows for every encoder lag."""
    required = {"window_index", "frames_before_prediction", "attention_weight"}
    if not required.issubset(attention.columns):
        raise ValueError(f"Attention data needs columns {sorted(required)}.")
    if attention["window_index"].nunique() < 2:
        raise ValueError("Attention aggregation requires multiple windows.")
    values = attention["attention_weight"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Attention weights must be finite and non-negative.")
    sums = attention.groupby("window_index")["attention_weight"].sum().to_numpy()
    if not np.allclose(sums, 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Each window's attention weights must sum to one.")
    if attention.duplicated(["window_index", "frames_before_prediction"]).any():
        raise ValueError("Each window must have one attention value per encoder lag.")

    summary = (
        attention.groupby("frames_before_prediction", as_index=False)
        .agg(
            mean_attention=("attention_weight", "mean"),
            p10_attention=("attention_weight", lambda values: values.quantile(0.1)),
            p90_attention=("attention_weight", lambda values: values.quantile(0.9)),
            windows=("window_index", "nunique"),
        )
        .sort_values("frames_before_prediction", ascending=False)
        .reset_index(drop=True)
    )
    if summary["windows"].nunique() != 1:
        raise ValueError("Every encoder lag must be represented by the same windows.")
    return summary


def aggregate_encoder_variables(
    variable_scores: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize encoder feature-selection weights by time step and overall."""
    required = {
        "window_index",
        "scope",
        "time_step",
        "frames_before_prediction",
        "variable",
        "selection_weight",
    }
    if not required.issubset(variable_scores.columns):
        raise ValueError(f"Variable scores need columns {sorted(required)}.")
    encoder = variable_scores.loc[variable_scores["scope"].eq("encoder")].copy()
    if encoder["window_index"].nunique() < 2:
        raise ValueError("Variable-score aggregation requires multiple windows.")
    values = encoder["selection_weight"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Variable selection scores must be finite and non-negative.")
    sums = (
        encoder.groupby(["window_index", "time_step"])["selection_weight"]
        .sum()
        .to_numpy()
    )
    if not np.allclose(sums, 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Each encoder time step's variable scores must sum to one.")
    if encoder.duplicated(["window_index", "time_step", "variable"]).any():
        raise ValueError("Each window/time step must have one score per variable.")

    by_step = (
        encoder.groupby(
            ["time_step", "frames_before_prediction", "variable"], as_index=False
        )
        .agg(
            mean_selection_weight=("selection_weight", "mean"),
            windows=("window_index", "nunique"),
        )
        .sort_values(["time_step", "variable"])
        .reset_index(drop=True)
    )
    overall = (
        encoder.groupby("variable", as_index=False)
        .agg(
            mean_selection_weight=("selection_weight", "mean"),
            p10_selection_weight=(
                "selection_weight",
                lambda scores: scores.quantile(0.1),
            ),
            p90_selection_weight=(
                "selection_weight",
                lambda scores: scores.quantile(0.9),
            ),
            sample_time_steps=("selection_weight", "size"),
        )
        .sort_values("mean_selection_weight", ascending=False)
        .reset_index(drop=True)
    )
    if by_step["windows"].nunique() != 1:
        raise ValueError("Every encoder feature/time step must use the same windows.")
    return by_step, overall


def validate_extraction_pair(
    attention: pd.DataFrame,
    variable_scores: pd.DataFrame,
    attention_metadata: dict[str, object],
    variable_metadata: dict[str, object],
) -> None:
    """Ensure both score files describe the same sampled windows and checkpoint."""
    shared_keys = ("checkpoint_sha256", "split", "session", "sample_seed")
    if any(attention_metadata.get(key) != variable_metadata.get(key) for key in shared_keys):
        raise ValueError("Attention and variable scores come from different extractions.")
    attention_windows = set(attention["window_index"].unique())
    variable_windows = set(variable_scores["window_index"].unique())
    if attention_windows != variable_windows:
        raise ValueError("Attention and variable scores must cover the same windows.")
    if len(attention_windows) != int(attention_metadata.get("sampled_windows", -1)):
        raise ValueError("Attention metadata does not match the sampled window IDs.")
    if len(variable_windows) != int(variable_metadata.get("sampled_windows", -1)):
        raise ValueError("Variable-score metadata does not match the sampled window IDs.")

    attention_rows = attention.drop_duplicates("window_index").set_index("window_index")
    variable_rows = variable_scores.drop_duplicates("window_index").set_index(
        "window_index"
    )
    if not attention_rows.index.equals(variable_rows.index):
        variable_rows = variable_rows.reindex(attention_rows.index)
    if not np.array_equal(
        attention_rows["future_conflict"].to_numpy(),
        variable_rows["future_conflict"].to_numpy(),
    ):
        raise ValueError("The two score files disagree on window labels.")
    if not np.allclose(
        attention_rows["model_probability"].to_numpy(dtype=float),
        variable_rows["model_probability"].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-6,
    ):
        raise ValueError("The two score files disagree on model probabilities.")


def _style(axis: Axes) -> None:
    axis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    axis.tick_params(labelsize=9, colors=MUTED)
    axis.set_facecolor(SURFACE)


def plot_attention_by_lag(summary: pd.DataFrame, output_path: Path) -> None:
    """Plot mean attention by encoder lag with a cross-window quantile band."""
    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    figure.patch.set_facecolor(SURFACE)
    x = summary["frames_before_prediction"].to_numpy()
    mean = summary["mean_attention"].to_numpy()
    lower = summary["p10_attention"].to_numpy()
    upper = summary["p90_attention"].to_numpy()
    ticks = np.unique(
        np.linspace(x.max(), x.min(), min(7, len(x))).round().astype(int)
    )
    axis.fill_between(x, lower, upper, color=BLUE, alpha=0.16, label="10th-90th percentile")
    axis.plot(x, mean, color=BLUE, linewidth=2.2, marker="o", markersize=3.5,
              label="Mean attention")
    axis.set_xlabel("Input frames before prediction (older to newer)", fontsize=10, color=INK)
    axis.set_ylabel("TFT temporal attention weight", fontsize=10, color=INK)
    axis.set_xlim(float(x.max()) + 0.5, float(x.min()) - 0.5)
    axis.set_xticks(ticks)
    axis.set_title(
        "TFT attention aggregated across validation windows",
        fontsize=12,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    axis.legend(frameon=False, fontsize=9)
    _style(axis)
    figure.text(
        0.01,
        0.005,
        f"Mean and 10th-90th percentile across {int(summary['windows'].iloc[0]):,} "
        "class-stratified validation windows. Attention describes model behavior, not causation.",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def plot_variable_heatmap(
    by_step: pd.DataFrame,
    variables: list[str],
    output_path: Path,
) -> None:
    """Plot mean encoder-variable selection weight across windows and time."""
    matrix = (
        by_step.pivot(
            index="variable",
            columns="time_step",
            values="mean_selection_weight",
        )
        .reindex(index=variables)
        .sort_index(axis=1)
    )
    if matrix.empty or matrix.isna().any().any():
        raise ValueError("Variable-score heatmap contains missing feature/time values.")
    if by_step["windows"].nunique() != 1:
        raise ValueError("Every heatmap cell must use the same validation windows.")
    sample_count = int(by_step["windows"].iloc[0])
    figure, axis = plt.subplots(
        figsize=(11, max(4.5, 0.55 * len(variables) + 1.8))
    )
    figure.patch.set_facecolor(SURFACE)
    image = axis.imshow(
        matrix.to_numpy(),
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
    )
    axis.set_yticks(
        np.arange(len(variables)),
        [variable.replace("_", " ") for variable in variables],
    )
    time_steps = matrix.columns.to_numpy(dtype=int)
    tick_indices = np.unique(
        np.linspace(0, len(time_steps) - 1, min(7, len(time_steps))).round().astype(int)
    )
    axis.set_xticks(
        tick_indices,
        [
            str(int(by_step.loc[by_step["time_step"].eq(time_steps[index]),
                                "frames_before_prediction"].iloc[0]))
            for index in tick_indices
        ],
    )
    axis.set_xlabel("Input frames before prediction (older to newer)", fontsize=10, color=INK)
    axis.set_ylabel("Encoder variable", fontsize=10, color=INK)
    axis.set_title(
        "Mean TFT encoder variable-selection weight by time step",
        fontsize=12,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    colorbar = figure.colorbar(image, ax=axis, pad=0.02)
    colorbar.set_label("Mean selection weight across validation windows", color=INK)
    _style(axis)
    figure.text(
        0.01,
        0.005,
        f"Cell values average scores across {sample_count:,} class-stratified validation windows. "
        "Time-index variables "
        "are TFT-known inputs; weights are not causal effects.",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def _read_metadata(csv_path: Path) -> dict[str, object]:
    path = csv_path.with_suffix(".metadata.json")
    if not path.is_file():
        raise FileNotFoundError(f"Extraction metadata not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    attention_path = args.data_dir / ATTENTION_FILE
    variable_path = args.data_dir / VARIABLE_FILE
    for path in (attention_path, variable_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Week 12 score file not found: {path}")
    attention_metadata = _read_metadata(attention_path)
    variable_metadata = _read_metadata(variable_path)
    attention = pd.read_csv(attention_path)
    variable_scores = pd.read_csv(variable_path)
    validate_extraction_pair(
        attention,
        variable_scores,
        attention_metadata,
        variable_metadata,
    )
    attention_summary = aggregate_attention_by_lag(attention)
    variable_by_step, variable_overall = aggregate_encoder_variables(variable_scores)
    variables = variable_metadata["encoder_variables"]
    if not isinstance(variables, list) or not variables:
        raise ValueError("Variable extraction metadata has no encoder variable names.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "validation_attention_by_lag.csv": attention_summary,
        "validation_encoder_variable_by_step.csv": variable_by_step,
        "validation_encoder_variable_summary.csv": variable_overall,
    }
    for name, frame in outputs.items():
        path = args.output_dir / name
        frame.to_csv(path, index=False)
        print(f"Saved aggregate table: {path}")

    attention_figure = args.output_dir / "validation_attention_by_lag.png"
    plot_attention_by_lag(attention_summary, attention_figure)
    variable_figure = args.output_dir / "validation_variable_selection_heatmap.png"
    plot_variable_heatmap(variable_by_step, variables, variable_figure)
    print(f"Saved attention plot: {attention_figure}")
    print(f"Saved variable-selection heatmap: {variable_figure}")


if __name__ == "__main__":
    main()
