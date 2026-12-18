"""Compare saved TFT interpretations for low- and high-risk predictions."""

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

from src.interpretability.week12_visualization import (
    DEFAULT_DATA_DIR,
    INK,
    MUTED,
    GRID,
    AXIS,
    SURFACE,
    _read_metadata,
    validate_extraction_pair,
)

DEFAULT_OUTPUT_DIR = DEFAULT_DATA_DIR
ATTENTION_FILE = "validation_attention.csv"
VARIABLE_FILE = "validation_variable_selection.csv"
LOW_RISK = "low_risk"
HIGH_RISK = "high_risk"
QUARTILE = 0.25
GROUP_COLORS = {LOW_RISK: "#3d74b8", HIGH_RISK: "#b45309"}


def assign_prediction_groups(
    attention: pd.DataFrame,
    quartile: float = QUARTILE,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Select equal-sized bottom/top probability groups with stable tie-breaking."""
    required = {
        "window_index",
        "model_probability",
        "future_conflict",
        "already_risky",
        "snapshot_time",
        "icao24_a",
        "icao24_b",
    }
    if not required.issubset(attention.columns):
        raise ValueError(f"Attention data needs columns {sorted(required)}.")
    if not 0 < quartile <= 0.5:
        raise ValueError("quartile must be greater than zero and at most 0.5.")
    window_columns = [
        "window_index",
        "model_probability",
        "future_conflict",
        "already_risky",
        "snapshot_time",
        "icao24_a",
        "icao24_b",
    ]
    distinct_values = attention.groupby("window_index")[window_columns[1:]].nunique(
        dropna=False
    )
    if distinct_values.gt(1).any().any():
        raise ValueError("A window has inconsistent probability or metadata rows.")
    windows = attention[window_columns].drop_duplicates("window_index").copy()
    probabilities = windows["model_probability"].to_numpy(dtype=float)
    if len(windows) < 2 or not np.isfinite(probabilities).all():
        raise ValueError("At least two windows with finite probabilities are required.")
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Model probabilities must be in [0, 1].")
    if windows["window_index"].duplicated().any():
        raise ValueError("Each window must have exactly one probability and metadata row.")

    ordered = windows.sort_values(
        ["model_probability", "window_index"], kind="stable"
    ).reset_index(drop=True)
    group_size = max(1, int(np.floor(len(ordered) * quartile)))
    if group_size * 2 > len(ordered):
        raise ValueError("Low- and high-risk groups would overlap.")
    low = ordered.iloc[:group_size].copy()
    high = ordered.iloc[-group_size:].copy()
    low["risk_group"] = LOW_RISK
    high["risk_group"] = HIGH_RISK
    groups = pd.concat([low, high], ignore_index=True)
    if groups["window_index"].duplicated().any():
        raise ValueError("Low- and high-risk groups must not overlap.")

    details: dict[str, object] = {
        "grouping_method": "bottom and top prediction-probability quartiles",
        "quartile_fraction": quartile,
        "tie_breaking": "window_index ascending",
        "windows_per_group": group_size,
        "low_risk_probability_max": float(low["model_probability"].max()),
        "high_risk_probability_min": float(high["model_probability"].min()),
        "low_risk_positive_windows": int(low["future_conflict"].sum()),
        "high_risk_positive_windows": int(high["future_conflict"].sum()),
        "low_risk_already_risky_windows": int(low["already_risky"].sum()),
        "high_risk_already_risky_windows": int(high["already_risky"].sum()),
        "low_risk_mean_probability": float(low["model_probability"].mean()),
        "high_risk_mean_probability": float(high["model_probability"].mean()),
    }
    return groups, details


def compare_attention_by_group(
    attention: pd.DataFrame,
    groups: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate encoder attention by lag separately for low/high-risk windows."""
    required = {"window_index", "frames_before_prediction", "attention_weight"}
    if not required.issubset(attention.columns):
        raise ValueError(f"Attention data needs columns {sorted(required)}.")
    selected = attention.merge(
        groups[["window_index", "risk_group"]],
        on="window_index",
        how="inner",
        validate="many_to_one",
    )
    if selected.empty:
        raise ValueError("No attention rows matched the selected prediction groups.")
    values = selected["attention_weight"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Attention weights must be finite and non-negative.")
    per_window_sums = selected.groupby(["window_index", "risk_group"])[
        "attention_weight"
    ].sum()
    if not np.allclose(per_window_sums.to_numpy(), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Each selected window's attention weights must sum to one.")

    summary = (
        selected.groupby(
            ["risk_group", "frames_before_prediction"], as_index=False
        )
        .agg(
            mean_attention=("attention_weight", "mean"),
            p10_attention=("attention_weight", lambda values: values.quantile(0.1)),
            p90_attention=("attention_weight", lambda values: values.quantile(0.9)),
            windows=("window_index", "nunique"),
        )
        .sort_values(["risk_group", "frames_before_prediction"], ascending=[True, False])
        .reset_index(drop=True)
    )
    if summary["windows"].nunique() != 1:
        raise ValueError("Attention lags and prediction groups must use equal window counts.")
    return summary


def compare_variable_selection(
    variable_scores: pd.DataFrame,
    groups: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate encoder feature scores by prediction group and time step."""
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
    encoder = variable_scores.loc[variable_scores["scope"].eq("encoder")].merge(
        groups[["window_index", "risk_group"]],
        on="window_index",
        how="inner",
        validate="many_to_one",
    )
    if encoder.empty:
        raise ValueError("No encoder variable scores matched the prediction groups.")
    if encoder.duplicated(["window_index", "time_step", "variable"]).any():
        raise ValueError("Each selected window/time step must have one score per variable.")
    weights = encoder["selection_weight"].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Variable selection scores must be finite and non-negative.")
    sums = encoder.groupby(["window_index", "time_step"])["selection_weight"].sum()
    if not np.allclose(sums.to_numpy(), 1.0, rtol=0.0, atol=1e-4):
        raise ValueError("Each selected encoder variable vector must sum to one.")

    per_step = (
        encoder.groupby(
            [
                "risk_group",
                "time_step",
                "frames_before_prediction",
                "variable",
            ],
            as_index=False,
        )
        .agg(
            mean_selection_weight=("selection_weight", "mean"),
            windows=("window_index", "nunique"),
        )
        .sort_values(
            ["time_step", "variable", "risk_group"]
        )
        .reset_index(drop=True)
    )
    if per_step["windows"].nunique() != 1:
        raise ValueError(
            "Variable features and time steps must use equal group window counts."
        )
    wide_per_step = per_step.pivot(
        index=["time_step", "frames_before_prediction", "variable"],
        columns="risk_group",
        values="mean_selection_weight",
    ).reset_index()
    if not {LOW_RISK, HIGH_RISK}.issubset(wide_per_step.columns):
        raise ValueError("Variable scores need both low- and high-risk groups.")
    wide_per_step["high_minus_low"] = (
        wide_per_step[HIGH_RISK] - wide_per_step[LOW_RISK]
    )

    overall = (
        encoder.groupby(["risk_group", "variable"], as_index=False)
        .agg(
            mean_selection_weight=("selection_weight", "mean"),
            windows=("window_index", "nunique"),
        )
        .pivot(
            index="variable",
            columns="risk_group",
            values="mean_selection_weight",
        )
        .reset_index()
    )
    if not {LOW_RISK, HIGH_RISK}.issubset(overall.columns):
        raise ValueError("Variable scores need both low- and high-risk groups.")
    overall["high_minus_low"] = overall[HIGH_RISK] - overall[LOW_RISK]
    return wide_per_step, overall.sort_values(
        "high_minus_low", ascending=False
    ).reset_index(drop=True)


def representative_examples(
    groups: pd.DataFrame,
    attention: pd.DataFrame,
    variable_scores: pd.DataFrame,
    examples_per_group: int = 5,
) -> pd.DataFrame:
    """Choose representative windows nearest each group's median probability."""
    if examples_per_group < 1:
        raise ValueError("examples_per_group must be at least one.")
    candidates = groups.copy()
    candidates["probability_rank_from_median"] = candidates.groupby("risk_group")[
        "model_probability"
    ].transform(lambda values: (values - values.median()).abs())
    examples = (
        candidates.sort_values(
            ["risk_group", "probability_rank_from_median", "window_index"],
            kind="stable",
        )
        .groupby("risk_group", sort=False)
        .head(examples_per_group)
        .copy()
    )
    attention_peaks = (
        attention.merge(
            examples[["window_index", "risk_group"]],
            on="window_index",
            how="inner",
            validate="many_to_one",
        )
        .sort_values(
            ["window_index", "attention_weight", "frames_before_prediction"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop_duplicates("window_index")
        .rename(
            columns={
                "frames_before_prediction": "peak_attention_frames_before_prediction",
                "attention_weight": "peak_attention_weight",
            }
        )[
            [
                "window_index",
                "peak_attention_frames_before_prediction",
                "peak_attention_weight",
            ]
        ]
    )
    latest_variables = variable_scores.loc[
        variable_scores["scope"].eq("encoder")
        & variable_scores["frames_before_prediction"].eq(1)
    ].copy()
    latest_variables = latest_variables.sort_values(
        ["window_index", "selection_weight", "variable"],
        ascending=[True, False, True],
        kind="stable",
    ).drop_duplicates("window_index")
    latest_variables = latest_variables[
        ["window_index", "variable", "selection_weight"]
    ].rename(
        columns={
            "variable": "top_latest_step_variable",
            "selection_weight": "top_latest_step_variable_weight",
        }
    )
    examples = examples.merge(
        attention_peaks, on="window_index", how="left", validate="one_to_one"
    ).merge(latest_variables, on="window_index", how="left", validate="one_to_one")
    if examples[["peak_attention_weight", "top_latest_step_variable"]].isna().any().any():
        raise ValueError("Representative windows are missing interpretation scores.")
    return examples.drop(columns="probability_rank_from_median").sort_values(
        ["risk_group", "model_probability"], ascending=[True, False]
    ).reset_index(drop=True)


def _style(axis: Axes) -> None:
    axis.grid(True, color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS)
    axis.tick_params(labelsize=9, colors=MUTED)
    axis.set_facecolor(SURFACE)


def plot_group_attention(summary: pd.DataFrame, output_path: Path) -> None:
    """Plot low/high risk attention means and between-window percentile bands."""
    figure, axis = plt.subplots(figsize=(9.5, 5.2))
    figure.patch.set_facecolor(SURFACE)
    for group in (LOW_RISK, HIGH_RISK):
        selected = summary.loc[summary["risk_group"].eq(group)].sort_values(
            "frames_before_prediction", ascending=False
        )
        x = selected["frames_before_prediction"].to_numpy()
        color = GROUP_COLORS[group]
        axis.fill_between(
            x,
            selected["p10_attention"].to_numpy(),
            selected["p90_attention"].to_numpy(),
            color=color,
            alpha=0.13,
        )
        axis.plot(
            x,
            selected["mean_attention"].to_numpy(),
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=3.5,
            label=group.replace("_", " "),
        )
    reference = summary.loc[summary["risk_group"].eq(LOW_RISK)]
    x_values = reference["frames_before_prediction"].to_numpy()
    axis.set_xlim(float(x_values.max()) + 0.5, float(x_values.min()) - 0.5)
    ticks = np.unique(
        np.linspace(x_values.max(), x_values.min(), min(7, len(x_values)))
        .round()
        .astype(int)
    )
    axis.set_xticks(ticks)
    axis.set_xlabel("Input frames before prediction (older to newer)", color=INK)
    axis.set_ylabel("Mean temporal attention weight", color=INK)
    axis.set_title(
        "Temporal attention in low- and high-risk predictions",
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
        "Groups are bottom and top probability quartiles. Shading shows the "
        "10th-90th percentile across windows; attention is not causal evidence.",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def plot_variable_difference(per_step: pd.DataFrame, output_path: Path) -> None:
    """Plot high-minus-low mean variable selection score by encoder time step."""
    matrix = per_step.pivot(
        index="variable",
        columns="time_step",
        values="high_minus_low",
    ).sort_index(axis=1)
    values = matrix.to_numpy(dtype=float)
    if matrix.empty or not np.isfinite(values).all():
        raise ValueError("High/low variable comparison has missing or non-finite values.")
    bound = max(float(np.abs(values).max()), 1e-6)
    figure, axis = plt.subplots(figsize=(11, max(4.5, 0.55 * len(matrix) + 1.8)))
    figure.patch.set_facecolor(SURFACE)
    image = axis.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-bound,
        vmax=bound,
    )
    axis.set_yticks(
        np.arange(len(matrix.index)),
        [variable.replace("_", " ") for variable in matrix.index],
    )
    time_steps = matrix.columns.to_numpy(dtype=int)
    tick_indices = np.unique(
        np.linspace(0, len(time_steps) - 1, min(7, len(time_steps)))
        .round()
        .astype(int)
    )
    frame_lags = (
        per_step.drop_duplicates("time_step")
        .set_index("time_step")["frames_before_prediction"]
    )
    axis.set_xticks(
        tick_indices,
        [str(int(frame_lags.loc[time_steps[index]])) for index in tick_indices],
    )
    axis.set_xlabel("Input frames before prediction (older to newer)", color=INK)
    axis.set_ylabel("Encoder variable", color=INK)
    axis.set_title(
        "Difference in encoder selection scores (high risk minus low risk)",
        fontsize=12,
        color=INK,
        loc="left",
        fontweight="bold",
    )
    figure.colorbar(image, ax=axis, pad=0.02).set_label(
        "Mean selection-weight difference", color=INK
    )
    axis.set_xlim(-0.5, len(time_steps) - 0.5)
    _style(axis)
    figure.text(
        0.01,
        0.005,
        "Positive cells indicate higher average selection weight in the high-risk "
        "group; negative cells indicate higher weight in the low-risk group. Scores are not causal effects.",
        fontsize=8.5,
        color=MUTED,
        ha="left",
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(output_path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--quartile",
        type=float,
        default=QUARTILE,
        help="Fraction of sampled windows in each extreme-probability group.",
    )
    parser.add_argument("--examples-per-group", type=int, default=5)
    args = parser.parse_args()

    attention_path = args.data_dir / ATTENTION_FILE
    variable_path = args.data_dir / VARIABLE_FILE
    for path in (attention_path, variable_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Week 12 score file not found: {path}")
    attention = pd.read_csv(attention_path)
    variable_scores = pd.read_csv(variable_path)
    validate_extraction_pair(
        attention,
        variable_scores,
        _read_metadata(attention_path),
        _read_metadata(variable_path),
    )

    groups, group_details = assign_prediction_groups(attention, args.quartile)
    attention_summary = compare_attention_by_group(attention, groups)
    variable_by_step, variable_summary = compare_variable_selection(
        variable_scores, groups
    )
    examples = representative_examples(
        groups,
        attention,
        variable_scores,
        examples_per_group=args.examples_per_group,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "validation_risk_group_windows.csv": groups,
        "validation_risk_group_attention_by_lag.csv": attention_summary,
        "validation_risk_group_variable_by_step.csv": variable_by_step,
        "validation_risk_group_variable_summary.csv": variable_summary,
        "validation_risk_group_examples.csv": examples,
    }
    for name, frame in outputs.items():
        path = args.output_dir / name
        frame.to_csv(path, index=False)
        print(f"Saved comparison table: {path}")

    metadata = {
        **group_details,
        "checkpoint_sha256": _read_metadata(attention_path)["checkpoint_sha256"],
        "split": _read_metadata(attention_path)["split"],
        "session": _read_metadata(attention_path)["session"],
        "sampled_windows": int(attention["window_index"].nunique()),
        "interpretation_note": (
            "Group differences describe model behavior on sampled validation "
            "windows and do not establish causal feature effects."
        ),
    }
    metadata_path = args.output_dir / "validation_risk_group_comparison.metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    plot_group_attention(
        attention_summary,
        args.output_dir / "validation_risk_group_attention.png",
    )
    plot_variable_difference(
        variable_by_step,
        args.output_dir / "validation_risk_group_variable_difference.png",
    )
    print(f"Saved group provenance: {metadata_path}")
    print(f"Group sizes: {group_details['windows_per_group']:,} each")


if __name__ == "__main__":
    main()
