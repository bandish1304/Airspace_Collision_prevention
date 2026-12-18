"""Compare Week 13 held-out metrics against the validation baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_model_evaluation.csv"
OUTPUT_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_performance_change.csv"
FIGURE_PATH = PROJECT_ROOT / "experiments" / "figures" / "week13_performance_change.png"

METRICS = {
    "precision": ("Precision", "higher"),
    "recall": ("Recall", "higher"),
    "f1": ("F1", "higher"),
    "average_precision": ("Average precision", "higher"),
    "auroc": ("AUROC", "higher"),
    "false_negative_rate": ("False negative rate", "lower"),
    "false_positive_rate": ("False positive rate", "lower"),
    "normalised_cost": ("Normalised cost", "lower"),
}
MODELS = ("GraphSAGE (tuned)", "TFT (tuned)")


def compare_windows(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {
        "evaluation_set", "model", "threshold_rule", "threshold", "pairs", "positives",
        "window_id", "split", *METRICS,
    }
    missing = required.difference(metrics.columns)
    if missing:
        raise ValueError(f"Evaluation results are missing columns: {sorted(missing)}.")
    if metrics[list(required)].isna().any().any():
        raise ValueError("Evaluation results contain missing values.")
    if len(metrics) != 4 or metrics.duplicated(["model", "split"]).any():
        raise ValueError("Expected one baseline and one later result for each model.")
    if set(metrics["model"]) != set(MODELS) or set(metrics["split"]) != {"validation", "test"}:
        raise ValueError("Expected GraphSAGE and TFT validation and test results.")
    if not metrics["evaluation_set"].eq("shared").all():
        raise ValueError("All results must use the shared pair set.")
    if not metrics["threshold_rule"].eq("validation_5to1_cost").all():
        raise ValueError("All results must use the validation-selected threshold rule.")

    for split, group in metrics.groupby("split"):
        if group["window_id"].nunique() != 1 or group["pairs"].nunique() != 1 \
                or group["positives"].nunique() != 1:
            raise ValueError(f"Models do not use the same {split} window and pair counts.")
        pairs, positives = float(group["pairs"].iloc[0]), float(group["positives"].iloc[0])
        if not (0 < positives < pairs and pairs.is_integer() and positives.is_integer()):
            raise ValueError(f"{split} must contain positive and negative pair rows.")
    if metrics.loc[metrics["split"].eq("validation"), "window_id"].iloc[0] == \
            metrics.loc[metrics["split"].eq("test"), "window_id"].iloc[0]:
        raise ValueError("Baseline and comparison windows must be distinct.")

    rows = []
    for model in MODELS:
        model_results = metrics.loc[metrics["model"].eq(model)].set_index("split")
        baseline, later = model_results.loc["validation"], model_results.loc["test"]
        if not np.isfinite(float(baseline["threshold"])) or not 0 <= baseline["threshold"] <= 1:
            raise ValueError(f"Invalid threshold for {model}.")
        if baseline["threshold"] != later["threshold"]:
            raise ValueError(f"{model} uses different thresholds across windows.")
        for metric, (_, direction) in METRICS.items():
            first, last = float(baseline[metric]), float(later[metric])
            if not np.isfinite(first) or not np.isfinite(last) or min(first, last) < 0:
                raise ValueError(f"Invalid {metric} for {model}.")
            if metric != "normalised_cost" and max(first, last) > 1:
                raise ValueError(f"{metric} must be between zero and one.")
            change = last - first
            degradation = -change if direction == "higher" else change
            rows.append({
                "model": model,
                "metric": metric,
                "better_direction": direction,
                "baseline_window": baseline["window_id"],
                "later_window": later["window_id"],
                "threshold": float(baseline["threshold"]),
                "baseline_pairs": int(baseline["pairs"]),
                "later_pairs": int(later["pairs"]),
                "baseline_positives": int(baseline["positives"]),
                "later_positives": int(later["positives"]),
                "baseline_value": first,
                "later_value": last,
                "change_later_minus_baseline": change,
                "relative_change_percent": 100 * change / first if first else np.nan,
                "degradation": degradation,
                "relative_degradation_percent": 100 * degradation / first if first else np.nan,
                "result": "worse" if degradation > 0 else "better" if degradation < 0 else "unchanged",
            })
    return pd.DataFrame(rows)


def plot_changes(changes: pd.DataFrame, output_path: Path) -> None:
    names = [name for name in METRICS if name != "normalised_cost"]
    positions = np.arange(len(names))
    figure, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    for offset, model, color, label in [
        (-0.19, MODELS[0], "#b45309", "GraphSAGE"),
        (0.19, MODELS[1], "#3d74b8", "TFT"),
    ]:
        selected = changes.loc[changes["model"].eq(model)].set_index("metric")
        ax.barh(
            positions + offset, 100 * selected.loc[names, "degradation"].to_numpy(),
            height=0.36, label=label, color=color,
        )
    ax.set_yticks(positions, [METRICS[name][0] for name in names])
    ax.invert_yaxis()
    ax.axvline(0, color="#475569", linewidth=1)
    ax.set_xlabel("Degradation (percentage points; negative means improvement)")
    ax.set_title("Held-out performance change: improvement on left, worsening on right")
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    args = parser.parse_args()
    if args.output.resolve() == args.figure.resolve() or args.input.resolve() in {
        args.output.resolve(), args.figure.resolve()
    }:
        parser.error("Input, output, and figure must be different files.")
    for path in (args.output, args.figure):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    changes = compare_windows(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    changes.to_csv(args.output, index=False)
    plot_changes(changes, args.figure)
    print(changes[[
        "model", "metric", "baseline_value", "later_value",
        "degradation", "relative_degradation_percent", "result",
    ]].to_string(index=False))
    print(f"Saved comparison: {args.output}")
    print(f"Saved figure: {args.figure}")


if __name__ == "__main__":
    main()
