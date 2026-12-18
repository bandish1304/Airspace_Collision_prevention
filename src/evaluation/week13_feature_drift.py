"""Compare model-input distributions across the Week 13 session windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

from src.evaluation.week13_windows import (
    DEFAULT_WINDOWS_PATH,
    PROJECT_ROOT,
    build_drift_windows,
)
from src.features.model_inputs import ENDPOINT_COLUMNS, MODEL_FEATURES, prepare_model_inputs
from src.features.sequence_splits import SESSION_DIR
from src.gnn.data import NODE_FEATURES, sparse_snapshot_to_graph

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "eda" / "week13_feature_drift"
FIGURE_PATH = PROJECT_ROOT / "experiments" / "figures" / "week13_feature_drift.png"
POPULATIONS = {
    "graph_nodes": NODE_FEATURES,
    "graph_edges_15nm": MODEL_FEATURES,
    "pair_observations_50nm": MODEL_FEATURES,
}
PAIR_INPUT_COLUMNS = [
    "snapshot_time", "lateral_distance_nm", "vertical_separation_m",
    "closing_speed_mps", "bearing_difference_deg", "time_to_cpa_s",
    *ENDPOINT_COLUMNS,
]


class PrioritySample:
    """Keep a reproducible uniform sample of rows from a stream."""

    def __init__(self, columns: list[str], limit: int, seed: int) -> None:
        if limit < 1:
            raise ValueError("Sample limit must be positive.")
        self.columns = columns
        self.limit = limit
        self.rng = np.random.default_rng(seed)
        self.count = 0
        self.values = np.empty((0, len(columns)), dtype=np.float64)
        self.priorities = np.empty(0, dtype=np.float64)

    def add(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.columns):
            raise ValueError("Sample rows do not match the feature columns.")
        if not np.isfinite(values).all():
            raise ValueError("Sample rows contain non-finite features.")
        if not len(values):
            return
        priorities = self.rng.random(len(values))
        self.count += len(values)
        combined_values = np.concatenate((self.values, values))
        combined_priorities = np.concatenate((self.priorities, priorities))
        if len(combined_priorities) > self.limit:
            selected = np.argpartition(combined_priorities, -self.limit)[-self.limit:]
            combined_values = combined_values[selected]
            combined_priorities = combined_priorities[selected]
        self.values = combined_values
        self.priorities = combined_priorities


def compare_samples(
    population: str, window_id: str, reference: PrioritySample, later: PrioritySample
) -> list[dict]:
    if reference.columns != later.columns:
        raise ValueError("Reference and window features differ.")
    if not len(reference.values) or not len(later.values):
        raise ValueError(f"No usable observations for {population}, {window_id}.")
    rows = []
    for index, feature in enumerate(reference.columns):
        baseline = reference.values[:, index]
        observed = later.values[:, index]
        row = {
            "population": population,
            "window_id": window_id,
            "feature": feature,
            "reference_population_rows": reference.count,
            "window_population_rows": later.count,
            "reference_sample_rows": len(baseline),
            "window_sample_rows": len(observed),
            "reference_mean": float(np.mean(baseline)),
            "window_mean": float(np.mean(observed)),
            "reference_median": float(np.median(baseline)),
            "window_median": float(np.median(observed)),
            "ks_statistic": np.nan,
            "wasserstein_distance": np.nan,
            "binary_rate_change_pp": np.nan,
        }
        if feature == "has_cpa":
            if not np.isin(baseline, [0, 1]).all() or not np.isin(observed, [0, 1]).all():
                raise ValueError("has_cpa must contain only 0 or 1.")
            row["method"] = "binary_rate_difference"
            row["binary_rate_change_pp"] = 100 * (observed.mean() - baseline.mean())
        else:
            row["method"] = "ks_and_wasserstein"
            row["ks_statistic"] = float(ks_2samp(baseline, observed).statistic)
            row["wasserstein_distance"] = float(wasserstein_distance(baseline, observed))
        rows.append(row)
    return rows


def collect_samples(
    windows: pd.DataFrame, sample_size: int, seed: int, chunksize: int = 50_000
) -> dict[str, dict[str, PrioritySample]]:
    window_ids = ["training_reference", *windows.loc[windows["split"] != "train", "window_id"]]
    samples = {
        population: {
            window_id: PrioritySample(columns, sample_size, seed + 100 * p + i)
            for i, window_id in enumerate(window_ids)
        }
        for p, (population, columns) in enumerate(POPULATIONS.items())
    }

    for window in windows.itertuples(index=False):
        key = "training_reference" if window.split == "train" else window.window_id
        print(f"Processing {window.session_file}", flush=True)
        states = pd.read_csv(SESSION_DIR / window.session_file)
        snapshot_times = set(states["snapshot_time"].unique())
        node_batch, edge_batch = [], []
        for frame_number, (_, frame) in enumerate(states.groupby("snapshot_time", sort=True), 1):
            graph = sparse_snapshot_to_graph(frame)
            node_batch.append(graph.x.numpy())
            edge_batch.append(graph.pair_attr.numpy())
            if frame_number % 25 == 0:
                samples["graph_nodes"][key].add(np.concatenate(node_batch))
                samples["graph_edges_15nm"][key].add(np.concatenate(edge_batch))
                node_batch, edge_batch = [], []
        if node_batch:
            samples["graph_nodes"][key].add(np.concatenate(node_batch))
            samples["graph_edges_15nm"][key].add(np.concatenate(edge_batch))

        label_path = Path(window.label_file)
        if not label_path.is_absolute():
            label_path = PROJECT_ROOT / label_path
        for chunk in pd.read_csv(label_path, usecols=PAIR_INPUT_COLUMNS, chunksize=chunksize):
            if not chunk["snapshot_time"].isin(snapshot_times).all():
                raise ValueError(f"{label_path.name} contains timestamps outside its session.")
            pairs = prepare_model_inputs(chunk)
            samples["pair_observations_50nm"][key].add(
                pairs[MODEL_FEATURES].to_numpy(dtype=np.float64)
            )
        print(
            f"  rows so far: nodes={samples['graph_nodes'][key].count:,}, "
            f"15nm edges={samples['graph_edges_15nm'][key].count:,}, "
            f"50nm pairs={samples['pair_observations_50nm'][key].count:,}",
            flush=True,
        )
    return samples


def plot_continuous(results: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    maximum_ks = float(results["ks_statistic"].max())
    axis_max = min(1.0, max(0.05, maximum_ks * 1.15))
    titles = {
        "graph_nodes": "GraphSAGE aircraft",
        "graph_edges_15nm": "GraphSAGE 15 NM pairs",
        "pair_observations_50nm": "TFT-related 50 NM pairs",
    }
    for ax, (population, columns) in zip(axes, POPULATIONS.items()):
        features = [feature for feature in columns if feature != "has_cpa"]
        positions = np.arange(len(features))
        for offset, window_id, label in [
            (-0.19, "session_04", "Validation"),
            (0.19, "session_05", "Test"),
        ]:
            subset = results.loc[
                (results["population"] == population) & (results["window_id"] == window_id)
            ].set_index("feature")
            ax.barh(positions + offset, subset.loc[features, "ks_statistic"], height=0.38, label=label)
        ax.set_yticks(positions, features)
        ax.invert_yaxis()
        ax.set_xlim(0, axis_max)
        ax.set_xlabel("KS distance (possible range: 0 to 1)")
        ax.set_title(titles[population])
    axes[0].legend()
    figure.suptitle("Feature distributions: sampled held-out sessions versus training")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figure", type=Path, default=FIGURE_PATH)
    args = parser.parse_args()
    if args.sample_size < 1:
        parser.error("--sample-size must be positive")
    output_paths = [args.output_dir / "feature_drift.csv", args.figure]
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")

    windows = pd.read_csv(DEFAULT_WINDOWS_PATH)
    current = build_drift_windows()
    try:
        pd.testing.assert_frame_equal(windows, current)
    except AssertionError as error:
        raise ValueError("Saved Week 13 windows do not match the current split and sessions.") from error
    heldout = windows.loc[windows["split"] != "train", "window_id"].tolist()
    if heldout != ["session_04", "session_05"]:
        raise ValueError("Expected the saved validation and test windows session_04 and session_05.")

    samples = collect_samples(windows, args.sample_size, args.seed)
    results = pd.DataFrame([
        row
        for population, groups in samples.items()
        for window_id in heldout
        for row in compare_samples(population, window_id, groups["training_reference"], groups[window_id])
    ])
    results["sample_limit"] = args.sample_size
    results["seed"] = args.seed
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_paths[0], index=False)
    plot_continuous(results, output_paths[1])
    print(f"Saved results: {output_paths[0]}")
    print(f"Saved figure: {output_paths[1]}")


if __name__ == "__main__":
    main()
