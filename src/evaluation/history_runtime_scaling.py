"""Compare saved-model runtime on identical synthetic traffic histories."""

from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_info, threadpool_limits

from src.evaluation.benchmark_scaling import synthetic_snapshot
from src.evaluation.controlled_runtime import load_models
from src.evaluation.future_label_splits import PROJECT_ROOT
from src.evaluation.history_runtime import (
    MODELS, load_history_model, prepare_inputs, score_pipeline,
)
from src.evaluation.week10_test_set import PAIR_KEY, sha256
from src.features.model_inputs import MODEL_FEATURES
from src.gnn.data import sparse_snapshot_to_graph

OUTPUT = PROJECT_ROOT / "experiments" / "eda" / "history_runtime" / "synthetic_scaling.json"
COUNTS = (100, 250, 500, 1000)
REPEATS = 3


def synthetic_history(count):
    """Make 30 one-second frames using straight-line horizontal motion."""
    latest = synthetic_snapshot(count, 42 + count)
    last_time = int(latest["snapshot_time"].iloc[0])
    heading = np.radians(latest["true_track"].to_numpy())
    north = latest["velocity"].to_numpy() * np.cos(heading)
    east = latest["velocity"].to_numpy() * np.sin(heading)
    frames = []
    for offset in range(29, -1, -1):
        frame = latest.copy()
        frame["latitude"] -= north * offset / 111_320.0
        frame["longitude"] -= east * offset / (111_320.0 * np.cos(np.radians(latest["latitude"])))
        frame["snapshot_time"] = last_time - offset
        frame["time_position"] = last_time - offset
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def synthetic_cases(last_snapshot):
    graph = sparse_snapshot_to_graph(last_snapshot)
    lateral = graph.pair_attr[:, MODEL_FEATURES.index("lateral_distance_nm")].numpy()
    vertical = graph.pair_attr[:, MODEL_FEATURES.index("vertical_separation_m")].numpy()
    outside = (lateral > 5.0) | (vertical > 304.8)
    pairs = np.asarray(graph.pair_ids)[outside]
    if not len(pairs):
        raise ValueError("Synthetic snapshot has no eligible candidate pairs.")
    cases = pd.DataFrame(pairs, columns=["icao24_a", "icao24_b"])
    cases["snapshot_time"] = graph.snapshot_time
    cases[["icao24_a", "icao24_b"]] = np.sort(cases[["icao24_a", "icao24_b"]].to_numpy(), axis=1)
    cases = cases.sort_values(PAIR_KEY).reset_index(drop=True)
    if cases.duplicated(PAIR_KEY).any():
        raise ValueError("Duplicate synthetic candidate pairs.")
    return cases, graph.num_nodes, graph.edge_index.shape[1] // 2


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}.")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        print("Preparing model setup...", flush=True)
        warm_states = synthetic_history(COUNTS[0])
        warm_groups = warm_states.groupby("snapshot_time", sort=True)
        warm_times = sorted(warm_groups.groups)
        warm_cases, _, _ = synthetic_cases(warm_groups.get_group(warm_times[-1]))
        warm_codes = np.array(sorted(warm_states["icao24"].unique()))
        warm_index = {icao: code for code, icao in enumerate(warm_codes)}
        warm_frame, warm_windows = prepare_inputs(
            "TFT", warm_cases, warm_groups, warm_times, warm_codes, warm_index, "synthetic"
        )
        models = load_models(warm_windows)
        history_model, history_scaler = load_history_model()
        for name in MODELS:
            frame, windows = prepare_inputs(
                name, warm_cases, warm_groups, warm_times, warm_codes, warm_index, "synthetic"
            )
            score_pipeline(name, frame, windows, warm_groups, models, history_model, history_scaler)
        del warm_states, warm_groups, warm_frame, warm_windows, frame, windows

        rows = []
        for count in COUNTS:
            states = synthetic_history(count)
            groups = states.groupby("snapshot_time", sort=True)
            times = sorted(groups.groups)
            cases, nodes, edges = synthetic_cases(groups.get_group(times[-1]))
            codes = np.array(sorted(states["icao24"].unique()))
            code_by_icao = {icao: code for code, icao in enumerate(codes)}
            references = {}
            for repeat in range(1, REPEATS + 1):
                order = MODELS[(repeat - 1) % len(MODELS):] + MODELS[:(repeat - 1) % len(MODELS)]
                for name in order:
                    started = time.perf_counter()
                    frame, windows = prepare_inputs(name, cases, groups, times, codes, code_by_icao, "synthetic")
                    preparation = time.perf_counter() - started
                    started = time.perf_counter()
                    scores = score_pipeline(name, frame, windows, groups, models, history_model, history_scaler)
                    scoring = time.perf_counter() - started
                    if name in references and not np.allclose(scores, references[name], rtol=0, atol=1e-6):
                        raise ValueError(f"{name} synthetic scores changed between repetitions.")
                    references[name] = scores
                    rows.append({
                        "aircraft": nodes, "graph_edges": edges, "candidate_pairs": len(cases),
                        "repeat": repeat, "model": name, "preparation_seconds": preparation,
                        "scoring_seconds": scoring, "total_seconds": preparation + scoring,
                    })
                    print(f"{nodes} aircraft, repeat {repeat}, {name}: {preparation + scoring:.2f}s", flush=True)
                    del frame, windows
        result = pd.DataFrame(rows)
        summary = result.groupby(["aircraft", "model"], sort=True).agg(
            graph_edges=("graph_edges", "first"),
            candidate_pairs=("candidate_pairs", "first"),
            mean_seconds=("total_seconds", "mean"),
            std_seconds=("total_seconds", "std"),
        ).reset_index()
        report = {
            "scope": "One current synthetic snapshot and 29 preceding one-second snapshots. Timed from in-memory states to scores on identical predefined 15 NM outside-proximity cases. Includes model-specific pair/history preparation, graph construction for GraphSAGE, and scoring; excludes input generation, initial candidate selection, model loading and warmup.",
            "limitations": "Synthetic uniform traffic and constant-velocity straight-line trajectories, not real aviation data. No ground-truth onset labels or predictive accuracy are measured. History is rebuilt from scratch, not maintained incrementally. The pipelines use the existing 50 NM pair-observation generator and do not establish deployment latency or sparse-graph advantage.",
            "repeats": REPEATS, "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                                              "torch_threads": torch.get_num_threads(), "threadpools": threadpool_info()},
            "versions": {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__},
            "source_sha256": {path.name: sha256(path) for path in (
                PROJECT_ROOT / "src" / "evaluation" / "history_runtime.py",
                PROJECT_ROOT / "src" / "evaluation" / "history_runtime_scaling.py",
            )},
            "runs": rows, "summary": summary.to_dict(orient="records"),
        }
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(summary.to_string(index=False), flush=True)
        print(f"Saved {OUTPUT}", flush=True)


if __name__ == "__main__":
    run()
