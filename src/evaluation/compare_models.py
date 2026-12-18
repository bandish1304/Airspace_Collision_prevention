"""Phase 7: evaluate logistic regression and GraphSAGE on the same test pairs."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from src.evaluation.threshold import fit_threshold
from src.features.build_pipeline import build_pair_features
from src.gnn.data import NODE_FEATURES, FeatureScaler
from src.gnn.future_tuning import (
    DEFAULT_MANIFEST_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    PROJECT_ROOT,
    load_graphs,
)
from src.gnn.model import GraphSAGEEdgeClassifier
from src.labeling.label_pairs import label_collision_risk

LOGREG_DIR = "data/processed/future_predictions/"
ALERT_WINDOW_SECONDS = 600
EPISODE_GAP_SECONDS = 30
FORECAST_HORIZON_SECONDS = 60


def graphsage_validation_predictions() -> pd.DataFrame:
    """Score validation with the saved model so its threshold is chosen on validation only."""
    checkpoint = torch.load(MODEL_PATH, weights_only=False)
    config = checkpoint["config"]
    scaler = FeatureScaler()
    scaler.node_mean = checkpoint["scaler"]["node_mean"]
    scaler.node_std = checkpoint["scaler"]["node_std"]
    scaler.pair_mean = checkpoint["scaler"]["pair_mean"]
    scaler.pair_std = checkpoint["scaler"]["pair_std"]
    graphs = scaler.transform(load_graphs("validation"))
    model = GraphSAGEEdgeClassifier(
        node_features=len(NODE_FEATURES),
        pair_features=graphs[0].pair_attr.size(1),
        hidden_channels=config["hidden_channels"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        aggr=config["aggr"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        labels = np.concatenate([g.edge_label.numpy() for g in graphs if g.edge_label.numel()])
        probabilities = np.concatenate(
            [torch.sigmoid(model(g)).numpy() for g in graphs if g.edge_label.numel()]
        )
    return pd.DataFrame({"future_conflict": labels, "probability": probabilities})


def metrics(name: str, test: pd.DataFrame, threshold: float) -> dict:
    y, p = test["future_conflict"], test["probability"]
    flagged = (p >= threshold).astype(int)
    ranked = test.sort_values(
        ["snapshot_time", "probability", "icao24_a", "icao24_b"],
        ascending=[True, False, True, True],
        kind="stable",
    )
    top_k = {
        k: ranked.groupby("snapshot_time", sort=False).head(k)
        for k in (5, 10)
    }
    return {
        "model": name,
        "pairs": len(test),
        "positives": int(y.sum()),
        "threshold": threshold,
        "flagged": int(flagged.sum()),
        "precision": precision_score(y, flagged, zero_division=0),
        "recall": recall_score(y, flagged),
        "f1": f1_score(y, flagged),
        "average_precision": average_precision_score(y, p),
        "recall_at_5": top_k[5]["future_conflict"].sum() / y.sum(),
        "precision_at_5": top_k[5]["future_conflict"].sum() / len(top_k[5]),
        "recall_at_10": top_k[10]["future_conflict"].sum() / y.sum(),
        "precision_at_10": top_k[10]["future_conflict"].sum() / len(top_k[10]),
    }


def add_pair_keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    pairs = np.sort(frame[["icao24_a", "icao24_b"]].astype(str).to_numpy(), axis=1)
    frame["pair_a"], frame["pair_b"] = pairs[:, 0], pairs[:, 1]
    return frame


def observed_conflict_onsets(candidate_pairs: set[tuple[str, str]]) -> pd.DataFrame:
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    test_session = manifest.loc[manifest["split"].eq("test"), "session_file"]
    if len(test_session) != 1:
        raise ValueError(f"Expected one test session, found {len(test_session)}.")
    state_name = test_session.iloc[0].replace("_future_labels", "")
    states_path = PROJECT_ROOT / "data" / "processed" / "cleaned_states" / state_name
    states = pd.read_csv(states_path)
    observed = label_collision_risk(build_pair_features(states))
    observed = observed.loc[
        observed["collision_risk"].eq(1),
        ["snapshot_time", "icao24_a", "icao24_b"],
    ]
    observed = add_pair_keys(observed).sort_values(
        ["pair_a", "pair_b", "snapshot_time"], kind="stable"
    )
    keys = ["pair_a", "pair_b"]
    observed["episode"] = (
        observed.groupby(keys)["snapshot_time"]
        .diff()
        .gt(EPISODE_GAP_SECONDS)
        .fillna(True)
        .groupby([observed[key] for key in keys])
        .cumsum()
    )
    onsets = (
        observed.groupby([*keys, "episode"], as_index=False)["snapshot_time"]
        .min()
        .rename(columns={"snapshot_time": "onset_time"})
    )
    return onsets.loc[pd.MultiIndex.from_frame(onsets[keys]).isin(candidate_pairs)]


def traffic_counts(test_snapshots: pd.Series) -> pd.Series:
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    test_session = manifest.loc[manifest["split"].eq("test"), "session_file"]
    if len(test_session) != 1:
        raise ValueError(f"Expected one test session, found {len(test_session)}.")
    state_name = test_session.iloc[0].replace("_future_labels", "")
    states_path = PROJECT_ROOT / "data" / "processed" / "cleaned_states" / state_name
    states = pd.read_csv(states_path, usecols=["snapshot_time", "icao24"])
    counts = states.groupby("snapshot_time")["icao24"].nunique().rename("aircraft_count")
    selected = counts.reindex(test_snapshots.unique())
    if selected.isna().any():
        raise ValueError("Some test prediction snapshots have no traffic count.")
    return selected


def traffic_condition_metrics(
    name: str,
    test: pd.DataFrame,
    threshold: float,
    counts: pd.Series,
    median: float,
) -> list[dict]:
    scored = test.join(counts, on="snapshot_time")
    if scored["aircraft_count"].isna().any():
        raise ValueError("Some test prediction snapshots have no traffic count.")
    scored["traffic_condition"] = np.where(
        scored["aircraft_count"].le(median), "Low traffic", "High traffic"
    )
    results = []
    for condition, group in scored.groupby("traffic_condition", sort=False):
        y, p = group["future_conflict"], group["probability"]
        flagged = p.ge(threshold).astype(int)
        results.append(
            {
                "model": name,
                "traffic_condition": condition,
                "snapshots": int(group["snapshot_time"].nunique()),
                "median_split_aircraft_count": median,
                "pairs": len(group),
                "positives": int(y.sum()),
                "precision": precision_score(y, flagged, zero_division=0),
                "recall": recall_score(y, flagged, zero_division=0),
                "f1": f1_score(y, flagged, zero_division=0),
                "average_precision": average_precision_score(y, p),
            }
        )
    return results


def alert_event_metrics(
    name: str,
    test: pd.DataFrame,
    threshold: float,
    onsets: pd.DataFrame,
) -> tuple[dict, list[dict]]:
    alerts = add_pair_keys(test.loc[test["probability"].ge(threshold)])
    alerts = alerts.sort_values(
        ["pair_a", "pair_b", "snapshot_time"], kind="stable"
    )
    keys = ["pair_a", "pair_b"]
    alerts["episode"] = (
        alerts.groupby(keys)["snapshot_time"]
        .diff()
        .gt(EPISODE_GAP_SECONDS)
        .fillna(True)
        .groupby([alerts[key] for key in keys])
        .cumsum()
    )
    alert_episodes = (
        alerts.groupby([*keys, "episode"], as_index=False)
        .agg(first_alert=("snapshot_time", "min"), has_positive_label=("future_conflict", "max"))
    )
    false_positives = alert_episodes.loc[alert_episodes["has_positive_label"].eq(0)].copy()

    start = int(test["snapshot_time"].min())
    end = int(test["snapshot_time"].max())
    window_count = (end - start) // ALERT_WINDOW_SECONDS + 1
    false_positives["window"] = (
        (false_positives["first_alert"] - start) // ALERT_WINDOW_SECONDS
    ).astype(int)
    counts = false_positives.groupby("window").size().reindex(
        range(window_count), fill_value=0
    )
    window_rows = [
        {
            "model": name,
            "window": index + 1,
            "window_start_seconds_from_test_start": index * ALERT_WINDOW_SECONDS,
            "false_positive_alert_episodes": int(count),
        }
        for index, count in counts.items()
    ]

    positive_alerts = alerts.loc[alerts["future_conflict"].eq(1)]
    event_alerts = positive_alerts.merge(onsets, on=keys, how="inner")
    event_alerts = event_alerts.loc[
        event_alerts["onset_time"].gt(event_alerts["snapshot_time"])
        & (event_alerts["onset_time"] - event_alerts["snapshot_time"]).le(
            FORECAST_HORIZON_SECONDS
        )
    ]
    event_alerts = event_alerts.sort_values(
        ["pair_a", "pair_b", "snapshot_time", "onset_time"], kind="stable"
    ).drop_duplicates([*keys, "snapshot_time"], keep="first")
    detections = (
        event_alerts.assign(
            lead_time=event_alerts["onset_time"] - event_alerts["snapshot_time"]
        )
        .groupby([*keys, "onset_time"], as_index=False)["lead_time"]
        .max()
    )
    total_events = len(onsets)
    summary = {
        "model": name,
        "false_positive_alert_episodes": int(len(false_positives)),
        "ten_minute_windows": window_count,
        "false_positives_per_ten_minute_window": len(false_positives) / window_count,
        "observed_conflict_episodes": total_events,
        "detected_conflict_episodes": len(detections),
        "average_lead_time_seconds": (
            float(detections["lead_time"].mean()) if not detections.empty else np.nan
        ),
    }
    return summary, window_rows


def main() -> None:
    validation = graphsage_validation_predictions()
    threshold = fit_threshold(validation["future_conflict"].to_numpy(), validation["probability"].to_numpy())
    (OUTPUT_DIR / "graphsage_threshold.json").write_text(
        json.dumps({"threshold": threshold, "chosen_on": "validation"})
    )
    rows = [
        ("Logistic regression (6 features)", LOGREG_DIR + "logreg_test_predictions.csv",
         json.loads(open(LOGREG_DIR + "logreg_threshold.json").read())["threshold"]),
        ("Logistic regression (4 features, reference)", LOGREG_DIR + "logreg_no_distance_test_predictions.csv",
         json.loads(open(LOGREG_DIR + "logreg_no_distance_threshold.json").read())["threshold"]),
        ("GraphSAGE", str(OUTPUT_DIR / "test_predictions.csv"), threshold),
    ]
    table = pd.DataFrame([metrics(n, pd.read_csv(path), t) for n, path, t in rows])
    table.to_csv(OUTPUT_DIR / "test_comparison.csv", index=False)
    print(table.round(4).to_string(index=False))
    traffic_counts_by_snapshot = traffic_counts(pd.read_csv(rows[0][1])["snapshot_time"])
    median_traffic = float(traffic_counts_by_snapshot.median())
    traffic_rows = []
    for name, path, model_threshold in rows:
        predictions = pd.read_csv(path)
        traffic_rows.extend(
            traffic_condition_metrics(
                name,
                predictions,
                model_threshold,
                traffic_counts_by_snapshot,
                median_traffic,
            )
        )
    traffic_table = pd.DataFrame(traffic_rows)
    traffic_table.to_csv(OUTPUT_DIR / "test_traffic_condition_metrics.csv", index=False)
    print(f"Test snapshot median traffic: {median_traffic:g} aircraft")
    print(traffic_table.round(4).to_string(index=False))
    print("Finding observed conflict onsets in test-session state data...")
    model_predictions = pd.read_csv(rows[0][1])
    candidate_pairs = set(
        map(
            tuple,
            np.sort(
                model_predictions[["icao24_a", "icao24_b"]].astype(str).to_numpy(),
                axis=1,
            ),
        )
    )
    onsets = observed_conflict_onsets(candidate_pairs)
    event_summaries, window_rows = [], []
    for name, path, model_threshold in rows:
        summary, windows = alert_event_metrics(
            name, pd.read_csv(path), model_threshold, onsets
        )
        event_summaries.append(summary)
        window_rows.extend(windows)
    event_table = pd.DataFrame(event_summaries)
    event_table.to_csv(OUTPUT_DIR / "test_alert_event_metrics.csv", index=False)
    pd.DataFrame(window_rows).to_csv(
        OUTPUT_DIR / "test_false_positives_by_window.csv", index=False
    )
    print(event_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
