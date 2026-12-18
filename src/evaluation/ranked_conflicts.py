"""Create a ranked, separation-enriched conflict list from saved test scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.compare_models import LOGREG_DIR
from src.evaluation.future_label_splits import DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.gnn.future_tuning import OUTPUT_DIR

PREDICTION_FILES = {
    "Logistic regression": Path(LOGREG_DIR) / "logreg_test_predictions.csv",
    "GraphSAGE": OUTPUT_DIR / "test_predictions.csv",
}
FEATURE_COLUMNS = [
    "snapshot_time",
    "icao24_a",
    "icao24_b",
    "lateral_distance_nm",
    "vertical_separation_m",
]


def _with_pair_keys(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    ids = result[["icao24_a", "icao24_b"]].astype(str).apply(
        lambda column: column.str.lower()
    ).to_numpy()
    pairs = np.sort(ids, axis=1)
    result["pair_a"], result["pair_b"] = pairs[:, 0], pairs[:, 1]
    return result


def rank_candidate_pairs(
    predictions: pd.DataFrame,
    current_features: pd.DataFrame,
    model_name: str,
) -> pd.DataFrame:
    """Rank scored pairs per snapshot and attach current separation and outcome."""
    prediction_keys = _with_pair_keys(predictions)
    feature_keys = _with_pair_keys(current_features[FEATURE_COLUMNS])
    keys = ["snapshot_time", "pair_a", "pair_b"]
    if feature_keys.duplicated(keys).any():
        raise ValueError("Current pair features contain duplicate snapshot/pair rows.")
    features = feature_keys[
        [*keys, "lateral_distance_nm", "vertical_separation_m"]
    ]
    ranked = prediction_keys.merge(
        features, on=keys, how="left", validate="one_to_one", indicator=True
    )
    if not ranked["_merge"].eq("both").all():
        missing = int(ranked["_merge"].ne("both").sum())
        raise ValueError(f"Current separation is missing for {missing} scored pairs.")
    ranked = ranked.drop(columns="_merge")
    ranked["vertical_separation_ft"] = ranked["vertical_separation_m"] / 0.3048
    ranked = ranked.sort_values(
        ["snapshot_time", "probability", "pair_a", "pair_b"],
        ascending=[True, False, True, True],
        kind="stable",
    )
    ranked["rank"] = ranked.groupby("snapshot_time", sort=False).cumcount() + 1
    ranked = ranked.rename(
        columns={
            "probability": "predicted_conflict_probability",
            "future_conflict": "actual_future_conflict_within_60s",
            "lateral_distance_nm": "current_lateral_separation_nm",
            "vertical_separation_ft": "current_vertical_separation_ft",
        }
    )
    ranked["model"] = model_name
    return ranked[
        [
            "model",
            "snapshot_time",
            "rank",
            "icao24_a",
            "icao24_b",
            "predicted_conflict_probability",
            "current_lateral_separation_nm",
            "current_vertical_separation_ft",
            "actual_future_conflict_within_60s",
        ]
    ]


def main() -> None:
    manifest = pd.read_csv(DEFAULT_MANIFEST_PATH)
    test_row = manifest.loc[manifest["split"].eq("test")]
    if len(test_row) != 1:
        raise ValueError(f"Expected one test label session, found {len(test_row)}.")
    label_path = PROJECT_ROOT / test_row.iloc[0]["label_file"]
    features = pd.read_csv(label_path, usecols=FEATURE_COLUMNS)
    ranked_models = []
    for model_name, path in PREDICTION_FILES.items():
        predictions = pd.read_csv(path)
        ranked_models.append(rank_candidate_pairs(predictions, features, model_name))

    ranked = pd.concat(ranked_models, ignore_index=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(OUTPUT_DIR / "ranked_test_pairs.csv", index=False)
    example_snapshot = (
        ranked_models[0]
        .groupby("snapshot_time")["actual_future_conflict_within_60s"]
        .sum()
        .rename("positive_count")
        .reset_index()
        .sort_values(["positive_count", "snapshot_time"], ascending=[False, True])
        .iloc[0]["snapshot_time"]
    )
    example = ranked.loc[
        ranked["snapshot_time"].eq(example_snapshot) & ranked["rank"].le(10)
    ]
    example.to_csv(OUTPUT_DIR / "ranked_test_example.csv", index=False)
    print(f"Example snapshot: {int(example_snapshot)}")
    print(example.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
