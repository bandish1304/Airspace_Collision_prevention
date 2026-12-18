"""Define session-based chronological windows for the Week 13 drift study."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.evaluation.future_label_splits import DEFAULT_MANIFEST_PATH, PROJECT_ROOT
from src.evaluation.splits import DEFAULT_OUTPUT_PATH, PARTS
from src.features.sequence_splits import SESSION_DIR

DEFAULT_WINDOWS_PATH = PROJECT_ROOT / "experiments" / "eda" / "week13_drift_windows.csv"


def build_drift_windows(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    assignment_path: Path = DEFAULT_OUTPUT_PATH,
    session_dir: Path = SESSION_DIR,
) -> pd.DataFrame:
    """Define one window per session, reusing the existing model split."""
    manifest = pd.read_csv(manifest_path)
    required = {"session_file", "label_file", "split", "positive", "negative"}
    missing = required.difference(manifest.columns)
    if missing:
        raise ValueError(f"Split manifest is missing columns: {sorted(missing)}.")
    if manifest.empty or manifest[["session_file", "label_file"]].isna().any().any():
        raise ValueError("Split manifest must contain named sessions and label files.")
    if manifest["session_file"].duplicated().any():
        raise ValueError("Split manifest contains duplicate sessions.")
    if not manifest["split"].isin(PARTS).all():
        raise ValueError("Split manifest contains an invalid split.")

    assignment = pd.read_csv(assignment_path, usecols=["snapshot_time", "part"])
    if assignment["snapshot_time"].isna().any() or assignment["snapshot_time"].duplicated().any():
        raise ValueError("Frame assignments contain missing or duplicate timestamps.")
    lookup = assignment.set_index("snapshot_time")["part"]
    records = []
    suffix = "_future_labels.csv"
    for row in manifest.itertuples(index=False):
        if not row.session_file.endswith(suffix):
            raise ValueError(f"Unexpected future-label session name: {row.session_file}")
        label_path = Path(row.label_file)
        if not label_path.is_absolute():
            label_path = PROJECT_ROOT / label_path
        if not label_path.is_file():
            raise FileNotFoundError(f"Future-label file not found: {label_path}")
        session_name = row.session_file.removesuffix(suffix) + ".csv"
        session_path = session_dir / session_name
        if not session_path.is_file():
            raise FileNotFoundError(f"Session file not found: {session_path}")
        times = pd.to_numeric(
            pd.read_csv(session_path, usecols=["snapshot_time"])["snapshot_time"],
            errors="raise",
        )
        if times.empty or times.isna().any() or not (times == times.astype("int64")).all():
            raise ValueError(f"{session_name} contains missing or invalid timestamps.")
        times = times.astype("int64").drop_duplicates().sort_values()
        parts = times.map(lookup)
        if parts.isna().any() or not parts.eq(row.split).all():
            raise ValueError(f"{session_name} does not match the saved frame split.")
        positive, negative = row.positive, row.negative
        if (pd.isna(positive) or pd.isna(negative)
                or positive < 0 or negative < 0
                or positive != int(positive) or negative != int(negative)):
            raise ValueError(f"{session_name} has invalid label counts.")
        positive, negative = int(positive), int(negative)
        if row.split != "train" and positive + negative == 0:
            raise ValueError(f"{session_name} has no known future labels.")
        start, end = int(times.iloc[0]), int(times.iloc[-1])
        records.append(
            {
                "session_file": session_name,
                "split": row.split,
                "start_timestamp": start,
                "end_timestamp": end,
                "start_utc": pd.to_datetime(start, unit="s", utc=True).isoformat(),
                "end_utc": pd.to_datetime(end, unit="s", utc=True).isoformat(),
                "snapshot_count": len(times),
                "future_positive_rows": positive,
                "future_negative_rows": negative,
                "label_file": row.label_file,
            }
        )

    windows = pd.DataFrame(records).sort_values("start_timestamp").reset_index(drop=True)
    if set(windows["split"]) != set(PARTS):
        raise ValueError("Windows must contain train, validation, and test sessions.")
    if (windows["start_timestamp"].iloc[1:].to_numpy()
            <= windows["end_timestamp"].iloc[:-1].to_numpy()).any():
        raise ValueError("Session windows overlap in time.")
    split_order = windows["split"].map({"train": 0, "validation": 1, "test": 2})
    if not split_order.is_monotonic_increasing:
        raise ValueError("Training, validation, and test sessions are not chronological.")
    windows.insert(0, "window_id", [f"session_{i:02d}" for i in range(1, len(windows) + 1)])
    windows["role"] = "reference_member"
    heldout = windows.index[windows["split"] != "train"]
    windows.loc[heldout, "role"] = "later_evaluation"
    windows.loc[heldout[0], "role"] = "performance_baseline"
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--assignment", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--session-dir", type=Path, default=SESSION_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_WINDOWS_PATH)
    args = parser.parse_args()
    windows = build_drift_windows(args.manifest, args.assignment, args.session_dir)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing window manifest: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    windows.to_csv(args.output, index=False)
    print(windows.to_string(index=False))
    print(f"Saved chronological windows: {args.output}")


if __name__ == "__main__":
    main()
