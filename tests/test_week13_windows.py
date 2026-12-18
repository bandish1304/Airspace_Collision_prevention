import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation.week13_windows import build_drift_windows


class DriftWindowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest_path = self.root / "manifest.csv"
        self.assignment_path = self.root / "assignment.csv"
        self.sessions = self.root / "sessions"
        self.sessions.mkdir()

    def write_inputs(self, sessions):
        manifest, assignments = [], []
        for name, split, times, positive, negative in sessions:
            pd.DataFrame({"snapshot_time": times}).to_csv(
                self.sessions / f"{name}.csv", index=False
            )
            label_file = self.root / f"{name}_labels.csv"
            label_file.touch()
            assignments.extend({"snapshot_time": t, "part": split} for t in set(times))
            manifest.append({
                "session_file": f"{name}_future_labels.csv",
                "label_file": str(label_file),
                "split": split,
                "positive": positive,
                "negative": negative,
            })
        pd.DataFrame(manifest).to_csv(self.manifest_path, index=False)
        pd.DataFrame(assignments).to_csv(self.assignment_path, index=False)

    def build(self):
        return build_drift_windows(self.manifest_path, self.assignment_path, self.sessions)

    def test_orders_windows_and_selects_earliest_heldout_baseline(self):
        self.write_inputs([
            ("test", "test", [40, 41], 1, 3),
            ("train_b", "train", [20, 21], 2, 4),
            ("validation", "validation", [30, 31], 1, 2),
            ("train_a", "train", [10, 11, 11], 1, 9),
        ])
        windows = self.build()
        self.assertEqual(windows["session_file"].tolist(),
                         ["train_a.csv", "train_b.csv", "validation.csv", "test.csv"])
        self.assertEqual(windows["role"].tolist(),
                         ["reference_member", "reference_member", "performance_baseline", "later_evaluation"])
        self.assertEqual(windows["snapshot_count"].tolist(), [2, 2, 2, 2])
        self.assertEqual(windows["start_timestamp"].tolist(), [10, 20, 30, 40])

    def test_rejects_sessions_with_mismatched_assignments(self):
        self.write_inputs([
            ("train", "train", [10, 11], 1, 1),
            ("validation", "validation", [20], 1, 1),
            ("test", "test", [30], 1, 1),
        ])
        assignment = pd.read_csv(self.assignment_path)
        assignment.loc[assignment["snapshot_time"].eq(11), "part"] = "test"
        assignment.to_csv(self.assignment_path, index=False)
        with self.assertRaisesRegex(ValueError, "saved frame split"):
            self.build()

    def test_rejects_overlapping_session_intervals(self):
        self.write_inputs([
            ("train", "train", [10, 12], 1, 1),
            ("validation", "validation", [11], 1, 1),
            ("test", "test", [30], 1, 1),
        ])
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.build()

    def test_rejects_unlabeled_heldout_session(self):
        self.write_inputs([
            ("train", "train", [10], 1, 1),
            ("validation", "validation", [20], 0, 0),
            ("test", "test", [30], 1, 1),
        ])
        with self.assertRaisesRegex(ValueError, "no known future labels"):
            self.build()

    def test_rejects_missing_label_file(self):
        self.write_inputs([
            ("train", "train", [10], 1, 1),
            ("validation", "validation", [20], 1, 1),
            ("test", "test", [30], 1, 1),
        ])
        (self.root / "validation_labels.csv").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Future-label file"):
            self.build()


if __name__ == "__main__":
    unittest.main()
