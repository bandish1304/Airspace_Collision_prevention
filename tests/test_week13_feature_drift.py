import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.evaluation.week13_feature_drift import (
    PrioritySample,
    collect_samples,
    compare_samples,
)
from src.features.build_pipeline import build_pair_features


class FeatureDriftTests(unittest.TestCase):
    def test_continuous_and_binary_shifts(self):
        reference = PrioritySample(["distance", "has_cpa"], 10, 1)
        later = PrioritySample(["distance", "has_cpa"], 10, 2)
        reference.add(np.array([[0, 0], [1, 0], [2, 1], [3, 1]]))
        later.add(np.array([[2, 0], [3, 1], [4, 1], [5, 1]]))
        continuous, binary = compare_samples("pairs", "later", reference, later)
        self.assertAlmostEqual(continuous["ks_statistic"], 0.5)
        self.assertAlmostEqual(continuous["wasserstein_distance"], 2.0)
        self.assertAlmostEqual(binary["binary_rate_change_pp"], 25.0)
        self.assertEqual(binary["reference_population_rows"], 4)

    def test_stream_sample_is_bounded_and_reproducible(self):
        first = PrioritySample(["x"], 5, 42)
        second = PrioritySample(["x"], 5, 42)
        for sample in (first, second):
            sample.add(np.arange(10).reshape(-1, 1))
            sample.add(np.arange(10, 25).reshape(-1, 1))
        self.assertEqual(first.count, 25)
        self.assertEqual(len(first.values), 5)
        np.testing.assert_array_equal(first.values, second.values)
        self.assertTrue(np.all((first.values >= 0) & (first.values < 25)))

    def test_missing_and_invalid_values_are_reported(self):
        reference = PrioritySample(["has_cpa"], 10, 1)
        later = PrioritySample(["has_cpa"], 10, 2)
        reference.add(np.array([[0.0], [1.0]]))
        with self.assertRaisesRegex(ValueError, "No usable observations"):
            compare_samples("pairs", "later", reference, later)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            later.add(np.array([[float("nan")]]))
        later.add(np.array([[2.0]]))
        with self.assertRaisesRegex(ValueError, "only 0 or 1"):
            compare_samples("pairs", "later", reference, later)

    def test_collects_graph_and_pair_populations_by_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            windows = []
            for index, split in enumerate(["train", "train", "validation", "test"], 1):
                timestamp = index * 100
                states = pd.DataFrame({
                    "snapshot_time": [timestamp, timestamp],
                    "time_position": [timestamp, timestamp],
                    "icao24": ["a00001", "a00002"],
                    "latitude": [34.0, 34.01],
                    "longitude": [-118.0, -118.01],
                    "on_ground": [False, False],
                    "velocity": [100.0, 110.0],
                    "true_track": [0.0, 180.0],
                    "baro_altitude": [1000.0, 1200.0],
                    "geo_altitude": [1000.0, 1200.0],
                })
                session_file = f"session_{index}.csv"
                label_path = root / f"pairs_{index}.csv"
                states.to_csv(root / session_file, index=False)
                build_pair_features(states).to_csv(label_path, index=False)
                windows.append({
                    "window_id": f"session_{index:02d}", "split": split,
                    "session_file": session_file, "label_file": str(label_path),
                })
            with patch("src.evaluation.week13_feature_drift.SESSION_DIR", root):
                samples = collect_samples(pd.DataFrame(windows), 100, 42, chunksize=1)
            self.assertEqual(samples["graph_nodes"]["training_reference"].count, 4)
            self.assertEqual(samples["graph_edges_15nm"]["training_reference"].count, 2)
            self.assertEqual(samples["pair_observations_50nm"]["training_reference"].count, 2)
            self.assertEqual(samples["graph_nodes"]["session_03"].count, 2)
            self.assertEqual(samples["graph_edges_15nm"]["session_04"].count, 1)


if __name__ == "__main__":
    unittest.main()
