import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.evaluation.week13_position_risk import choose_snapshots, plot_snapshots, prepare_plot_data


def example_snapshot():
    return pd.DataFrame({
        "snapshot_time": [600, 600, 600],
        "time_position": [600, 600, 600],
        "icao24": ["a00001", "b00002", "c00003"],
        "latitude": [34.0, 34.01, 34.02],
        "longitude": [-118.0, -118.01, -118.02],
        "on_ground": [False, False, False],
        "velocity": [100.0, 110.0, 90.0],
        "true_track": [0.0, 180.0, 90.0],
        "baro_altitude": [1000.0, 1200.0, 1300.0],
        "geo_altitude": [1000.0, 1200.0, 1300.0],
    })


def example_scores():
    return pd.DataFrame({
        "snapshot_time": [600, 600],
        "icao24_a": ["a00001", "a00001"],
        "icao24_b": ["b00002", "c00003"],
        "probability": [0.9, 0.3],
    })


class PositionRiskTests(unittest.TestCase):
    def test_selects_first_middle_and_last_with_earlier_tie(self):
        self.assertEqual(
            choose_snapshots(pd.Series([0, 350, 601, 599, 850, 1200]), 0, 1200),
            [350, 599, 850],
        )
        with self.assertRaisesRegex(ValueError, "window bounds"):
            choose_snapshots(pd.Series([1201]), 0, 1200)
        with self.assertRaisesRegex(ValueError, "fewer than three"):
            choose_snapshots(pd.Series([0, 599, 601, 1200]), 0, 1200)

    def test_plots_all_and_only_pairs_at_or_above_threshold(self):
        nodes, pairs = prepare_plot_data(example_snapshot(), example_scores(), 0.9)
        self.assertEqual(len(nodes), 3)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0]["pair_b"], "b00002")
        _, empty = prepare_plot_data(example_snapshot(), example_scores(), 1.0)
        self.assertTrue(empty.empty)

    def test_rejects_missing_positions_invalid_scores_and_duplicate_pairs(self):
        scores = example_scores()
        scores.loc[0, "icao24_b"] = "d00004"
        with self.assertRaisesRegex(ValueError, "no usable aircraft position"):
            prepare_plot_data(example_snapshot(), scores, 0.9)
        scores = example_scores()
        scores.loc[0, "probability"] = 1.5
        with self.assertRaisesRegex(ValueError, "finite probabilities"):
            prepare_plot_data(example_snapshot(), scores, 0.9)
        scores = example_scores()
        duplicate = scores.iloc[[0]].copy()
        duplicate[["icao24_a", "icao24_b"]] = duplicate[["icao24_b", "icao24_a"]].to_numpy()
        with self.assertRaisesRegex(ValueError, "duplicate or self-pair"):
            prepare_plot_data(example_snapshot(), pd.concat([scores, duplicate]), 0.9)

    def test_rejects_different_snapshot_times(self):
        scores = example_scores()
        scores["snapshot_time"] = 601
        with self.assertRaisesRegex(ValueError, "same snapshot"):
            prepare_plot_data(example_snapshot(), scores, 0.9)

    def test_plot_handles_a_snapshot_without_flagged_pairs(self):
        nodes, pairs = prepare_plot_data(example_snapshot(), example_scores(), 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "figure.png"
            plot_snapshots([(600, nodes, pairs, 2)] * 3, 1.0, "start", "end", path)
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
