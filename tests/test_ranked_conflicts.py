import unittest

import pandas as pd

from src.evaluation.ranked_conflicts import rank_candidate_pairs


class TestRankCandidatePairs(unittest.TestCase):
    def test_ranks_within_snapshot_and_joins_unordered_pair_features(self) -> None:
        predictions = pd.DataFrame(
            [
                (100, "b", "a", 0, 0.8),
                (100, "c", "a", 1, 0.8),
            ],
            columns=[
                "snapshot_time",
                "icao24_a",
                "icao24_b",
                "future_conflict",
                "probability",
            ],
        )
        features = pd.DataFrame(
            [
                (100, "a", "b", 2.0, 304.8),
                (100, "a", "c", 3.0, 609.6),
            ],
            columns=[
                "snapshot_time",
                "icao24_a",
                "icao24_b",
                "lateral_distance_nm",
                "vertical_separation_m",
            ],
        )

        ranked = rank_candidate_pairs(predictions, features, "model")

        self.assertEqual(ranked["rank"].tolist(), [1, 2])
        self.assertEqual(ranked["current_lateral_separation_nm"].tolist(), [2.0, 3.0])
        self.assertEqual(ranked["current_vertical_separation_ft"].tolist(), [1000, 2000])
        self.assertEqual(ranked["actual_future_conflict_within_60s"].tolist(), [0, 1])

    def test_missing_current_separation_is_an_error(self) -> None:
        predictions = pd.DataFrame(
            [(100, "a", "b", 0, 0.8)],
            columns=[
                "snapshot_time",
                "icao24_a",
                "icao24_b",
                "future_conflict",
                "probability",
            ],
        )
        features = pd.DataFrame(
            columns=[
                "snapshot_time",
                "icao24_a",
                "icao24_b",
                "lateral_distance_nm",
                "vertical_separation_m",
            ]
        )

        with self.assertRaisesRegex(ValueError, "Current separation is missing"):
            rank_candidate_pairs(predictions, features, "model")


if __name__ == "__main__":
    unittest.main()
