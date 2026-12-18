import unittest

import pandas as pd

from src.evaluation.tft_onset_evaluation import select_onset_windows


class TFTOnsetEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.predictions = pd.DataFrame([
            (100, "aaaaaa", "bbbbbb", 0, 0, 0.9),
            (110, "aaaaaa", "bbbbbb", 1, 1, 0.8),
            (120, "aaaaaa", "bbbbbb", 0, 1, 0.2),
            (130, "aaaaaa", "bbbbbb", 0, 0, 0.1),
            (140, "aaaaaa", "bbbbbb", 0, 0, 0.3),
        ], columns=["snapshot_time", "icao24_a", "icao24_b", "tft_y_now", "tft_y_future", "probability"])
        self.labels = pd.DataFrame([
            (100, "bbbbbb", "aaaaaa", 4.0, 400.0, 1, "positive"),
            (110, "bbbbbb", "aaaaaa", 5.0, 304.8, None, "ongoing_excluded"),
            (120, "bbbbbb", "aaaaaa", 6.0, 100.0, 0, "negative"),
            (130, "bbbbbb", "aaaaaa", 4.0, 500.0, None, "unknown_incomplete_followup"),
            (140, "bbbbbb", "aaaaaa", 5.0, 305.0, 0, "negative"),
        ], columns=["snapshot_time", "icao24_a", "icao24_b", "lateral_distance_nm",
                    "vertical_separation_m", "future_conflict", "future_conflict_status"])

    def test_selects_only_outside_known_onset_targets_and_audits(self):
        selected, audit = select_onset_windows(self.predictions, self.labels)
        self.assertEqual(selected["snapshot_time"].tolist(), [100, 120, 140])
        self.assertEqual(selected["future_conflict"].tolist(), [1, 0, 0])
        self.assertEqual(audit["status_counts"]["ongoing_excluded"], 1)
        self.assertEqual(audit["status_counts"]["unknown_incomplete_followup"], 1)
        self.assertEqual(audit["tft_original_target_disagreements"], 2)

    def test_rejects_mismatched_current_risk(self):
        self.predictions.loc[1, "tft_y_now"] = 0
        with self.assertRaisesRegex(ValueError, "current-risk"):
            select_onset_windows(self.predictions, self.labels)

    def test_rejects_missing_or_inconsistent_labels(self):
        with self.assertRaisesRegex(ValueError, "no matching onset label"):
            select_onset_windows(self.predictions, self.labels.iloc[:-1])
        self.labels.loc[0, "future_conflict"] = 0
        with self.assertRaisesRegex(ValueError, "disagree with status"):
            select_onset_windows(self.predictions, self.labels)


if __name__ == "__main__":
    unittest.main()
