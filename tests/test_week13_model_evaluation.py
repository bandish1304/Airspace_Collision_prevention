import unittest

import pandas as pd

from src.evaluation.week13_model_evaluation import evaluate_window, validate_predictions


class ModelEvaluationTests(unittest.TestCase):
    def test_models_use_same_shared_target_and_fixed_thresholds(self):
        aligned = pd.DataFrame({
            "snapshot_time": [1, 1, 2, 2],
            "future_conflict": [1, 0, 1, 0],
            "tft_y_future": [0, 1, 1, 0],
            "gnn_probability": [0.8, 0.6, 0.4, 0.1],
            "tft_probability": [0.9, 0.3, 0.8, 0.2],
        })
        rows = evaluate_window(
            aligned, "session_04", "validation",
            {"GraphSAGE (tuned)": 0.5, "TFT (tuned)": 0.5},
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["pairs"] == 4 and row["positives"] == 2 for row in rows))
        self.assertEqual(rows[0]["true_positives"], 1)
        self.assertEqual(rows[0]["false_positives"], 1)
        self.assertEqual(rows[1]["true_positives"], 2)
        self.assertEqual(rows[1]["false_positives"], 0)
        self.assertEqual(rows[0]["snapshots"], 2)

    def test_rejects_missing_nonbinary_and_invalid_scores(self):
        frame = pd.DataFrame({
            "snapshot_time": [1, 2],
            "icao24_a": ["a00001", "a00001"],
            "icao24_b": ["b00002", "b00002"],
            "future_conflict": [0, 1],
            "probability": [0.2, 0.8],
        })
        validate_predictions(frame, ["future_conflict"])
        for column, value, message in [
            ("probability", float("inf"), "probabilities"),
            ("probability", 1.1, "probabilities"),
            ("future_conflict", 2, "binary"),
            ("icao24_a", None, "missing"),
        ]:
            broken = frame.copy()
            broken.loc[0, column] = value
            with self.assertRaisesRegex(ValueError, message):
                validate_predictions(broken, ["future_conflict"])

    def test_rejects_window_without_both_classes(self):
        aligned = pd.DataFrame({"future_conflict": [0, 0]})
        with self.assertRaisesRegex(ValueError, "both shared target classes"):
            evaluate_window(aligned, "session_05", "test", {})


if __name__ == "__main__":
    unittest.main()
