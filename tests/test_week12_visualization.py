import unittest

import numpy as np
import pandas as pd

from src.interpretability.week12_visualization import (
    aggregate_attention_by_lag,
    aggregate_encoder_variables,
    validate_extraction_pair,
)


class Week12VisualizationTests(unittest.TestCase):
    def test_attention_aggregation_uses_all_windows_at_each_lag(self) -> None:
        attention = pd.DataFrame(
            {
                "window_index": [1, 1, 2, 2],
                "frames_before_prediction": [2, 1, 2, 1],
                "attention_weight": [0.2, 0.8, 0.6, 0.4],
            }
        )

        summary = aggregate_attention_by_lag(attention)

        self.assertEqual(summary["frames_before_prediction"].tolist(), [2, 1])
        np.testing.assert_allclose(summary["mean_attention"], [0.4, 0.6])
        self.assertEqual(summary["windows"].tolist(), [2, 2])

    def test_variable_aggregation_preserves_feature_by_time_means(self) -> None:
        scores = pd.DataFrame(
            {
                "window_index": [1, 1, 2, 2],
                "scope": ["encoder"] * 4,
                "time_step": [1, 1, 1, 1],
                "frames_before_prediction": [2, 2, 2, 2],
                "variable": ["distance", "speed", "distance", "speed"],
                "selection_weight": [0.2, 0.8, 0.6, 0.4],
            }
        )

        by_step, overall = aggregate_encoder_variables(scores)

        np.testing.assert_allclose(
            by_step["mean_selection_weight"].to_numpy(), [0.4, 0.6]
        )
        self.assertEqual(
            overall.sort_values("variable")["variable"].tolist(),
            ["distance", "speed"],
        )
        np.testing.assert_allclose(
            overall.sort_values("variable")["mean_selection_weight"].to_numpy(),
            [0.4, 0.6],
        )

    def test_extraction_pair_rejects_different_checkpoint_provenance(self) -> None:
        attention = pd.DataFrame(
            {
                "window_index": [1],
                "future_conflict": [0],
                "model_probability": [0.2],
            }
        )
        variables = pd.DataFrame(
            {
                "window_index": [1],
                "future_conflict": [0],
                "model_probability": [0.2],
            }
        )
        attention_metadata = {
            "checkpoint_sha256": "a",
            "split": "validation",
            "session": "validation.csv",
            "sample_seed": 42,
            "sampled_windows": 1,
        }
        variable_metadata = {
            **attention_metadata,
            "checkpoint_sha256": "b",
        }

        with self.assertRaises(ValueError):
            validate_extraction_pair(
                attention,
                variables,
                attention_metadata,
                variable_metadata,
            )


if __name__ == "__main__":
    unittest.main()
