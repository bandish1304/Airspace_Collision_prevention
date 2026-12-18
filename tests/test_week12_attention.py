import unittest

import numpy as np
import pandas as pd
import torch

from src.features.tft_final_train import TFTArrayCollator
from src.features.tft_model import build_tft_model
from src.features.tft_timeseries import build_timeseries_dataset
from src.interpretability.week12_attention import (
    attention_rows,
    interpret_attention_batch,
)


class Week12AttentionTests(unittest.TestCase):
    def test_interpret_attention_batch_returns_normalized_weights_and_probabilities(
        self,
    ) -> None:
        features = [
            "lateral_distance_nm",
            "vertical_separation_m",
            "closing_speed_mps",
            "bearing_difference_deg",
            "log_time_to_cpa",
            "has_cpa",
        ]
        windows = np.random.default_rng(42).normal(
            size=(4, 30, len(features))
        ).astype(np.float32)
        labels = np.array([0, 1, 0, 1], dtype=np.float32)
        dataset = build_timeseries_dataset(windows, labels, features)
        model = build_tft_model(
            dataset,
            hidden_size=8,
            attention_head_size=2,
            dropout=0.1,
            hidden_continuous_size=4,
        )
        batch, _ = TFTArrayCollator(dataset)(
            [
                (torch.from_numpy(windows[index]), torch.tensor(labels[index]))
                for index in range(2)
            ]
        )

        model.eval()
        with torch.inference_mode():
            attention, probabilities = interpret_attention_batch(model, batch)

        self.assertEqual(attention.shape, (2, 30))
        self.assertEqual(probabilities.shape, (2,))
        self.assertTrue(np.isfinite(attention).all())
        self.assertTrue(np.allclose(attention.sum(axis=1), 1.0, atol=1e-4))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_attention_rows_keep_window_identity_and_encoder_order(self) -> None:
        metadata = pd.DataFrame(
            {
                "snapshot_time": [100, 200],
                "icao24_a": ["abc001", "def002"],
                "icao24_b": ["abc002", "def003"],
                "tft_y_future": [1, 0],
                "tft_y_now": [0, 0],
            }
        )

        result = attention_rows(
            np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]], dtype=np.float32),
            np.array([0.8, 0.1]),
            metadata,
            np.array([7, 11]),
        )

        self.assertEqual(len(result), 6)
        self.assertEqual(result["window_index"].tolist(), [7, 7, 7, 11, 11, 11])
        self.assertEqual(result["encoder_step"].tolist(), [1, 2, 3, 1, 2, 3])
        self.assertEqual(
            result["frames_before_prediction"].tolist(), [3, 2, 1, 3, 2, 1]
        )
        self.assertEqual(result["snapshot_time"].tolist(), [100, 100, 100, 200, 200, 200])
        np.testing.assert_allclose(
            result["attention_weight"].to_numpy(),
            [0.2, 0.3, 0.5, 0.5, 0.3, 0.2],
        )


if __name__ == "__main__":
    unittest.main()
