import unittest

import numpy as np
import pandas as pd
import torch

from src.features.tft_final_train import TFTArrayCollator
from src.features.tft_model import build_tft_model
from src.features.tft_timeseries import build_timeseries_dataset
from src.interpretability.week12_variable_selection import (
    variable_selection_batch,
    variable_selection_rows,
)


class Week12VariableSelectionTests(unittest.TestCase):
    def test_batch_extracts_normalized_named_encoder_and_decoder_scores(self) -> None:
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
            encoder, decoder, probabilities = variable_selection_batch(model, batch)

        self.assertEqual(encoder.shape, (2, 30, len(model.encoder_variables)))
        self.assertEqual(decoder.shape, (2, 1, len(model.decoder_variables)))
        self.assertTrue(np.allclose(encoder.sum(axis=-1), 1.0, atol=1e-4))
        self.assertTrue(np.allclose(decoder.sum(axis=-1), 1.0, atol=1e-4))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_rows_preserve_encoder_steps_variable_names_and_decoder_scope(self) -> None:
        metadata = pd.DataFrame(
            {
                "snapshot_time": [100],
                "icao24_a": ["abc001"],
                "icao24_b": ["abc002"],
                "tft_y_future": [1],
                "tft_y_now": [0],
            }
        )

        result = variable_selection_rows(
            encoder_weights=np.array([[[0.25, 0.75], [0.6, 0.4]]]),
            decoder_weights=np.array([[[1.0]]]),
            encoder_variables=["distance", "closing_speed"],
            decoder_variables=["time_idx"],
            probabilities=np.array([0.8]),
            metadata=metadata,
            window_indices=np.array([7]),
        )

        self.assertEqual(len(result), 5)
        self.assertEqual(
            result.loc[result["scope"].eq("encoder"), "time_step"].tolist(),
            [1, 1, 2, 2],
        )
        self.assertEqual(
            result.loc[result["scope"].eq("encoder"), "frames_before_prediction"].tolist(),
            [2, 2, 1, 1],
        )
        self.assertEqual(
            result.loc[result["scope"].eq("encoder"), "variable"].tolist(),
            ["distance", "closing_speed", "distance", "closing_speed"],
        )
        decoder_row = result.loc[result["scope"].eq("decoder")].iloc[0]
        self.assertEqual(decoder_row["variable"], "time_idx")
        self.assertEqual(decoder_row["frames_before_prediction"], 0)


if __name__ == "__main__":
    unittest.main()
