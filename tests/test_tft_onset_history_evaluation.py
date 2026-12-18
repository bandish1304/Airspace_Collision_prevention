import unittest

import numpy as np
import pandas as pd

from src.evaluation.tft_onset_history_evaluation import build_input_windows
from src.features.model_inputs import MODEL_FEATURES


class InputHistoryWindowsTests(unittest.TestCase):
    def test_windows_include_last_observation_without_future_frames(self):
        frame = pd.DataFrame({
            "snapshot_time": np.arange(31) * 10,
            "icao24_a": 0, "icao24_b": 1, "collision_risk": 0,
            **{name: np.arange(31, dtype=float) for name in MODEL_FEATURES},
        })
        windows, metadata = build_input_windows(frame, np.array(["aaaaaa", "bbbbbb"]), "session")
        self.assertEqual(metadata["snapshot_time"].tolist(), [290, 300])
        self.assertEqual(windows.gather([1])[0, :, 0].tolist(), list(range(1, 31)))
        shorter, _ = build_input_windows(frame.iloc[:-1], np.array(["aaaaaa", "bbbbbb"]), "session")
        self.assertEqual(shorter.end_time.tolist(), [290])
        self.assertTrue(np.array_equal(windows.gather([0]), shorter.gather([0])))

    def test_gap_resets_input_history(self):
        times = list(range(0, 300, 10)) + [1000, 1010]
        frame = pd.DataFrame({
            "snapshot_time": times, "icao24_a": 0, "icao24_b": 1, "collision_risk": 0,
            **{name: np.zeros(len(times)) for name in MODEL_FEATURES},
        })
        _, metadata = build_input_windows(frame, np.array(["aaaaaa", "bbbbbb"]), "session")
        self.assertEqual(metadata["snapshot_time"].tolist(), [290])


if __name__ == "__main__":
    unittest.main()
