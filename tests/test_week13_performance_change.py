import unittest

import pandas as pd

from src.evaluation.week13_performance_change import METRICS, MODELS, compare_windows


def example_metrics():
    rows = []
    for model in MODELS:
        for split, window_id in [("validation", "session_04"), ("test", "session_05")]:
            row = {
                "evaluation_set": "shared",
                "model": model,
                "threshold_rule": "validation_5to1_cost",
                "threshold": 0.5,
                "pairs": 10,
                "positives": 2,
                "window_id": window_id,
                "split": split,
            }
            row.update({name: 0.5 for name in METRICS})
            rows.append(row)
    return pd.DataFrame(rows)


class PerformanceChangeTests(unittest.TestCase):
    def test_degradation_directions_and_relative_changes(self):
        metrics = example_metrics()
        mask = metrics["model"].eq(MODELS[0]) & metrics["split"].eq("test")
        metrics.loc[mask, "recall"] = 0.4
        metrics.loc[mask, "precision"] = 0.6
        metrics.loc[mask, "false_negative_rate"] = 0.6
        metrics.loc[mask, "false_positive_rate"] = 0.4
        changes = compare_windows(metrics).set_index(["model", "metric"])
        self.assertAlmostEqual(changes.loc[(MODELS[0], "recall"), "degradation"], 0.1)
        self.assertAlmostEqual(changes.loc[(MODELS[0], "recall"), "relative_degradation_percent"], 20)
        self.assertEqual(changes.loc[(MODELS[0], "recall"), "result"], "worse")
        self.assertEqual(changes.loc[(MODELS[0], "precision"), "result"], "better")
        self.assertEqual(changes.loc[(MODELS[0], "false_negative_rate"), "result"], "worse")
        self.assertEqual(changes.loc[(MODELS[0], "false_positive_rate"), "result"], "better")
        self.assertEqual(changes.loc[(MODELS[1], "f1"), "result"], "unchanged")

    def test_zero_baseline_has_undefined_relative_change(self):
        metrics = example_metrics()
        metrics.loc[metrics["split"].eq("validation"), "false_positive_rate"] = 0
        changes = compare_windows(metrics)
        rows = changes.loc[changes["metric"].eq("false_positive_rate")]
        self.assertTrue(rows["relative_change_percent"].isna().all())
        self.assertTrue(rows["relative_degradation_percent"].isna().all())
        self.assertTrue(rows["degradation"].eq(0.5).all())

    def test_rejects_mismatched_thresholds_and_shared_counts(self):
        metrics = example_metrics()
        metrics.loc[0, "threshold"] = 0.8
        with self.assertRaisesRegex(ValueError, "different thresholds"):
            compare_windows(metrics)
        metrics = example_metrics()
        metrics.loc[0, "pairs"] = 11
        with self.assertRaisesRegex(ValueError, "same validation window and pair counts"):
            compare_windows(metrics)

    def test_rejects_missing_or_duplicate_results(self):
        metrics = example_metrics()
        with self.assertRaisesRegex(ValueError, "one baseline"):
            compare_windows(pd.concat([metrics, metrics.iloc[[0]]], ignore_index=True))
        metrics.loc[0, "recall"] = float("nan")
        with self.assertRaisesRegex(ValueError, "missing"):
            compare_windows(metrics)


if __name__ == "__main__":
    unittest.main()
