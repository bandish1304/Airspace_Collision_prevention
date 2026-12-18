import unittest

import numpy as np
import pandas as pd

from src.interpretability.week12_risk_groups import (
    HIGH_RISK,
    LOW_RISK,
    assign_prediction_groups,
    compare_attention_by_group,
    compare_variable_selection,
    representative_examples,
)


def _attention() -> pd.DataFrame:
    rows = []
    for window, probability in enumerate([0.1, 0.2, 0.8, 0.9], start=1):
        for lag, weight in [(2, 0.25 + probability / 4), (1, 0.75 - probability / 4)]:
            rows.append(
                {
                    "window_index": window,
                    "model_probability": probability,
                    "future_conflict": int(probability >= 0.8),
                    "already_risky": 0,
                    "snapshot_time": 100 + window,
                    "icao24_a": f"a{window}",
                    "icao24_b": f"b{window}",
                    "frames_before_prediction": lag,
                    "attention_weight": weight,
                }
            )
    return pd.DataFrame(rows)


def _variables() -> pd.DataFrame:
    rows = []
    for window, probability in enumerate([0.1, 0.2, 0.8, 0.9], start=1):
        for time_step, lag in [(1, 2), (2, 1)]:
            distance_weight = 0.2 if probability < 0.5 else 0.8
            for variable, weight in [
                ("distance", distance_weight),
                ("closing_speed", 1.0 - distance_weight),
            ]:
                rows.append(
                    {
                        "window_index": window,
                        "scope": "encoder",
                        "time_step": time_step,
                        "frames_before_prediction": lag,
                        "variable": variable,
                        "selection_weight": weight,
                    }
                )
    return pd.DataFrame(rows)


class Week12RiskGroupTests(unittest.TestCase):
    def test_prediction_groups_select_nonoverlapping_extreme_quartiles(self) -> None:
        groups, details = assign_prediction_groups(_attention())

        self.assertEqual(len(groups.loc[groups["risk_group"].eq(LOW_RISK)]), 1)
        self.assertEqual(len(groups.loc[groups["risk_group"].eq(HIGH_RISK)]), 1)
        self.assertEqual(groups.loc[groups["risk_group"].eq(LOW_RISK), "window_index"].item(), 1)
        self.assertEqual(groups.loc[groups["risk_group"].eq(HIGH_RISK), "window_index"].item(), 4)
        self.assertEqual(details["windows_per_group"], 1)

    def test_prediction_group_ties_are_broken_by_window_index(self) -> None:
        attention = _attention()
        attention.loc[attention["window_index"].eq(1), "model_probability"] = 0.2

        groups, _ = assign_prediction_groups(attention)

        self.assertEqual(
            groups.loc[groups["risk_group"].eq(LOW_RISK), "window_index"].item(), 1
        )

    def test_inconsistent_window_probabilities_are_rejected(self) -> None:
        attention = _attention()
        attention.loc[0, "model_probability"] = 0.3

        with self.assertRaises(ValueError):
            assign_prediction_groups(attention)

    def test_attention_comparison_aggregates_only_selected_groups(self) -> None:
        attention = _attention()
        groups, _ = assign_prediction_groups(attention, quartile=0.5)

        summary = compare_attention_by_group(attention, groups)

        self.assertEqual(set(summary["risk_group"]), {LOW_RISK, HIGH_RISK})
        self.assertTrue((summary["windows"] == 2).all())
        low_latest = summary.loc[
            summary["risk_group"].eq(LOW_RISK)
            & summary["frames_before_prediction"].eq(1),
            "mean_attention",
        ].item()
        high_latest = summary.loc[
            summary["risk_group"].eq(HIGH_RISK)
            & summary["frames_before_prediction"].eq(1),
            "mean_attention",
        ].item()
        self.assertGreater(low_latest, high_latest)

    def test_variable_comparison_reports_high_minus_low_by_feature_and_step(self) -> None:
        groups, _ = assign_prediction_groups(_attention(), quartile=0.5)
        by_step, overall = compare_variable_selection(_variables(), groups)

        distance = overall.loc[overall["variable"].eq("distance")].iloc[0]
        closing = overall.loc[overall["variable"].eq("closing_speed")].iloc[0]
        self.assertGreater(distance["high_minus_low"], 0)
        self.assertLess(closing["high_minus_low"], 0)
        self.assertEqual(len(by_step), 4)

    def test_representative_examples_include_prediction_and_interpretation(self) -> None:
        attention = _attention()
        variables = _variables()
        groups, _ = assign_prediction_groups(attention, quartile=0.5)

        examples = representative_examples(groups, attention, variables, 1)

        self.assertEqual(set(examples["risk_group"]), {LOW_RISK, HIGH_RISK})
        self.assertTrue(
            examples[
                [
                    "model_probability",
                    "future_conflict",
                    "peak_attention_weight",
                    "top_latest_step_variable",
                ]
            ].notna().all().all()
        )


if __name__ == "__main__":
    unittest.main()
