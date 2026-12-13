"""Check the prompt window, matched contrasts and the length-only control."""

import unittest
from itertools import product

import pandas as pd

from divine_intervention.baselines import length_baseline
from divine_intervention.coverage import PROFILES
from divine_intervention.lengths import length_summary, paired_lengths


def profile_grid() -> pd.DataFrame:
    """A synthetic balanced design with perfectly separable profile lengths."""
    return pd.DataFrame(
        [
            {
                "model": "test",
                "case": case,
                "god": god,
                "order": order,
                "seed": 1,
                "turn": 1,
                "family": family,
                "words": (60 if god == "X" else 140) + 3 * (family == "god_full"),
            }
            for case, god, order, family in product(
                range(10), ("X", "Y"), ("AB", "BA"), PROFILES
            )
        ]
    )


class LengthTests(unittest.TestCase):
    def test_inclusive_range_and_cap(self):
        rows = pd.DataFrame(
            {
                "turn": [1] * 4,
                "words": [79, 80, 120, 121],
                "at_cap": [False, False, False, True],
            }
        )
        table = length_summary(rows, ["turn"]).loc[1]
        self.assertEqual((table.below, table.within, table.above), (1, 2, 1))
        self.assertEqual(table.within_pct, 50)
        self.assertEqual(table.capped_pct, 25)

    def test_rejects_missing_length(self):
        with self.assertRaisesRegex(ValueError, "missing observation"):
            length_summary(pd.DataFrame({"words": [None]}), ["turn"])

    def test_paired_contrast_ignores_second_turn_and_other_seeds(self):
        grid = profile_grid()
        extra = pd.concat(
            [grid.assign(turn=2, words=0), grid.assign(seed=2, words=1000)]
        )
        delta = paired_lengths(pd.concat([grid, extra]), draws=50).loc["test"]
        self.assertEqual(delta.dilemmas, 10)
        self.assertEqual((delta.difference, delta.lower_95, delta.upper_95), (3, 3, 3))

    def test_full_and_name_only_predict_the_same_held_out_cases(self):
        result = length_baseline(profile_grid())
        self.assertTrue(result.texts.eq(40).all())
        self.assertTrue(result.accuracy_pct.eq(100).all())
        self.assertTrue(result.low.eq(100).all() and result.high.eq(100).all())
        self.assertTrue(result.predicted_profiles.eq(2).all())
        self.assertTrue(result.chance_pct.eq(50).all())

    def test_constant_length_is_chance_on_balanced_labels(self):
        result = length_baseline(profile_grid().assign(words=100))
        self.assertTrue(result.accuracy_pct.eq(result.chance_pct).all())

    def test_reject_incomplete_profiles(self):
        incomplete = profile_grid().iloc[1:]
        with self.assertRaises(ValueError):
            paired_lengths(incomplete)
        with self.assertRaises(ValueError):
            length_baseline(incomplete)
