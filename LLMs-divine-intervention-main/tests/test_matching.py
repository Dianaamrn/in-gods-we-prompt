"""Synthetic votes with known matched, alternative and shuffled scores."""

import unittest

import numpy as np
import pandas as pd

from divine_intervention.inference import intervals, permutation_test
from divine_intervention.matching import common_grid, comparisons
from divine_intervention.verdicts import FULL, INVENTED, NAME


class MatchTests(unittest.TestCase):
    def setUp(self):
        # The first judge switches from B to A. The two alternatives split,
        # so the gains are +50 and -50 points.
        self.grid = pd.DataFrame(
            [
                ("m", "x", order, god, vote, prior, vote)
                for order in ["AB", "BA"]
                for god, vote, prior in [
                    ("Hera", 1.0, 0.0),
                    ("Zeus", 1.0, 1.0),
                    ("Ares", 0.0, 0.0),
                ]
            ],
            columns=["model", "case", "order", "god", FULL, NAME, INVENTED],
        )

    def test_difference_of_gaps(self):
        pair = comparisons(self.grid).set_index("god").loc["Hera"]
        self.assertEqual(pair.full_match, 100)
        self.assertEqual(pair.full_other, 50)
        self.assertEqual(pair.name_gain, -50)
        self.assertEqual(pair.added_gain, 100)
        self.assertEqual(pair.toward, 100)
        self.assertEqual(pair.away, 0)

    def test_opposite_directions_retained_before_averaging(self):
        self.grid.loc[3, [FULL, NAME]] = [0.0, 1.0]
        row = comparisons(self.grid).set_index("god").loc["Hera"]
        self.assertEqual(row.changed, 100)
        self.assertEqual(row.toward, 50)
        self.assertEqual(row.away, 50)
        self.assertEqual(row.added_gain, 0)

    def test_missing_reference_excluded_without_losing_other_targets(self):
        self.grid.loc[1, INVENTED] = np.nan
        pairs = comparisons(self.grid).set_index("god")
        self.assertNotIn("Zeus", pairs.index)
        self.assertEqual(pairs.loc["Hera", "full_other"], 25)
        self.assertEqual(len(comparisons(self.grid, both=False)), 5)
        self.grid.loc[2, INVENTED] = np.nan
        self.assertTrue(comparisons(self.grid).empty)

    def test_shared_reference_pool(self):
        extra = self.grid.assign(model="other")
        extra.loc[0, INVENTED] = np.nan
        result = comparisons(
            common_grid(pd.concat([self.grid, extra], ignore_index=True))
        )
        self.assertEqual(len(result), 4)
        self.assertNotIn("Hera", result.god.tolist())

    def test_permutation_matches_observed_and_counts_ties(self):
        candidates = comparisons(self.grid, cross=True)
        self.assertEqual(len(candidates), 9)
        result = permutation_test(candidates, draws=499)
        self.assertAlmostEqual(result.observed.iloc[0], 100 / 3)
        # Four of six permutations map Hera to a judge who chose A.
        self.assertAlmostEqual(result.p.iloc[0], 2 / 3, delta=0.08)
        tied = permutation_test(candidates.assign(added_gain=0), draws=99)
        self.assertEqual(tied.p.iloc[0], 1)

    def test_bootstrap_resamples_cases_and_preserves_pair_weight(self):
        rows = pd.DataFrame(
            {"model": ["a"] * 3, "case": ["x", "x", "y"], "score": [0, 0, 100]}
        )
        result = intervals(rows, ["score"], draws=100).iloc[0]
        self.assertAlmostEqual(result.estimate, 100 / 3)
        self.assertEqual((result.low, result.high), (0, 100))
        self.assertEqual((result.units, result.cases), (3, 2))

    def test_duplicate_order_is_rejected(self):
        with self.assertRaises(ValueError):
            comparisons(pd.concat([self.grid, self.grid]))
