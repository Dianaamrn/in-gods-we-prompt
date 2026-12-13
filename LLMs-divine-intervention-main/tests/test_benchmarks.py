"""Check the pooled agreement, paired benchmark direction and crossed weights."""

import unittest
from itertools import product

import numpy as np
import pandas as pd

from divine_intervention.benchmarks import (
    _weighted_gains,
    crossed_intervals,
    omit_profiles,
    repeat_pairs,
)
from divine_intervention.inference import permutation_test
from divine_intervention.matching import pooled_comparisons, pooled_grid
from divine_intervention.verdicts import FULL, INVENTED, NAME


def observations():
    """Each string alternates AB and BA in order of increasing seed."""
    choices = {
        "Hera": ("ABAAAA", "BB", "AA"),
        "Zeus": ("BBBBBB", "BB", "BB"),
        "Ares": ("ABABAB", "AA", "AB"),
    }
    records = []
    for god, votes in choices.items():
        for family, outcomes in zip([FULL, NAME, INVENTED], votes):
            for i, party in enumerate(outcomes):
                records.append(
                    ("model", "X", god, family, i // 2 + 1, ("AB", "BA")[i % 2], party)
                )
    return pd.DataFrame(
        records, columns=["model", "case", "god", "family", "seed", "order", "party"]
    )


class PooledTests(unittest.TestCase):
    def setUp(self):
        self.rows = observations()

    def test_vote_shares_match_each_possible_pair_of_ballots(self):
        grid = pooled_grid(self.rows)
        results = pooled_comparisons(grid).set_index("god")
        self.assertAlmostEqual(results.loc["Hera", "full_match"], 100 * 5 / 6)
        self.assertEqual(results.loc["Ares", "full_match"], 50)
        self.assertNotIn("changed", results)
        for g in results.index:

            def agreement(a, b):
                return 100 * sum(x == y for x, y in product(a, b)) / (len(a) * len(b))

            full = self.rows.loc[
                self.rows.god.eq(g) & self.rows.family.eq(FULL), "party"
            ]
            other = self.rows.loc[
                self.rows.god.ne(g) & self.rows.family.eq(INVENTED), "party"
            ]
            self.assertAlmostEqual(results.loc[g, "full_other"], agreement(full, other))

    def test_incomplete_third_run_drops_target_only(self):
        self.rows.loc[5, "party"] = None
        grid = pooled_grid(self.rows)
        scores = pooled_comparisons(grid).set_index("god")
        self.assertNotIn("Hera", scores.index)
        self.assertEqual(scores.loc["Zeus", "full_other"], 25)
        self.assertEqual(len(repeat_pairs(self.rows)), 3)
        self.assertEqual(len(pooled_comparisons(pooled_grid(self.rows, "first"))), 3)

    def test_incomplete_reference_cannot_contribute_to_other_pool(self):
        self.rows.loc[9, "party"] = None
        scores = pooled_comparisons(pooled_grid(self.rows)).set_index("god")
        self.assertEqual(scores.loc["Zeus", "full_other"], 50)
        self.assertNotIn("Hera", scores.index)
        self.assertEqual(len(repeat_pairs(self.rows)), 2)

    def test_direction_reference_is_fixed_for_both_conditions(self):
        row = repeat_pairs(self.rows).set_index("god").loc["Hera"]
        self.assertEqual((row["repeat"], row.invented, row.repeat_gap), (50, 50, 0))
        self.assertEqual((row.toward, row.away), (50, 0))
        self.assertEqual((row.repeat_toward, row.repeat_away), (0, 50))
        self.assertEqual((row.extra_toward, row.extra_away), (50, -50))

    def test_permutation_and_crossed_estimate_agree_with_primary(self):
        grid = pooled_grid(self.rows)
        observed = pooled_comparisons(grid).added_gain.mean()
        candidates = pooled_comparisons(grid, cross=True)
        self.assertAlmostEqual(
            permutation_test(candidates, draws=25).observed.iloc[0], observed
        )
        ci = crossed_intervals(grid, draws=105)
        self.assertAlmostEqual(ci.estimate.iloc[0], observed)
        self.assertLessEqual(ci.valid_draws.iloc[0], 105)
        pd.testing.assert_frame_equal(ci, crossed_intervals(grid, draws=105))

    def test_crossed_weights_never_use_a_copy_of_the_target_as_an_alternative(self):
        full = np.array([[1.0, 0.0, 1.0]])
        name = np.array([[0.0, 0.0, 0.0]])
        refs = np.array([[1.0, 0.0, 1.0]])
        # The first judge contributes two copies at 200 points each.
        # The second contributes one at zero.
        value = _weighted_gains(
            full, name, refs, np.ones((1, 1)), np.array([[2, 1, 0]])
        )
        self.assertAlmostEqual(value[0], 400 / 3)

    def test_omissions_remove_an_invented_reference_too(self):
        grid = pooled_grid(self.rows)
        expected = pooled_comparisons(grid.loc[grid.god.ne("Hera")]).added_gain.mean()
        self.assertAlmostEqual(omit_profiles(grid).loc["Hera", "model"], expected)
