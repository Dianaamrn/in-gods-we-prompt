"""Check the units and denominators used for the descriptive figures."""

import unittest

import pandas as pd

from divine_intervention.decision_figures import case_rates, shift_rates


class DisplayRatesTests(unittest.TestCase):
    def setUp(self):
        self.pairs = pd.DataFrame(
            [
                (model, case, god, toward, away, toward + away)
                for model in ["llama", "olmo", "qwen"]
                for case, god, toward, away in [
                    ("X", "Hera", 50, 50),
                    ("Y", "Hera", 0, 0),
                    ("X", "Zeus", 0, 50),
                ]
            ],
            columns=["model", "case", "god", "toward", "away", "changed"],
        )

    def test_pool_weights_pairs_instead_of_profile_means(self):
        rates = shift_rates(self.pairs)
        self.assertEqual(rates.loc[("llama", "All profiles"), "pairs"], 3)
        self.assertAlmostEqual(rates.loc[("llama", "All profiles"), "changed"], 50)
        self.assertAlmostEqual(rates.loc[("llama", "Hera"), "toward"], 25)

    def test_case_comparisons_keep_common_profiles(self):
        table = case_rates(self.pairs)
        self.assertEqual(table.loc["X", "profiles"], 2)
        self.assertEqual(table.loc["X", "qwen"], 75)
        self.assertEqual(table.loc["Y", "olmo"], 0)
        with self.assertRaises(ValueError):
            case_rates(self.pairs.iloc[1:])

    def test_duplicate_or_inconsistent_records_fail(self):
        with self.assertRaises(ValueError):
            shift_rates(pd.concat([self.pairs, self.pairs]))
        with self.assertRaises(ValueError):
            shift_rates(self.pairs.assign(away=0))
