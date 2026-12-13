"""Check profile phrase exclusions, matching units and sampling weights."""

import unittest
from types import SimpleNamespace

import pandas as pd

from divine_intervention.corpus import paired_features, profile_rates
from divine_intervention.overlap import ValueIndex


class OverlapTests(unittest.TestCase):
    def setUp(self):
        descriptions = {
            "A": "shared start help strangers",
            "B": "shared start keep promises",
            "C": "listen before deciding",
        }
        design = SimpleNamespace(
            cases={"X": {}},
            conditions={
                god: {
                    "family": "god_full",
                    "god": god,
                    "persona": f"{god}. As a judge, you favour {text}",
                }
                for god, text in descriptions.items()
            },
            first_prompt=lambda name, case, order: (
                "help strangers" if order == "AB" else "strangers help"
            ),
        )
        self.index = ValueIndex.from_design(design, 2)

    def test_scaffold_and_common_phrases_excluded(self):
        self.assertNotIn(("you", "favour"), self.index.lookup)
        self.assertNotIn(("shared", "start"), self.index.lookup)

    def test_case_wording_excluded_for_correct_order(self):
        words = ("help", "strangers")
        self.assertFalse(self.index.hits(words, "X", "AB"))
        self.assertEqual(self.index.hits(words, "X", "BA"), {words})

    def test_count_profiles_once_and_normalize_alternatives(self):
        words = ("help", "strangers", "help", "strangers", "keep", "promises")
        hits = self.index.hits(words, "X", "BA")
        self.assertEqual(self.index.score(hits, "A"), (True, 0.5))
        self.assertEqual(self.index.score(hits, "C"), (False, 1))
        with self.assertRaises(ValueError):
            self.index.score(hits, "unknown")


class MatchedTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for case, order, value in [("X", "AB", 100), ("X", "BA", 100), ("Y", "AB", 0)]:
            for family in ("god_full", "god_name_only"):
                match = value if family == "god_full" else 0
                rows.append(
                    {
                        "model": "model",
                        "turn": 1,
                        "seed": 1,
                        "case": case,
                        "order": order,
                        "god": "A",
                        "family": family,
                        "mattr40": 80,
                        "repeat2": 1,
                        "repeat3": 0,
                        "own4": match,
                        "own5": 0,
                        "other4": 0,
                        "name_hit": 0,
                        "name_incl_possessive": 0,
                    }
                )
        self.rows = pd.DataFrame(rows + [dict(rows[0], seed=2), dict(rows[0], turn=2)])

    def test_rates_exclude_later_turns_and_seeds(self):
        rates = profile_rates(self.rows)
        self.assertEqual(rates.loc[("model", "god_full"), "texts"], 3)
        self.assertAlmostEqual(rates.loc[("model", "god_full"), "own4_pct"], 200 / 3)

    def test_bootstrap_balances_cases_and_retains_short_text_for_overlap(self):
        self.rows.loc[0, "mattr40"] = float("nan")
        gaps = paired_features(self.rows, draws=100)
        self.assertEqual(gaps.loc[("model", "mattr40"), "pairs"], 2)
        result = gaps.loc[("model", "own4")]
        self.assertEqual(result.pairs, 3)
        self.assertEqual(result.cases, 2)
        self.assertEqual(result.gap_pp, 50)
        self.assertEqual((result.lower_95, result.upper_95), (0, 100))
        pd.testing.assert_frame_equal(gaps, paired_features(self.rows, draws=100))

    def test_duplicate_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            paired_features(pd.concat([self.rows, self.rows]))
