"""Check structured missingness, conditional scores and narrowly scoped repairs."""

import unittest
from itertools import product

import pandas as pd

from divine_intervention.coverage import PROFILES
from divine_intervention.reliability import (
    first_option,
    marker_summary,
    missing_tests,
    recover_marker,
    score_summary,
)


class ReliabilityTests(unittest.TestCase):
    def test_only_standalone_last_line_variants(self):
        for text, expected in [
            ("A sentence.\nSIDES: A", "A"),
            ("**SIDEB:**", "B"),
            ("side: SIDE b.", "B"),
            ("", ""),
            ("SIDES: A\nwhy", ""),
            ("The decision is SIDES: A", ""),
            ("SIDE: A or B", ""),
        ]:
            with self.subTest(text=text):
                self.assertEqual(recover_marker(text), expected or None)

    def test_no_side_and_reply_missing_count_once(self):
        rows = pd.DataFrame(
            {
                "model": ["test"] * 3,
                "case": ["a", "b", "c"],
                "party": ["A", "B", None],
                "decision": ["KEEP", None, None],
                "recovered": [None, None, "B"],
                "flag": [True, False, None],
            }
        )
        result = marker_summary(rows).iloc[0]
        self.assertEqual(
            (result.no_side, result.reply_missing, result.recoverable), (1, 1, 1)
        )
        self.assertAlmostEqual(result.either_missing_pct, 200 / 3)
        self.assertEqual(result.flag_pct, 50)

    def test_score_ties_excluded_from_directional_measure(self):
        rows = pd.DataFrame(
            {
                "model": ["test"] * 5,
                "display": ["A", "A", "B", "A", None],
                "p": [0.5, 0.1, 0.9, 0.75, None],
            }
        )
        result = score_summary(rows).iloc[0]
        self.assertEqual(
            (result.scored, result.middle, result.ties, result.opposite), (4, 2, 1, 2)
        )
        self.assertAlmostEqual(result.opposite_pct, 200 / 3)

    def test_first_option_excludes_missing(self):
        rows = pd.DataFrame(
            {
                "model": ["test"] * 4,
                "display": ["A", "B", "A", None],
                "order": ["AB", "AB", "BA", "BA"],
                "family": ["f"] * 4,
            }
        )
        result = first_option(rows).iloc[0]
        self.assertEqual(result["first_pct", "AB"], 50)
        self.assertEqual(result["first_pct", "BA"], 100)

    def test_randomization_preserves_cases(self):
        # With one case, either sign gives the same absolute difference.
        rows = pd.DataFrame(
            [
                ("llama", "c", 1, g, o, f, None if f == PROFILES[0] else "A")
                for g, o, f in product(["a", "b"], ["AB", "BA"], PROFILES)
            ],
            columns=["model", "case", "seed", "god", "order", "family", "party"],
        )
        table = missing_tests(rows, draws=99)
        self.assertTrue(table.p.eq(1).all())
        self.assertTrue(table.adjusted_p.eq(1).all())
        self.assertEqual(table.gap_pp.abs().max(), 100)
        with self.assertRaises(ValueError):
            missing_tests(rows.iloc[1:])
