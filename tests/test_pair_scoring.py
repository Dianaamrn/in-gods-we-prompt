"""Check joint matching independently of label frequency or answer order."""

import unittest

import numpy as np
import pandas as pd

from divine_intervention.pair_scoring import (
    credit,
    mapping_test,
    score_pairs,
    summarize_scores,
)


class PairScoreTests(unittest.TestCase):
    def setUp(self):
        meta = {"model": "x", "case": "one", "fold": 1, "order": "AB"}
        self.pairs = pd.DataFrame([dict(meta, left="A", right="B")])
        self.rows = pd.DataFrame(
            [
                dict(meta, level="M3a", role=role, god=god, score_A=x, score_B=y)
                for role, god, x, y in [
                    ("test_name", "B", 5, 0),
                    ("test_full", "A", 10, 2),
                    ("test_name", "A", 1, 2),
                    ("test_full", "B", 4, 2),
                ]
            ]
        )

    def test_correct_swap_and_individual_disagreement(self):
        result = score_pairs(self.pairs, self.rows)
        self.assertEqual(result.full_credit.item(), 1)
        self.assertFalse(result.full_both.item())
        self.assertEqual(result.name_credit.item(), 0)

    def test_profile_bias_cancels(self):
        data = self.rows.copy()
        data["score_B"] += 100
        self.assertEqual(score_pairs(self.pairs, data).full_credit.item(), 1)
        self.assertEqual(
            score_pairs(
                self.pairs, data.assign(score_A=3, score_B=2)
            ).full_credit.item(),
            0.5,
        )

    def test_reject_duplicate_missing_or_nonfinite(self):
        with self.assertRaises(ValueError):
            score_pairs(self.pairs, pd.concat([self.rows, self.rows]))
        with self.assertRaises(KeyError):
            score_pairs(self.pairs, self.rows.iloc[1:])
        with self.assertRaises(ValueError):
            credit(np.array([np.nan]))

    def test_one_mapping_is_shared_by_folds(self):
        pairs = pd.concat([self.pairs, self.pairs.assign(case="other", fold=2)])
        rows = pd.concat([self.rows, self.rows.assign(case="other", fold=2)])
        scored = score_pairs(pairs, rows).assign(full_same=True)
        shuffled = mapping_test(scored, rows[rows.role.eq("test_full")], draws=499)
        self.assertAlmostEqual(shuffled["p"], 0.5, delta=0.07)
        self.assertAlmostEqual(
            shuffled["mean_accuracy"], shuffled["at_least_observed"] / 499
        )

    def test_diagnostic_can_differ_from_joint_gain(self):
        scored = score_pairs(self.pairs, self.rows).assign(
            full_same=True,
            name_same=True,
            full_different=False,
            name_different=False,
            strict=True,
        )
        scores = summarize_scores(scored, draws=100, diagnostics=True)
        strict = scores[scores.rule.eq("strict")].set_index("metric")
        self.assertEqual(strict.loc["full_minus_name", "estimate"], 1)
        self.assertEqual(strict.loc["both_minus_name", "estimate"], 0)
        self.assertEqual(strict.loc["full_both", "high"], 0)

    def test_negative_change_in_separate_diagnostic(self):
        scores = score_pairs(self.pairs, self.rows).assign(
            full_same=True,
            name_same=True,
            full_different=False,
            name_different=False,
            strict=True,
            name_both=True,
            name_credit=1,
        )
        report = summarize_scores(scores, draws=100, diagnostics=True)
        self.assertEqual(
            report.loc[report.metric.eq("both_minus_name"), "estimate"].item(), -1
        )
