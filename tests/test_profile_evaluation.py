"""Synthetic Stage 3B checks for matching, training-only vocabulary and metrics."""

import unittest
from itertools import product

import numpy as np
import pandas as pd

from divine_intervention.masking import LEVELS
from divine_intervention.profile_classifier import classify_fold
from divine_intervention.profile_evaluation import (
    confusion_counts,
    correspondence,
    paired_effects,
    performance,
    recall_by_profile,
)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        samples = []
        for role, god, order in product(
            ["train_invented", "test_full", "test_name"], ["a", "b", "c"], ["AB", "BA"]
        ):
            train = role == "train_invented"
            term = god if role != "test_name" else "a"
            samples.append(
                {
                    "role": role,
                    "model": "demo",
                    "god": god,
                    "order": order,
                    "digest": (role, god, order),
                    "case": "learn" if train else "new",
                    "fold": 2 if train else 1,
                    "preview": False,
                    "words": 3,
                    "spans": ((term, term, "learned" if train else "unseen"),),
                }
            )
        self.rows = pd.DataFrame(samples)

    def test_training_only_vocabulary(self):
        result = classify_fold(self.rows)
        self.assertNotIn("unseen", result.vectorizer.vocabulary_)
        self.assertIn("learned", result.vectorizer.vocabulary_)
        self.assertEqual(result.scores().loc[("test_full", "text"), "accuracy"], 1)
        self.assertAlmostEqual(
            result.scores().loc[("test_full", "length"), "accuracy"], 1 / 3
        )

    def test_missing_classes_and_imbalanced_predictions(self):
        rows = self.rows[self.rows.role.eq("test_name")].assign(
            text="a", length="b", level="M3a"
        )
        report = recall_by_profile(rows).set_index("god")
        self.assertEqual(report.loc["a", "recall"], 1)
        self.assertAlmostEqual(report.loc["a", "precision"], 1 / 3)
        self.assertTrue(np.isnan(report.loc["b", "precision"]))
        self.assertEqual(confusion_counts(rows)["c"].sum(), 0)
        scores = performance(rows)
        self.assertAlmostEqual(scores.iloc[0].macro_f1, 1 / 6)

    def test_pairing(self):
        test = self.rows[self.rows.role.ne("train_invented")].copy()
        test["text"] = test.god.where(test.role.eq("test_full"), "a")
        test["length"] = "b"
        rows = pd.concat(
            [test.assign(level=level) for level in LEVELS], ignore_index=True
        )
        result = paired_effects(rows)
        gaps = result[result.metric.eq("full_minus_name")]
        np.testing.assert_allclose(gaps[["estimate", "low", "high"]], 2 / 3)
        self.assertTrue(
            result[result.metric.eq("full_loss_from_previous")].estimate.eq(0).all()
        )
        with self.assertRaises(ValueError):
            paired_effects(rows.iloc[1:])

    def test_label_shuffle_preserves_a_constant_guess(self):
        self.assertEqual(correspondence(np.array([[2, 0], [2, 0]])), 1.0)
        self.assertAlmostEqual(correspondence(np.eye(3)), 1 / 6, delta=0.02)
