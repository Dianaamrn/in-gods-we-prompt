"""Synthetic controls for the explanation analysis."""

import unittest

import numpy as np
import pandas as pd

from divine_intervention.masking import MaskRules
from divine_intervention.occlusion import Document, matched_blocks
from divine_intervention.embedding_distance import compare_vectors
from divine_intervention.profile_classifier import span_features


class ExplanationAnalysisTests(unittest.TestCase):
    def test_mask_is_not_refitted_after_deleting_a_sentence(self):
        rules = MaskRules(frozenset({"hera"}), frozenset(), frozenset({"duty"}))
        doc = Document.parse(
            "I, Hera, speak. A duty matters. She wins.\nSIDE: A", rules
        )
        self.assertEqual(len(doc.lines), 3)
        self.assertEqual(doc.intro, {0})
        self.assertEqual(
            doc.spans("M4", doc.deletions()["body_no_intro"]), (("a",), ("matters",))
        )
        self.assertNotIn("speak she", set(span_features(doc.spans("M3a", {3, 4, 5}))))
        self.assertEqual(doc.spans("M3a", set()), doc.masked.segments("M3a"))

    def test_control_removes_only_visible_words(self):
        blocks = matched_blocks(
            [1, 4, 5, 7], {0, 1, 2, 7}, np.random.default_rng(42), 30
        )
        self.assertEqual(len(blocks), 30)
        self.assertTrue(all(b in [{1, 4}, {4, 5}, {5, 7}] for b in blocks))

    def test_repeat_distance_is_averaged_over_both_judges(self):
        x, y = np.eye(2)
        pairs = pd.DataFrame(
            [{"case": "test", "order": "BA", "left": "a", "right": "b"}]
        )
        vectors = {
            ("test", "BA", g, arm): v
            for g, items in [("a", [x, x, x]), ("b", [y, x, x])]
            for arm, v in zip(["full", "repeat", "name"], items, strict=True)
        }
        row = compare_vectors(vectors, pairs).iloc[0]
        self.assertEqual(row.full, 1)
        self.assertEqual(row["repeat"], 0.5)
        self.assertEqual(row["name"], 0)
        self.assertEqual(row.full_minus_repeat, 0.5)
