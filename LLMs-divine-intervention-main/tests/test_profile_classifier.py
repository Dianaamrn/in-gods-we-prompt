"""Check the pilot's feature boundaries and split guards without fitting a model."""

import unittest

import pandas as pd

from divine_intervention.profile_classifier import classify_fold, span_features


class ProfileClassifierTests(unittest.TestCase):
    def test_features_respect_spans(self):
        features = list(span_features((("keep", "faith"), ("a", "promise"))))
        self.assertCountEqual(
            features, ["keep", "faith", "keep faith", "a", "promise", "a promise"]
        )

    def test_reject_leaks_before_fit(self):
        rows = pd.DataFrame(
            {
                "model": ["llama"] * 3,
                "role": ["train_invented", "test_full", "test_name"],
                "case": ["x", "y", "y"],
                "digest": [b"x", b"y", b"z"],
                "fold": [2, 1, 1],
                "preview": [False] * 3,
            }
        )
        for column, value in [
            ("case", "x"),
            ("digest", b"x"),
            ("preview", True),
            ("fold", 2),
        ]:
            with self.subTest(column=column):
                bad = rows.copy()
                bad.loc[1, column] = value
                with self.assertRaises(ValueError):
                    classify_fold(bad)
