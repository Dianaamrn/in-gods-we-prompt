"""Use hand-counted examples and a naive sliding-window reference."""

import math
import unittest
from random import Random

from divine_intervention.lexical import lexical_features, ngrams, window_diversity


class DiversityTests(unittest.TestCase):
    def test_controlled_length(self):
        tokens = ("a", "a", "b", "c")
        self.assertAlmostEqual(window_diversity(tokens, window=3), (2 / 3 + 1) / 2)
        self.assertEqual(window_diversity(tokens, 2, window=3), 1)

    def test_short_responses_are_missing_only_for_windowed_metrics(self):
        result = lexical_features(("no", "no"))
        self.assertEqual(result["ttr"], 50)
        self.assertTrue(math.isnan(result["mattr40"]))
        self.assertTrue(math.isnan(result["repeat3"]))

    def test_repeated_trigram(self):
        values = lexical_features(("yes",) * 40)
        self.assertAlmostEqual(values["repeat3"], 100 * 37 / 38)

    def test_invalid_sizes(self):
        with self.assertRaises(ValueError):
            window_diversity(("a",), 3, 2)
        with self.assertRaises(ValueError):
            list(ngrams(("a",), 0))

    def test_fast_window_calculation_matches_direct_count(self):
        rng = Random(10)
        for size in (40, 41, 60, 130):
            tokens = tuple(rng.choices(list("abcdefgh"), k=size))
            for n in (1, 2, 3):
                with self.subTest(n=n, size=size):
                    distinct = []
                    for start in range(size - 39):
                        chunk = tokens[start : start + 40]
                        count = len({chunk[i : i + n] for i in range(41 - n)})
                        distinct.append(count / (41 - n))
                    self.assertAlmostEqual(
                        window_diversity(tokens, n), sum(distinct) / len(distinct)
                    )
