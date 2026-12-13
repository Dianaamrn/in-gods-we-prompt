"""Compare the five-gram prefix screen with exhaustive pair enumeration."""

import unittest
from itertools import combinations
from random import Random

from divine_intervention.duplicates import check_texts


class DuplicateTests(unittest.TestCase):
    def test_raw_and_normalized_matches_are_separate(self):
        records = [
            ("A", 1, "a b c d e"),
            ("A", 1, "a b c d e"),
            ("B", 2, "A B C D E. SIDE: A"),
            ("A", 1, "short"),
        ]
        result = check_texts(records)
        self.assertEqual(
            (result.responses, result.exact_extra_copies, result.eligible), (4, 1, 3)
        )
        self.assertEqual(
            (result.similar_pairs, result.across_dilemmas, result.across_turns),
            (3, 2, 2),
        )

    def test_exact_threshold(self):
        result = check_texts(
            [("A", 1, "a b c d e f g h"), ("B", 1, "a b c d e f g h i")]
        )
        self.assertEqual(result.similar_pairs, 1)

    def test_random_examples_against_all_pairs(self):
        rng = Random(203)
        docs = []
        for i in range(60):
            tokens = [str(k) for k in range(50)]
            for j in range(i % 6):
                tokens[rng.randrange(50)] = str(100 + i + j)
            docs.append(tokens)
        sets = [{tuple(d[k : k + 5]) for k in range(len(d) - 4)} for d in docs]
        expected = sum(
            len(a & b) / len(a | b) >= 0.80 for a, b in combinations(sets, 2)
        )
        actual = check_texts((str(i), 1, " ".join(d)) for i, d in enumerate(docs))
        self.assertEqual(actual.similar_pairs, expected)
