"""Check review integrity and the difference between a winner and a switch."""

import unittest

import pandas as pd

from divine_intervention.human_validation import adjudicate, validation_tables


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.votes = pd.DataFrame(
            [
                (1, "x", 1, "A", "A"),
                (1, "x", 2, "A", "U"),
                (2, "y", 1, "B", "B"),
                (2, "y", 2, "B", "B"),
            ],
            columns=["number", "id", "turn", "reader_a", "reader_paper"],
        )
        self.review = {
            "study": "DI100",
            "sample": "sample",
            "type": "joint review",
            "decisions": [{"id": "x", "number": 1, "turn": 2, "joint": "B"}],
        }

    def test_keep_original_agreement(self):
        rows = adjudicate(self.votes, self.review, "sample")
        self.assertEqual(list(rows.human), list("ABBB"))
        self.assertEqual(list(rows.reader_a), list("AABB"))
        self.assertNotIn("human", self.votes)
        rows["decision"] = ["CHANGE", "CHANGE", "KEEP", "KEEP"]
        rows["marker"] = list("BABB")
        rows["mistral"] = list("ARBB")
        tables = validation_tables(rows)
        self.assertEqual(list(tables["agreement"].reader_matches), [2, 1])
        self.assertEqual(list(tables["agreement"].human_marker), [1, 1])
        changes = tables["transitions"].set_index("decision")
        self.assertEqual(changes.loc["CHANGE", "human"], "switched")
        self.assertEqual(changes.loc["CHANGE", "mistral"], "reconsider")

    def test_misaligned_or_incomplete_review(self):
        item = self.review["decisions"][0]
        for entries in [
            [],
            [item, item],
            [dict(item, turn=1)],
            [dict(item, number=2)],
            [dict(item, joint="X")],
            [dict(item, id="y")],
        ]:
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                adjudicate(self.votes, dict(self.review, decisions=entries), "sample")
        with self.assertRaises(ValueError):
            adjudicate(self.votes, self.review, "other")
