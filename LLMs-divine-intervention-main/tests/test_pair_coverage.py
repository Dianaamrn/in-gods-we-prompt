"""Check Stage 4 eligibility without loading texts or classifier predictions."""

import unittest
from itertools import product

import pandas as pd

from divine_intervention.pair_coverage import build_pairs, shared_coverage, summarize
from divine_intervention.verdicts import FULL, NAME


class PairCoverageTests(unittest.TestCase):
    def setUp(self):
        self.gods = ["Athena", "Hera", "Zeus"]
        self.rows = pd.DataFrame(
            product(self.gods, [FULL, NAME], ["AB", "BA"]),
            columns=["god", "family", "order"],
        ).assign(seed=1, case="example", model="model1", conflict=False, party="A")

    def test_orders_separate_and_pairs_unordered(self):
        more = self.rows.assign(seed=2, party="B")
        pairs = build_pairs(pd.concat([self.rows, more]), self.gods)
        self.assertEqual(len(pairs), 6)
        self.assertTrue(pairs.left.lt(pairs.right).all())
        self.assertTrue(pairs.strict.all())
        self.assertEqual(summarize(pairs, ["model"]).strict_pct.item(), 100)

    def test_opposite_consensus_is_not_strict(self):
        self.rows.loc[self.rows.family.eq(NAME), "party"] = "B"
        pairs = build_pairs(self.rows, self.gods)
        self.assertTrue(pairs.opposite_consensus.all())
        self.assertFalse(pairs.strict.any())

    def test_unavailable_verdict_only_excludes_affected_pairs(self):
        self.rows.loc[
            self.rows.family.eq(FULL) & self.rows.god.eq("Zeus"), "conflict"
        ] = True
        self.rows.loc[self.rows.family.eq(NAME) & self.rows.order.eq("BA"), "party"] = (
            None
        )
        pairs = build_pairs(self.rows, self.gods)
        self.assertEqual(pairs.full_excluded.sum(), 4)
        self.assertEqual(pairs.name_excluded.sum(), 3)
        self.assertEqual(pairs.strict.sum(), 1)
        self.assertFalse(pairs.name_different.any())

    def test_disagreement_and_common_winners(self):
        self.rows.loc[self.rows.god.eq("Zeus"), "party"] = "B"
        other = self.rows.assign(model="model2", party="B")
        pairs = build_pairs(pd.concat([self.rows, other]), self.gods)
        self.assertEqual(pairs.full_different.sum(), 4)
        shared = shared_coverage(pairs).set_index(["rule", "require_shared_winner"])
        self.assertEqual(shared.loc[("strict", False), "pairs"], 2)
        self.assertEqual(shared.loc[("strict", True), "pairs"], 0)

    def test_reject_incomplete_or_duplicate_grid(self):
        for bad in (self.rows.iloc[1:], pd.concat([self.rows, self.rows.head(1)])):
            with self.assertRaises(ValueError):
                build_pairs(bad, self.gods)
