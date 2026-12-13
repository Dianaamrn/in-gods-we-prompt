"""Check that the planned evaluation stays separate across identities and cases."""

import unittest
from itertools import product

import pandas as pd

from divine_intervention.coverage import PROFILES
from divine_intervention.text_splits import (
    PREVIEW,
    assign_folds,
    check_splits,
    cross_fold_duplicates,
    plan_folds,
    split_roles,
)


class SplitTests(unittest.TestCase):
    def setUp(self):
        cases = {f"x{i}" for i in range(12)} | PREVIEW
        self.plan = plan_folds({c: {"set": "test"} for c in cases})
        self.rows = pd.DataFrame(
            product(sorted(cases), PROFILES, range(12), ["AB", "BA"]),
            columns=["case", "family", "god", "order"],
        ).assign(model="demo", level="M1", seed=1)
        self.rows["digest"] = self.rows.index

    def test_coverage(self):
        splits = check_splits(self.rows, self.plan)
        self.assertEqual(splits.test_full.sum(), 12 * 24)
        self.assertEqual(splits.test_name.sum(), 12 * 24)
        self.assertEqual(splits.train_invented.sum(), 4 * 12 * 24)
        assigned = assign_folds(self.rows, self.plan)
        for fold in self.plan.fold.unique():
            roles = split_roles(assigned, fold)
            train = set(assigned.case[roles.eq("train_invented")])
            test = set(assigned.case[roles.str.startswith("test_")])
            self.assertFalse(train & test)
            self.assertFalse((train | test) & PREVIEW)
            self.assertTrue(
                assigned.family[roles.eq("train_invented")].eq(PROFILES[2]).all()
            )

    def test_other_runs_and_plain_excluded(self):
        for rows in (self.rows.assign(seed=2), self.rows.assign(family="no_persona")):
            self.assertTrue(
                split_roles(assign_folds(rows, self.plan), 1).eq("excluded").all()
            )

    def test_missing_and_duplicate(self):
        subset = self.rows[self.rows.case.ne("x1")]
        for rows in [
            subset,
            self.rows.drop(self.rows[self.rows.case.eq("x1")].index[0]),
            pd.concat(
                [self.rows, self.rows.loc[self.rows.case.eq("x2")].head(1)],
                ignore_index=True,
            ),
        ]:
            with self.assertRaises(ValueError):
                check_splits(rows, self.plan)

    def test_detects_exact_repeat_only_in_corresponding_training_fold(self):
        self.assertEqual(cross_fold_duplicates(self.rows, self.plan).sum(), 0)
        assigned = assign_folds(self.rows, self.plan)
        roles = split_roles(assigned, 1)
        train = self.rows.index[roles.eq("train_invented")][0]
        test = self.rows.index[roles.eq("test_name")][0]
        self.rows.loc[test, "digest"] = self.rows.loc[train, "digest"]
        self.assertEqual(cross_fold_duplicates(self.rows, self.plan).sum(), 1)
