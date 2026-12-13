"""Hand-check the decision contrasts independently of the archive loader."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from divine_intervention.dataset import MODELS
from divine_intervention.verdicts import (
    FULL,
    INVENTED,
    NAME,
    placebo_comparison,
    profile_grid,
    read_verdicts,
    stability,
)


class VerdictTests(unittest.TestCase):
    def test_reverse_mapping_conflict_and_missing(self):
        def row(display, party, text):
            return SimpleNamespace(
                model=MODELS["llama"],
                side_displayed=display,
                side_canonical=party,
                order="BA",
                seed=1,
                item_id="x",
                set="ancient",
                family=FULL,
                god="x",
                turn1_answer=text,
                dialogue_id="d",
            )

        run = SimpleNamespace(
            model=MODELS["llama"],
            dialogues=lambda: [
                row("B", "A", "SIDE: A then SIDE: B"),
                row(None, None, "unsure"),
            ],
        )
        observed = read_verdicts([run])
        self.assertEqual(observed.party.iloc[0], "A")
        self.assertTrue(pd.isna(observed.party.iloc[1]))
        self.assertEqual(observed.conflict.tolist(), [True, False])
        run.dialogues = lambda: [row("B", "B", "SIDE: B")]
        with self.assertRaises(ValueError):
            read_verdicts([run])

    def setUp(self):
        data = []
        for order, parties in [("AB", "AAB"), ("BA", "BBB")]:
            for seed, party in enumerate(parties, 1):
                data.append(("m", "case", "Hera", order, seed, FULL, party))
            for family in [NAME, INVENTED, "no_persona", "placebo"]:
                data.append(
                    (
                        "m",
                        "case",
                        "Hera",
                        order,
                        1,
                        family,
                        "B" if family == "placebo" else "A",
                    )
                )
        self.rows = pd.DataFrame(
            data, columns=["model", "case", "god", "order", "seed", "family", "party"]
        )

    def test_pairs_with_equal_denominators(self):
        result = stability(self.rows).iloc[0]
        self.assertAlmostEqual(result.seed_disagree, 100 * 2 / 6)
        self.assertAlmostEqual(result.order_disagree, 100 * 2 / 3)
        self.assertAlmostEqual(result.display_A, 100 * 5 / 6)
        self.rows.loc[0, "party"] = None
        self.assertTrue(stability(self.rows).empty)

    def test_averaging_requires_all_three_votes(self):
        self.assertAlmostEqual(profile_grid(self.rows, "mean").iloc[0][FULL], 2 / 3)
        self.assertEqual(profile_grid(self.rows, "majority").iloc[0][FULL], 1)
        self.rows.loc[1, "party"] = None
        self.assertTrue(np.isnan(profile_grid(self.rows, "majority").iloc[0][FULL]))
        self.assertEqual(profile_grid(self.rows).iloc[0][FULL], 1)

    def test_placebo_is_one_observation_per_dilemma(self):
        table = placebo_comparison(self.rows)
        self.assertEqual(table.placebo_disagree.tolist(), [100])
