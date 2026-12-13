"""Small constructed voting patterns with known answers."""

import unittest
from types import SimpleNamespace

import pandas as pd

from divine_intervention.overview import between_models, profile_summary, versus_plain
from divine_intervention.verdicts import FULL, INVENTED, NAME


def toy() -> pd.DataFrame:
    rows = []
    for model in ["llama", "qwen"]:
        for order in ["AB", "BA"]:
            for god, party in [("X", "A"), ("Y", "B")]:
                for seed in (1, 2, 3):
                    rows.append((model, "one", god, FULL, order, seed, party))
                for family in [NAME, INVENTED]:
                    rows.append((model, "one", god, family, order, 1, party))
            for family, party in [("no_persona", "A"), ("placebo", "B")]:
                rows.append((model, "one", None, family, order, 1, party))
    return pd.DataFrame(
        rows, columns=["model", "case", "god", "family", "order", "seed", "party"]
    )


class TestOverview(unittest.TestCase):
    def test_matched_profiles_share_winners(self):
        pairs = between_models(toy())
        self.assertEqual(pairs.gap.tolist(), [100, 100])
        self.assertTrue(pairs.other.eq(0).all())

    def test_first_option_only_is_half_agreement(self):
        rows = toy()
        rows["party"] = rows.order.str[0]
        self.assertTrue(between_models(rows).same.eq(50).all())
        self.assertTrue(between_models(rows).gap.eq(0).all())
        self.assertTrue(versus_plain(rows)[FULL].eq(0).all())

    def test_control_once_per_case_and_missing_seed(self):
        rows = toy()
        self.assertEqual(versus_plain(rows).placebo.tolist(), [100, 100])
        rows.loc[
            (rows.god == "X") & (rows.seed == 2) & (rows.order == "BA"), "party"
        ] = None
        self.assertTrue(versus_plain(rows)[FULL].eq(100).all())
        self.assertTrue(between_models(rows).empty)

    def test_seed_average_is_not_majority(self):
        rows = toy()
        rows.loc[(rows.god == "X") & (rows.seed == 3), "party"] = "B"
        self.assertAlmostEqual(versus_plain(rows)[FULL].iat[0], 100 * 2 / 3)

    def test_marker_denominator_excludes_missing(self):
        replies = [
            SimpleNamespace(god="X", decision=d) for d in ("CHANGE", "KEEP", None)
        ]
        run = SimpleNamespace(
            model="meta-llama/Llama-3.1-8B-Instruct",
            group="full_gods",
            dialogues=lambda: iter(replies),
        )
        stats = profile_summary(toy(), [run]).set_index(["model", "god"])
        self.assertEqual(stats.loc[("llama", "X"), "change"], 50)
        self.assertEqual(stats.loc[("llama", "X"), "replies"], 2)
