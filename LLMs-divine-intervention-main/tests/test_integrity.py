"""Check the audit on deliberately altered records and matched comparisons."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from divine_intervention.coverage import PROFILES, matched_coverage, missing_rates
from divine_intervention.design import Design
from divine_intervention.integrity import (
    SIDE,
    Integrity,
    audit_design,
    check_row,
    extract,
)
from divine_intervention.schema import DIALOGUE_SCHEMA
from tests.fixtures import example_row


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        self.design = Design(
            {
                "ANC-001": {
                    "set": "ancient",
                    "case_en": "Dispute",
                    "party_A": "mother (M)",
                    "side_A": "Return",
                    "party_B": "son",
                    "side_B": "Stay",
                }
            },
            {
                "full_Test": {
                    "family": "god_full",
                    "god": "Test",
                    "persona": "Test",
                    "seeds": [1],
                }
            },
            "{persona_block}{case} {party_a} {side_a} {party_b} {side_b}",
            "{loser} asks again",
            {"temperature": 0.7, "top_p": 1.0, "max_new_tokens": 300},
        )
        self.row = DIALOGUE_SCHEMA.validate_python(
            dict(
                example_row("Qwen/Qwen3-8B"),
                dialogue_id="Qwen3-8B|full_Test|s1|ANC-001|BA",
                status="ok",
                turn1_prompt="Test\n\nDispute son Stay mother (M) Return",
                turn1_answer="SIDE: A",
                side_displayed="A",
                side_canonical="B",
                p_side_A_displayed=0.7,
                p_side_A_canonical=0.3,
                p_side_mass=0.9,
                loser_label="Mother",
                turn2_prompt="Mother asks again",
                turn2_answer="DECISION: CHANGE",
                turn2_new_tokens=4,
                turn2_truncated=False,
                turn2_words=2,
                turn2_refusal_like=False,
                decision="CHANGE",
                final_side_canonical="A",
                p_keep=0.2,
                p_decision_mass=0.8,
            )
        )

    def test_parser_uses_last_marker(self):
        self.assertEqual(extract("SIDE: A\nSide: **b**", SIDE), "B")
        self.assertIsNone(extract("I favor side A.", SIDE))

    def test_reversed_order_and_losing_party(self):
        checks = Integrity()
        check_row(self.row, self.design, checks)
        self.assertFalse(checks.errors)

    def test_detects_mismatches(self):
        checks = Integrity()
        changed = self.row.model_copy(
            update={
                "side_canonical": "A",
                "p_side_A_canonical": 0.7,
                "loser_label": "Son",
                "final_side_canonical": "B",
                "turn2_answer": "DECISION: KEEP",
                "turn1_answer": "SIDE: B",
                "turn1_prompt": "Wrong case",
            }
        )
        check_row(changed, self.design, checks)
        self.assertEqual(
            set(checks.errors),
            {
                "Original party mapping",
                "Original P(A) mapping",
                "Losing party and plea",
                "Final party implied by markers",
                "SIDE extraction",
                "DECISION extraction",
                "Case, claims and first prompt",
            },
        )

    def test_duplicate_cannot_hide_missing_cell(self):
        run = SimpleNamespace(
            name="example",
            path=Path("example/test.gz"),
            dialogues=lambda: [self.row, self.row],
        )
        with patch.object(Design, "from_runs", return_value=self.design):
            result = audit_design([run])
        self.assertEqual(result.checks.errors["Unique dialogue ID"], 1)
        self.assertEqual(result.checks.errors["Unique experimental cell"], 1)
        self.assertEqual(result.checks.errors["Planned cell present"], 5)


class CoverageTests(unittest.TestCase):
    def test_missing_first_marker_is_not_a_plea(self):
        rows = pd.DataFrame(
            {
                "model": ["m", "m"],
                "missing_side": [True, False],
                "missing_decision": [False, True],
            }
        )
        rates = missing_rates(rows, ["model"]).loc["m"]
        self.assertEqual(rates.side_pct, 50)
        self.assertEqual(rates.decision_pct, 100)

    def test_both_orders_and_unmatched_comparator_required(self):
        rows = pd.DataFrame(
            [
                {
                    "model": "m",
                    "case": "1",
                    "order": o,
                    "seed": 1,
                    "family": f,
                    "god": g,
                    "missing_side": False,
                }
                for o in ("AB", "BA")
                for f in PROFILES
                for g in ("A", "B")
            ]
        )
        self.assertEqual(matched_coverage(rows).loc["m", "Both orders usable"], 2)
        rows.loc[
            rows.order.eq("BA") & rows.family.eq(PROFILES[-1]) & rows.god.eq("A"),
            "missing_side",
        ] = True
        counts = matched_coverage(rows).loc["m"]
        self.assertEqual(counts["Usable sets"], 2)
        self.assertEqual(counts["Both orders usable"], 0)
        self.assertEqual(counts["Dilemmas retained"], 0)
