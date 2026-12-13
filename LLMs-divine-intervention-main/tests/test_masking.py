"""Masking must preserve surviving words and boundaries without knowing the class."""

import unittest
from types import SimpleNamespace

from divine_intervention.integrity import MODEL_NAMES
from divine_intervention.mask_audit import audit_masks
from divine_intervention.masking import LEVELS, MaskRules

RULES = MaskRules(
    frozenset({"hera", "nifor"}),
    frozenset({("the", "power", "of", "desire"), ("power", "of", "desire", "over")}),
    frozenset({"desire", "family"}),
)


class MaskingTests(unittest.TestCase):
    def test_marker_breaks(self):
        doc = RULES.apply("Before **SIDE: A** after\nSIDES: B")
        self.assertEqual(doc.segments("M1"), (("before",), ("after",)))
        self.assertEqual(RULES.apply("aside").tokens, ("aside",))

    def test_names_and_possessives(self):
        doc = RULES.apply("A Hera’s promise Nifor-like words herald peace")
        self.assertEqual(
            doc.segments("M2"), (("a",), ("promise",), ("words", "herald", "peace"))
        )

    def test_bounded_title(self):
        doc = RULES.apply("As Hera, goddess of marriage and family, I will not agree.")
        self.assertEqual(doc.segments("M2"), (("as",), ("i", "will", "not", "agree")))
        self.assertEqual(doc.segments("M4"), (("i", "will", "not", "agree"),))

    def test_overlap_and_cumulative_removal(self):
        doc = RULES.apply("Consider the power of desire over time. Family matters.")
        self.assertEqual(
            doc.segments("M3a"), (("consider",), ("time", "family", "matters"))
        )
        self.assertEqual(doc.segments("M3b"), (("consider",), ("time",), ("matters",)))
        self.assertEqual(doc.segments("M4"), doc.segments("M3b"))

    def test_no_phrase_across_name_or_marker(self):
        for gap in ["Hera", "SIDE: A"]:
            doc = RULES.apply(f"The power {gap} of desire")
            self.assertEqual(doc.segments("M3a"), (("the", "power"), ("of", "desire")))

    def test_frames(self):
        doc = RULES.apply("Mortal disputants, I rule for Side B. Proof is missing.")
        self.assertIn("side", doc.segments("M3b")[0])
        self.assertEqual(doc.segments("M4"), (("proof", "is", "missing"),))

    def test_empty_text(self):
        doc = RULES.apply("SIDE: B")
        for level in LEVELS:
            self.assertEqual(doc.segments(level), ())

    def test_plain_counts(self):
        row = SimpleNamespace(
            turn1_answer="Family first. SIDE: A",
            family="no_persona",
            item_id="x",
            order="BA",
            seed=1,
            god=None,
        )
        run = SimpleNamespace(
            model=next(iter(MODEL_NAMES)), dialogues=lambda: iter([row])
        )
        audit = audit_masks([run], RULES, cases={"x"})
        self.assertEqual(len(audit.rows), len(LEVELS))
        self.assertEqual(audit.baseline_removals, {"family": 1})
        self.assertEqual(audit.summary().removed_pct.tolist(), [0, 0, 0, 50, 50])
        self.assertFalse(audit.rows.over_half.any())
