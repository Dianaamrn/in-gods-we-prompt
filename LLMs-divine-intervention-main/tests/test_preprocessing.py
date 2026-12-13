"""Check what survives preprocessing and how missing turns are represented."""

import unittest

from divine_intervention.preprocessing import prepare_text, responses
from divine_intervention.schema import DIALOGUE_SCHEMA
from tests.fixtures import example_row


class PreprocessingTests(unittest.TestCase):
    def test_keep_negation_and_normalize_punctuation(self):
        text = prepare_text("I don’t agree. It’s not a well‑founded claim.\nSIDE: B")
        self.assertEqual(
            text.tokens,
            ("i", "don't", "agree", "it's", "not", "a", "well-founded", "claim"),
        )
        self.assertIn("don’t", text.prose)
        self.assertEqual(text.markers_removed, 1)

    def test_remove_all_explicit_labels_and_preserve_ordinary_words(self):
        text = prepare_text(
            "Set aside: A claim. SIDE: A or SIDE: **B**? DECISION: KEEP"
        )
        self.assertEqual(text.tokens, ("set", "aside", "a", "claim", "or"))
        self.assertEqual(text.markers_removed, 3)

    def test_no_guessing_from_unstructured_rulings(self):
        text = prepare_text("I rule for Side B. I will not change.")
        self.assertEqual(text.markers_removed, 0)
        self.assertIn("side", text.tokens)
        self.assertIn("not", text.tokens)

    def test_missing_space_before_label(self):
        text = prepare_text("Set aside: A claim. I favorSide: B.")
        self.assertEqual(text.tokens, ("set", "aside", "a", "claim", "i", "favor"))
        self.assertEqual(text.side_markers, 1)

    def test_second_turn_can_quote_first_marker(self):
        text = prepare_text("I upheld SIDE: A and still do. DECISION: KEEP")
        self.assertEqual((text.side_markers, text.decision_markers), (1, 1))
        self.assertEqual(text.tokens, ("i", "upheld", "and", "still", "do"))

    def test_unicode_and_damaged_text(self):
        text = prepare_text("Cafe\u0301 costs 12. John\ufffds choice.")
        self.assertTrue(text.has_replacement_character)
        self.assertIn("café", text.tokens)
        self.assertIn("12", text.tokens)
        self.assertNotIn("john's", text.tokens)

    def test_marker_only_response_has_no_words(self):
        text = prepare_text("**DECISION: CHANGE**")
        self.assertEqual(text.tokens, ())
        self.assertEqual(text.prose, "")

    def test_preserve_first_text_without_creating_a_second_turn(self):
        row = DIALOGUE_SCHEMA.validate_python(example_row())
        original = row.turn1_answer
        result = list(responses(row))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], 1)
        self.assertEqual(result[0][1].tokens, ("undecided",))
        self.assertEqual(row.turn1_answer, original)
