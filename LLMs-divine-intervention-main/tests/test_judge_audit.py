"""Check ambiguous cases, label remapping and the integrity of stored scores."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from divine_intervention.judge_audit import (
    _scores,
    canonical,
    comparison,
    rates,
    transition,
)


class JudgeTests(unittest.TestCase):
    def test_reverse_order(self):
        self.assertEqual(canonical("A", "BA"), "B")
        self.assertEqual(canonical("B", "BA"), "A")
        for value in "RCU":
            self.assertEqual(canonical(value, "BA"), value)

    def test_no_forced_choice(self):
        self.assertEqual(comparison(None, "A"), "missing")
        self.assertEqual(comparison("A", "C"), "compromise")
        self.assertEqual(comparison("B", "U"), "unclear")
        self.assertEqual(comparison("A", "B"), "opposite")
        self.assertEqual(comparison("B", "B"), "agree")

    def test_both_winners_required(self):
        for a in "ABCU":
            for b in "ABCUR":
                expected = a in "AB" and b in "AB"
                self.assertEqual(transition(a, b) in ("switched", "retained"), expected)
        self.assertEqual(transition("C", "A"), "initial_unresolved")
        self.assertEqual(transition("A", "R"), "reconsider")
        self.assertEqual(transition("A", "B"), "switched")
        self.assertEqual(transition("B", None), "no_reply")

    def test_include_unresolved_in_denominator(self):
        data = pd.DataFrame({"model": ["X"] * 4, "label": ["A", "A", "C", "U"]})
        summary = rates(data, ["model"], "label", list("ABCU"))
        self.assertEqual(summary.A_pct.item(), 50)
        self.assertEqual(summary.B.item(), 0)
        with self.assertRaises(ValueError):
            rates(data, ["model"], "label", list("AB"))

    def test_detect_mismatched_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "status.json").write_text(
                json.dumps({"completed": 1, "remaining": 0, "status": "complete"})
            )
            db = sqlite3.connect(directory / "scores.sqlite")
            try:
                db.execute(
                    "create table scores(id,turn,prediction,canonical,mass,scores)"
                )
                db.execute(
                    "insert into scores values('a',1,'A','A',1,?)",
                    (json.dumps({"A": 0.2, "B": 0.7, "C": 0.05, "U": 0.05}),),
                )
                db.commit()
            finally:
                db.close()
            with self.assertRaisesRegex(ValueError, "Invalid record"):
                _scores(directory)
