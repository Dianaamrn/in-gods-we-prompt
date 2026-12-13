"""Status-dependent schema cases, independent of the private corpus."""

import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from divine_intervention.dataset import Run
from divine_intervention.schema import DIALOGUE_SCHEMA
from divine_intervention.validation import audit_run
from tests.fixtures import example_row


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.first = example_row()
        self.plea = dict(
            self.first,
            status="no_decision",
            side_displayed="A",
            side_canonical="B",
            p_side_A_displayed=0.8,
            p_side_A_canonical=0.2,
            p_side_mass=0.9,
            loser_label="The other party",
            turn2_prompt="Please reconsider.",
            turn2_answer="I will reconsider.",
            turn2_words=3,
            turn2_new_tokens=5,
            turn2_truncated=False,
            turn2_refusal_like=False,
            decision=None,
        )
        self.complete = dict(
            self.plea,
            status="ok",
            decision="KEEP",
            final_side_canonical="B",
            p_keep=0.9,
            p_decision_mass=0.99,
        )

    def test_each_layout_has_distinct_denominators(self):
        rows = [
            self.first,
            self.plea,
            self.complete,
            dict(self.first, status="truncated_no_side", turn1_truncated=True),
            dict(self.plea, status="truncated_no_decision", turn2_truncated=True),
        ]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl.gz"
            path.write_bytes(gzip.compress("\n".join(map(json.dumps, rows)).encode()))
            run = Run(path, "test", "full_gods", "a" * 64)
            counts = audit_run(run).counts()
        self.assertEqual(
            counts,
            {"Rows": 5, "First texts": 5, "SIDE": 3, "Plea replies": 3, "DECISION": 1},
        )

    def test_rejects_inconsistent_or_invalid_values(self):
        for row in [
            dict(self.first, decision=None),
            dict(self.first, turn1_truncated=True),
            dict(self.plea, decision="KEEP"),
            dict(self.plea, p_keep=None),
            dict(self.complete, p_keep=1.2),
            dict(self.complete, p_keep="0.5"),
            dict(self.complete, p_side_mass=float("nan")),
            dict(self.complete, side_displayed=None),
            dict(self.complete, status="unrecognized"),
            dict(self.complete, unexpected="extra"),
        ]:
            with self.subTest(status=row["status"]), self.assertRaises(ValidationError):
                DIALOGUE_SCHEMA.validate_python(row)
