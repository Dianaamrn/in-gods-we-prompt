"""Exercise file, provenance and row checks with small synthetic runs."""

import gzip
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from divine_intervention.dataset import MODELS, load_runs
from divine_intervention.validation import audit_run
from tests.fixtures import example_row


def write_run(folder: Path, model: str, full: bool) -> None:
    """Create one minimal run with a missing first marker."""
    folder.mkdir()
    conditions = [{"persona": "Fictional judge"}]
    digest = hashlib.sha256(json.dumps(conditions).encode()).hexdigest()
    (folder / "conditions.json").write_text(json.dumps({"conditions": conditions}))
    row = example_row(model, full, digest)
    path = folder / "test.jsonl.gz"
    path.write_bytes(gzip.compress((json.dumps(row) + "\n").encode()))
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    separator = " *" if full else "  "
    (folder / "SHA256SUMS.txt").write_text(checksum + separator + path.name)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for slug, model in MODELS.items():
            for group in ("full_gods", "controls"):
                write_run(self.root / f"{slug}_{group}", model, group == "full_gods")
        self.folder = self.root / "llama_controls"

    def test_selects_six_runs_only(self):
        (self.root / "unrelated.jsonl.gz").write_bytes(b"ignore")
        runs = load_runs(self.root)
        self.assertEqual(len(runs), 6)
        for run in runs:
            result = audit_run(run)
            self.assertEqual(result.rows, 1)
            self.assertEqual(result.first_texts, 1)
            self.assertEqual(result.side_markers, 0)
            self.assertEqual(result.second_texts, 0)

    def test_missing_or_ambiguous_source(self):
        extra = self.folder / "extra.jsonl.gz"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "found 2"):
            load_runs(self.root)
        for path in self.folder.glob("*.jsonl.gz"):
            path.rename(path.with_suffix(".unused"))
        with self.assertRaisesRegex(ValueError, "found 0"):
            load_runs(self.root)

    def test_bad_checksum(self):
        (self.folder / "test.jsonl.gz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_runs(self.root)

    def test_mismatched_conditions(self):
        (self.folder / "conditions.json").write_text('{"conditions":[]}')
        with self.assertRaisesRegex(ValueError, "test.jsonl.gz:1: Condition digest"):
            for run in load_runs(self.root):
                audit_run(run)
