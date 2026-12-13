"""Synthetic tests for the optimized deletion engine and semantic pairing."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from divine_intervention.deletion_scores import (
    DRAWS,
    VARIANTS,
    indicators,
    local_matrix,
)
from divine_intervention.masking import MaskRules
from divine_intervention.occlusion import Document
from divine_intervention.profile_classifier import span_features
from divine_intervention.sentence_encoder import REVISION
from divine_intervention.interpretation_data import MASKS, VIEWS
from divine_intervention.interpretation_summary import read_distances, recognition_contrasts


class DeletionTests(unittest.TestCase):
    def test_exact_rescoring(self):
        rules = MaskRules(frozenset({"hera"}), frozenset(), frozenset({"duty"}))
        doc = Document.parse(
            "I, Hera, speak. A duty matters. A duty matters again. SIDE: A She wins.",
            rules,
        )
        for level in MASKS:
            v = TfidfVectorizer(analyzer=span_features).fit(
                [doc.spans(level, set()), (("again", "matters"),)]
            )
            pos, keep = indicators(doc, level, np.random.default_rng(42))
            cols, x = local_matrix(doc, pos, keep, v.vocabulary_, v.idf_)
            ref = v.transform([doc.spans(level, set(pos[~row])) for row in keep])
            np.testing.assert_allclose(x, ref.toarray()[:, cols])
            for i, tag in enumerate(VARIANTS):
                np.testing.assert_array_equal(
                    ~keep[i], np.isin(pos, list(doc.deletions()[tag]))
                )
                if i:
                    start = len(VARIANTS) + len(doc.lines) + (i - 1) * DRAWS
                    self.assertTrue(
                        (keep[start : start + DRAWS].sum(axis=1) == keep[i].sum()).all()
                    )

    def test_no_dropped_controls(self):
        broken = pd.DataFrame(
            [
                {
                    "case": "test",
                    "order": "AB",
                    "god": "Hera",
                    "variant": "original",
                    "correct": 1,
                    "arm": "full",
                },
                {
                    "case": "test",
                    "order": "AB",
                    "god": "Hera",
                    "variant": "body",
                    "correct": 0,
                    "arm": "name",
                },
            ]
        )
        with self.assertRaises(ValueError):
            recognition_contrasts(broken, "text")

    def test_long_view_removes_whole_pair_from_primary_set(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            lines, indices = [], []
            for c in ["short", "long"]:
                for god in ["a", "b"]:
                    for arm in ("full", "name", "repeat"):
                        for m in MASKS:
                            for view in VIEWS:
                                lines.append(
                                    json.dumps([c, "AB", god, arm, m, view, "text"])
                                )
                                indices.append(
                                    1
                                    if (c, god, arm, m, view)
                                    == ("long", "a", "repeat", "M4", "body")
                                    else 0
                                )
            path = p / "mock_inputs.jsonl"
            path.write_text("\n".join(lines), encoding="utf-8")
            np.savez(
                p / "mock_embeddings.npz",
                vectors=np.eye(2),
                inverse=indices,
                lengths=[16, 257],
                digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                revision=REVISION,
            )
            pairs = pd.DataFrame(
                {
                    "case": ["long", "short"],
                    "left": "a",
                    "right": "b",
                    "order": "AB",
                    "eligible_b": True,
                }
            )
            table, _, eligible = read_distances(p, "mock", pairs)
            self.assertEqual(list(eligible.case), ["short"])
            self.assertTrue(table.loc[table["sample"] == "matched", "n"].eq(1).all())
            self.assertTrue(
                table.loc[table["sample"] == "including_long", "n"].eq(2).all()
            )
            path.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_distances(p, "mock", pairs)
