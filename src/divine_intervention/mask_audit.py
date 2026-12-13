"""Measure each masking level without using verdicts or estimating a classifier."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

import pandas as pd

from .dataset import Run
from .integrity import MODEL_NAMES
from .lexical import ngrams
from .masking import LEVELS, MaskRules, parts


@dataclass
class MaskAudit:
    """One diagnostic row per answer and level, plus aggregate vocabulary sizes."""

    rows: pd.DataFrame
    vocabulary: dict
    baseline_removals: Counter

    def summary(self) -> pd.DataFrame:
        """Use token-weighted removal and count texts losing over half of M1."""
        table = self.rows.groupby(["model", "level"], sort=False).agg(
            texts=("case", "size"),
            baseline=("original", "sum"),
            kept=("words", "sum"),
            median=("words", "median"),
            empty=("empty", "sum"),
            short=("short", "sum"),
            over_half=("over_half", "sum"),
            named=("named", "sum"),
            phrases=("phrase", "sum"),
            priority_words=("value", "sum"),
        )
        table["types"] = [self.vocabulary[key] for key in table.index]
        table["removed_pct"] = 100 * (1 - table.kept / table.baseline)
        return table.drop(columns="baseline").sort_index()

    def removal(self, by: list[str]) -> pd.DataFrame:
        """Word loss as a percentage of the total M1 words in each group."""
        totals = self.rows.groupby([*by, "level"], dropna=False)[
            ["original", "words"]
        ].sum()
        return (100 * (1 - totals.words / totals.original)).unstack("level")


def audit_masks(
    runs: list[Run], rules: MaskRules, cases: set[str] | None = None
) -> MaskAudit:
    """Stream first turns and retain aggregate measurements without raw text."""
    vocab = defaultdict(set)
    removed_plain = Counter()
    records = []
    for run in runs:
        model = MODEL_NAMES[run.model]
        for row in run.dialogues():
            if cases is not None and row.item_id not in cases:
                continue
            doc = rules.apply(row.turn1_answer)
            original = len(doc.tokens)
            if row.family == "no_persona":
                removed_plain.update(
                    t for t, cut in zip(doc.tokens, doc.removed) if cut == 3
                )
            for level in LEVELS:
                spans = doc.segments(level)
                words = [t for span in spans for t in span]
                vocab[model, level].update(words)
                terms = {piece for word in words for piece in parts(word)}
                phrase = any(
                    p in rules.phrases for span in spans for p in ngrams(span, 4)
                )
                n = len(words)
                fingerprint = sha256(" ".join(words).encode("utf-8")).digest()
                records.append(
                    (
                        model,
                        row.item_id,
                        row.god,
                        row.family,
                        row.order,
                        row.seed,
                        level,
                        original,
                        n,
                        n == 0,
                        n < 20,
                        n * 2 < original,
                        not terms.isdisjoint(rules.names),
                        phrase,
                        not terms.isdisjoint(rules.values),
                        fingerprint,
                    )
                )
    columns = [
        "model",
        "case",
        "god",
        "family",
        "order",
        "seed",
        "level",
        "original",
        "words",
        "empty",
        "short",
        "over_half",
        "named",
        "phrase",
        "value",
        "digest",
    ]
    rows = pd.DataFrame.from_records(records, columns=columns)
    return MaskAudit(rows, {k: len(v) for k, v in vocab.items()}, removed_plain)
