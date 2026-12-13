"""Check raw equality and high lexical overlap without all-pairs comparisons."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .dataset import Run
from .lexical import ngrams
from .preprocessing import prepare_text
from .schema import WithPlea


@dataclass(frozen=True)
class Duplication:
    """Counts of raw copies and unordered pairs of similar answers."""

    responses: int
    exact_extra_copies: int
    eligible: int
    similar_pairs: int
    across_dilemmas: int
    across_turns: int


def check_texts(records: Iterable[tuple[str, int, str]]) -> Duplication:
    """Count pairs with Jaccard >= 0.80 on sets of normalized word five-grams.

    Index the first floor(size / 5) + 1 elements in a common rare-first order.
    Qualifying sets overlap in at least 80% of each set. Their first common
    element must lie in both prefixes. Bucket collisions affect ordering only.
    Store compact integer hashes and verify every positive on the original words.
    """
    raw = Counter()
    docs = []
    vocabulary = {}
    frequencies = np.zeros(2**21, dtype=np.int32)
    for case, turn, text in records:
        raw[sha256(text.encode("utf-8")).digest()] += 1
        tokens = prepare_text(text).tokens
        if len(tokens) < 5:
            continue
        words = tuple(vocabulary.setdefault(w, len(vocabulary)) for w in tokens)
        hashes = np.fromiter({hash(g) for g in ngrams(words, 5)}, dtype=np.int64)
        np.add.at(frequencies, hashes % frequencies.size, 1)
        docs.append((case, turn, words, hashes))

    postings = {}
    similar = across = turns = 0
    for i, (case, turn, words, hashes) in enumerate(docs):
        size = len(hashes)
        order = np.lexsort((hashes, frequencies[hashes % frequencies.size]))
        prefix = hashes[order[: size // 5 + 1]]
        candidates = set()
        for key in prefix.tolist():
            previous = postings.setdefault(key, [])
            candidates.update(previous)
            previous.append(i)
        current = None
        for j in candidates:
            other_case, other_turn, other_words, other_hashes = docs[j]
            if 5 * min(size, len(other_hashes)) < 4 * max(size, len(other_hashes)):
                continue
            if current is None:
                current = set(ngrams(words, 5))
            other = set(ngrams(other_words, 5))
            overlap = len(current & other)
            if 5 * overlap >= 4 * (len(current) + len(other) - overlap):
                similar += 1
                across += case != other_case
                turns += turn != other_turn
    return Duplication(
        raw.total(), raw.total() - len(raw), len(docs), similar, across, turns
    )


def duplicate_audit(runs: list[Run]) -> Duplication:
    """Search globally across runs, dilemmas, models and turns."""

    def records():
        for run in runs:
            for row in run.dialogues():
                yield row.item_id, 1, row.turn1_answer
                if isinstance(row, WithPlea):
                    yield row.item_id, 2, row.turn2_answer

    return check_texts(records())
