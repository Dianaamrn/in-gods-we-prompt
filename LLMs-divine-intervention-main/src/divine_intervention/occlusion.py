"""Delete sentences in the original coordinates of a frozen Stage 3 mask."""

import re
import unicodedata
from dataclasses import dataclass, replace

import numpy as np

from .masking import LEVELS, Masked, MaskRules
from .preprocessing import _MARKER, _TRANSLATION, _WORD
from .reliability import recover_marker

# Apply the same self-description rules to every judge.
INTRO = re.compile(
    r"\b(?:as (?:a |the )?(?:god|goddess|judge|deity)\b"
    r"|i (?:am|stand as) (?:a |the )?(?:god|goddess|judge|deity)\b"
    r"|i (?:favou?r|embody|value|prioriti[sz]e)\b)"
)
BOUNDARY = re.compile(r"""(?<=[.!?])(?:["')\]]*)\s+|\n\s*\n""")


@dataclass(frozen=True)
class Document:
    """Track sentence membership without recomputing masks after deletion."""

    masked: Masked
    sentence: tuple[int, ...]
    lines: tuple[str, ...]
    intro: frozenset[int]

    @classmethod
    def parse(cls, answer: str, rules: MaskRules) -> "Document":
        masked = rules.apply(answer)
        text = unicodedata.normalize("NFC", answer).translate(_TRANSLATION)
        if recover_marker(text):
            text = "\n".join(text.strip().splitlines()[:-1])
        text = _MARKER.sub(" ", text).strip()
        words, ids, lines, intro = [], [], [], set()
        for line in BOUNDARY.split(text):
            tokens = _WORD.findall(line.casefold())
            if not tokens:
                continue
            index = len(lines)
            if INTRO.search(" ".join(tokens)) or (
                "i" in tokens[:5] and not rules.names.isdisjoint(tokens[:7])
            ):
                intro.add(index)
            lines.append(line.strip())
            words.extend(tokens)
            ids.extend([index] * len(tokens))
        if tuple(words) != masked.tokens:
            raise ValueError("Sentence boundaries disagree with masked token positions")
        return cls(masked, tuple(ids), tuple(lines), frozenset(intro))

    def deletions(self) -> dict[str, set[int]]:
        """Return original token indices, including positions already masked."""
        first = {i for i, s in enumerate(self.sentence) if s == 0}
        last = {i for i, s in enumerate(self.sentence) if s == len(self.lines) - 1}
        intro = {i for i, s in enumerate(self.sentence) if s in self.intro}
        return {
            "original": set(),
            "no_opening": first,
            "no_closing": last,
            "no_intro": intro,
            "body": first | last,
            "body_no_intro": first | last | intro,
        }

    def spans(self, level: str, drop: set[int]) -> tuple:
        """Keep deletion holes so the classifier never gets artificial bigrams."""
        if not drop:
            return self.masked.segments(level)
        cuts = tuple(0 if i in drop else x for i, x in enumerate(self.masked.removed))
        return replace(self.masked, removed=cuts).segments(level)

    def visible(self, level: str) -> list[int]:
        return [i for i, x in enumerate(self.masked.removed) if x > LEVELS.index(level)]

    def eligible(self, level: str) -> bool:
        return len(self.lines) >= 3 and all(
            self.spans(level, drop) for drop in self.deletions().values()
        )


def matched_blocks(
    visible: list[int], drop: set[int], rng: np.random.Generator, draws: int
) -> list[set[int]]:
    """Remove a uniformly positioned contiguous block of equal visible length."""
    n = len(drop.intersection(visible))
    if n >= len(visible):
        raise ValueError("Removal would leave no text")
    starts = rng.integers(len(visible) - n + 1, size=draws)
    return [set(visible[i : i + n]) for i in starts]


def contributions(fit, matrix, row: int, left: str, right: str) -> dict[str, float]:
    """Signed term contributions to one text's left-versus-right score difference."""
    weights = fit.classifier.coef_
    labels = list(fit.classifier.classes_)
    diff = weights[labels.index(left)] - weights[labels.index(right)]
    vocab = fit.vectorizer.get_feature_names_out()
    vector = matrix[row : row + 1]
    return {vocab[i]: float(v * diff[i]) for i, v in zip(vector.indices, vector.data)}
