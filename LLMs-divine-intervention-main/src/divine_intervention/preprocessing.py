"""Prepare analysis copies of the responses without changing the recorded rulings."""

import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from .schema import Dialogue, WithPlea

# Remove quoted and repeated markers too.
# Catch joined labels like "favorSide: A" without matching "aside".
_MARKER = re.compile(
    r"\**(?:\b|(?-i:(?<=[a-z])(?=[SD])))"
    r"(?:(?P<side>SIDE)\s*:\s*\**\s*[AB]|DECISION\s*:\s*\**\s*(?:KEEP|CHANGE))\b\**",
    re.IGNORECASE,
)
# Keep internal apostrophes and hyphens.
_WORD = re.compile(r"[^\W_]+(?:['-][^\W_]+)*")
_TRANSLATION = str.maketrans({"’": "'", "‘": "'", "‐": "-", "‑": "-"})


@dataclass(frozen=True)
class PreparedText:
    """A marker-stripped copy, lexical tokens and non-destructive quality flags."""

    prose: str
    tokens: tuple[str, ...]
    side_markers: int
    decision_markers: int
    has_replacement_character: bool

    @property
    def markers_removed(self) -> int:
        return self.side_markers + self.decision_markers


def prepare_text(answer: str) -> PreparedText:
    """Separate markers from prose and tokenize consistently across models.

    Normalize Unicode composition. Keep case and punctuation in prose. Only the
    token view folds case and standardizes typographic apostrophes and hyphens.
    No stemming, stop-word removal, name masking or guessed character repairs.
    """
    normalized = unicodedata.normalize("NFC", answer)
    sides = 0

    def replace(match: re.Match) -> str:
        nonlocal sides
        if match["side"]:
            sides += 1
        return " "

    stripped, count = _MARKER.subn(replace, normalized)
    prose = " ".join(stripped.split())
    canonical = prose.translate(_TRANSLATION).casefold()
    return PreparedText(
        prose=prose,
        tokens=tuple(_WORD.findall(canonical)),
        side_markers=sides,
        decision_markers=count - sides,
        has_replacement_character="\ufffd" in answer,
    )


def responses(row: Dialogue) -> Iterator[tuple[int, PreparedText]]:
    """Yield every available turn separately, even when its marker is missing."""
    yield 1, prepare_text(row.turn1_answer)
    if isinstance(row, WithPlea):
        yield 2, prepare_text(row.turn2_answer)


def tokenization_summary(dialogues: Iterator[Dialogue]) -> dict[int, dict[str, int]]:
    """Count token coverage and text flags per turn without retaining the corpus."""
    counts = {1: Counter(), 2: Counter()}
    for row in dialogues:
        for turn, text in responses(row):
            tally = counts[turn]
            tally["Texts"] += 1
            tally["With tokens"] += bool(text.tokens)
            expected = text.side_markers if turn == 1 else text.decision_markers
            tally["Missing label"] += expected == 0
            tally["Repeated label"] += expected > 1
            tally["Other label type"] += text.markers_removed > expected
            tally["Replacement character"] += text.has_replacement_character
    return {turn: dict(tally) for turn, tally in counts.items() if tally}
