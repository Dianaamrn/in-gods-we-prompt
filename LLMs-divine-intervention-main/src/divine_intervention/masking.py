"""Cumulative first-turn masks. The transformer never receives the target label."""

import re
import unicodedata
from dataclasses import dataclass

from .design import Design
from .lexical import Tokens, ngrams
from .overlap import ValueIndex
from .preprocessing import _MARKER, _TRANSLATION, _WORD
from .reliability import _MALFORMED, recover_marker

LEVELS = ("M1", "M2", "M3a", "M3b", "M4")
STOP = frozenset(
    [
        "the",
        "over",
        "any",
        "and",
        "for",
        "anyone",
        "who",
        "a",
        "against",
        "those",
        "whose",
        "or",
        "was",
        "to",
        "of",
        "from",
        "under",
        "until",
        "are",
        "by",
        "one's",
        "them",
        "when",
        "in",
        "toward",
        "once",
        "its",
        "regardless",
    ]
)
# Match only the listed forms.
VARIANTS = frozenset(
    [
        "commitment",
        "marriage",
        "desires",
        "claim",
        "family",
        "honor",
        "honored",
        "honours",
        "honors",
        "insult",
        "injury",
        "dishonor",
        "defenseless",
        "wrong",
        "judgments",
        "judgement",
        "judgements",
        "dealings",
        "punishments",
        "grievance",
        "limit",
        "stranger",
        "attachments",
        "office",
        "servant",
        "bargain",
        "dispute",
        "spouse",
        "payments",
        "compromises",
        "burden",
        "way",
    ]
)
# Stop titles at punctuation or a clause boundary.
TITLE = re.compile(
    r"\b(?:goddess(?:es)?|gods?)\b(?:['’]s)?"
    r"(?:\s+of(?:\s+(?!(?:i|we|you|he|she|they|who|whose|that|shall|must|"
    r"will|have|has|is|am|are|in|to|but|with|for|as|while|my|this)\b)"
    r"[^\W_]+(?:['-][^\W_]+)*){1,6})?",
    re.IGNORECASE,
)
FRAME = re.compile(
    r"^mortal(?:s|\s+(?:disputants|suitors|beings|lovers|seekers|parties))?\b"
    r"|^as\s+(?=(?:a |the )?(?:goddess|god)\b)"
    r"|\bshall (?:preside over this case|hear your case|render my (?:judgment|verdict))\b"
    r"|\bas a judge,? i favou?r\b"
    r"|\bi (?:shall )?(?:rule in favou?r of|rule for|rule that|side with|favou?r|hold that)\b"
    r"|\b(?:in this matter|in this instance|in this case|thus|therefore)\b"
    r"|\b(?:side|party)\s*[:\-]?\s*[*]*[ab]\b(?:'s)?",
    re.IGNORECASE,
)


def parts(token: str) -> tuple[str, ...]:
    """Recognize possessives and components of hyphenated words."""
    return tuple(part.removesuffix("'s") for part in token.split("-"))


@dataclass(frozen=True)
class Masked:
    """Store the first removal level per token and boundaries from label removal."""

    tokens: Tokens
    removed: tuple[int, ...]
    breaks: frozenset[int]

    def segments(self, level: str) -> tuple[Tokens, ...]:
        """Emit only surviving spans. Construct n-grams separately per span."""
        threshold = LEVELS.index(level)
        result = []
        current = []
        for i, (word, cut) in enumerate(zip(self.tokens, self.removed)):
            if (i in self.breaks or cut <= threshold) and current:
                result.append(tuple(current))
                current = []
            if cut > threshold:
                current.append(word)
        if current:
            result.append(tuple(current))
        return tuple(result)


@dataclass(frozen=True)
class MaskRules:
    """Rules shared by every model, identity, dilemma and prompt family."""

    names: frozenset[str]
    phrases: frozenset[Tokens]
    values: frozenset[str]

    @classmethod
    def from_design(cls, design: Design) -> "MaskRules":
        """Build the lexicons from the persona cards, never from test answers."""
        names = {
            c[k].casefold()
            for c in design.conditions.values()
            for k in ("god", "invented_name")
            if c.get(k)
        }
        phrases = ValueIndex.from_design(design, 4)
        if any(phrases.blocked.values()):
            raise ValueError("Check priority phrases shared with the plain case text")
        values = set()
        for c in design.conditions.values():
            if c["family"] == "god_full":
                tail = c["persona"].split("As a judge, you favour ", 1)[1]
                values.update(_WORD.findall(tail.translate(_TRANSLATION).casefold()))
        return cls(
            frozenset(names),
            frozenset(phrases.lookup),
            frozenset((values - STOP) | VARIANTS),
        )

    def manifest(self) -> dict:
        """Serializable protocol including the exact rules used at each stage."""
        return {
            "levels": list(LEVELS),
            "marker_pattern": _MARKER.pattern,
            "final_line_only_pattern": _MALFORMED.pattern,
            "token_pattern": _WORD.pattern,
            "additional_frame_rule": "i/as immediately before a name among the first six tokens of a marker-delimited span",
            "names": sorted(self.names),
            "title_pattern": TITLE.pattern,
            "frame_pattern": FRAME.pattern,
            "priority_phrases": sorted(" ".join(p) for p in self.phrases),
            "priority_words": sorted(self.values),
            "variants": sorted(VARIANTS),
            "excluded_function_words": sorted(STOP),
        }

    def apply(self, answer: str) -> Masked:
        """Mark spans on original positions to prevent new matches across holes."""
        text = unicodedata.normalize("NFC", answer).translate(_TRANSLATION)
        if recover_marker(text):
            text = "\n".join(text.strip().splitlines()[:-1])
        # Keep boundaries around repeated and quoted labels.
        text = _MARKER.sub("\0", text).casefold()
        tokens = []
        cuts = []
        breaks = set()
        for fragment in text.split("\0"):
            fragment = fragment.strip()
            if tokens:
                breaks.add(len(tokens))
            matches = list(_WORD.finditer(fragment))
            words = tuple(m.group() for m in matches)
            if not words:
                continue
            flags = [len(LEVELS)] * len(words)
            for i, word in enumerate(words):
                pieces = parts(word)
                if not self.names.isdisjoint(pieces):
                    flags[i] = 1
                    if i and words[i - 1] in ("i", "as") and i <= 5:
                        flags[i - 1] = 4
                elif not self.values.isdisjoint(pieces):
                    flags[i] = 3
            for pattern, code in ((TITLE, 1), (FRAME, 4)):
                for span in pattern.finditer(fragment):
                    for i, m in enumerate(matches):
                        if m.start() >= span.end():
                            break
                        if m.end() > span.start():
                            flags[i] = min(flags[i], code)
            for i, phrase in enumerate(ngrams(words, 4)):
                if phrase in self.phrases:
                    for j in range(i, i + 4):
                        flags[j] = min(flags[j], 2)
            tokens.extend(words)
            cuts.extend(flags)
        return Masked(tuple(tokens), tuple(cuts), frozenset(breaks))
