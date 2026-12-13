"""Length-controlled lexical diversity and within-response repetition."""

from collections.abc import Iterator
from math import nan

Tokens = tuple[str, ...]
WINDOW = 40


def ngrams(tokens: Tokens, n: int) -> Iterator[Tokens]:
    """Yield adjacent word sequences without crossing document boundaries."""
    if n < 1:
        raise ValueError("n must be positive")
    return zip(*(tokens[i:] for i in range(n)))


def window_diversity(tokens: Tokens, n: int = 1, window: int = WINDOW) -> float:
    """Mean distinct n-gram fraction across all windows of a fixed word length.

    With n=1 this is moving-average type-token ratio (MATTR). At each step
    only the outgoing and incoming n-grams change. A short text has no window.
    """
    if not 1 <= n <= window:
        raise ValueError("Expected 1 <= n <= window")
    if len(tokens) < window:
        return nan
    grams = list(ngrams(tokens, n)) if n > 1 else tokens
    width = window - n + 1
    counts = {}
    total = 0
    for i, gram in enumerate(grams):
        counts[gram] = counts.get(gram, 0) + 1
        if i >= width:
            old = grams[i - width]
            counts[old] -= 1
            if counts[old] == 0:
                del counts[old]
        if i >= width - 1:
            total += len(counts)
    return total / (width * (len(tokens) - window + 1))


def lexical_features(tokens: Tokens) -> dict[str, float]:
    """Calculate rates in percent. Missing values indicate insufficient length."""
    return {
        "ttr": 100 * len(set(tokens)) / len(tokens) if tokens else nan,
        "mattr40": 100 * window_diversity(tokens),
        "repeat2": 100 * (1 - window_diversity(tokens, 2)),
        "repeat3": 100 * (1 - window_diversity(tokens, 3)),
    }
