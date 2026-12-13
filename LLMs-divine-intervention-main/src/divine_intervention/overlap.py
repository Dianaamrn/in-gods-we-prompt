"""Compare prose with the assigned value wording and competing profiles."""

from dataclasses import dataclass

from .design import Design
from .lexical import Tokens, ngrams
from .preprocessing import prepare_text


@dataclass(frozen=True)
class ValueIndex:
    """Map unique value phrases to their profiles, excluding case wording."""

    lookup: dict[Tokens, str]
    blocked: dict[tuple[str, str], set[Tokens]]
    n: int
    profiles: frozenset[str]

    @classmethod
    def from_design(cls, design: Design, n: int) -> "ValueIndex":
        """Index only words after the shared introduction in each full profile."""
        owners = {}
        profiles = set()
        for condition in design.conditions.values():
            if condition["family"] != "god_full":
                continue
            god = condition["god"]
            _, separator, values = condition["persona"].partition(
                "As a judge, you favour "
            )
            if not separator:
                raise ValueError(f"Unknown value template for {god}")
            profiles.add(god)
            for gram in ngrams(prepare_text(values).tokens, n):
                owners.setdefault(gram, set()).add(god)
        unique = {
            gram: next(iter(names)) for gram, names in owners.items() if len(names) == 1
        }
        if len(profiles) < 2 or set(unique.values()) != profiles:
            raise ValueError("Need distinctive phrases for every competing profile")

        blocked = {}
        for case in design.cases:
            for order in ("AB", "BA"):
                plain = design.first_prompt("none", case, order)
                blocked[case, order] = unique.keys() & set(
                    ngrams(prepare_text(plain).tokens, n)
                )
        return cls(unique, blocked, n, frozenset(profiles))

    def hits(self, tokens: Tokens, case: str, order: str) -> set[Tokens]:
        """Return each matching phrase once per response."""
        excluded = self.blocked[case, order]
        return {
            gram
            for gram in ngrams(tokens, self.n)
            if gram in self.lookup and gram not in excluded
        }

    def score(self, matches: set[Tokens], god: str) -> tuple[bool, float]:
        """Return the assigned hit and the fraction of alternative profiles hit."""
        if god not in self.profiles:
            raise ValueError(f"Unknown profile {god}")
        found = {self.lookup[phrase] for phrase in matches}
        return god in found, len(found - {god}) / (len(self.profiles) - 1)
