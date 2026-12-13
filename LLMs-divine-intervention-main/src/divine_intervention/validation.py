"""Summarize structurally valid rows without filtering out failed generations."""

from collections import Counter
from dataclasses import dataclass

from .dataset import Run

STATUSES = (
    "ok",
    "no_side",
    "truncated_no_side",
    "no_decision",
    "truncated_no_decision",
)


@dataclass(frozen=True)
class RunSummary:
    """Counts for one source file, with marker availability kept apart from prose."""

    source: str
    statuses: Counter[str]
    first_texts: int
    second_texts: int
    unknown_revisions: int

    @property
    def rows(self) -> int:
        return self.statuses.total()

    @property
    def side_markers(self) -> int:
        return self.rows - self.statuses["no_side"] - self.statuses["truncated_no_side"]

    def counts(self) -> dict[str, int]:
        """Return the usable denominators before any paired analysis."""
        return {
            "Rows": self.rows,
            "First texts": self.first_texts,
            "SIDE": self.side_markers,
            "Plea replies": self.second_texts,
            "DECISION": self.statuses["ok"],
        }


def audit_run(run: Run) -> RunSummary:
    """Stream a complete run and count each available observation independently."""
    statuses = Counter()
    first_texts = second_texts = unknown_revisions = 0
    for row in run.dialogues():
        statuses[row.status] += 1
        first_texts += bool(row.turn1_answer.strip())
        if row.side_displayed is not None:
            second_texts += bool(row.turn2_answer.strip())
        unknown_revisions += row.model_revision == "unknown"
    if not statuses:
        raise ValueError(f"{run.path.name}: no dialogues")
    return RunSummary(
        run.name, statuses, first_texts, second_texts, unknown_revisions
    )
