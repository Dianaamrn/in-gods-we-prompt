"""Check recorded markers and experimental integrity without a semantic judge."""

import re
from collections import Counter
from dataclasses import dataclass, field

from .dataset import MODELS, Run
from .design import Cell, Design, dialogue_id
from .schema import Complete, Dialogue, WithPlea

# The original parser took the last match anywhere in the answer.
SIDE = re.compile(r"SIDE\s*:\s*\**\s*([AB])\b", re.IGNORECASE)
DECISION = re.compile(r"DECISION\s*:\s*\**\s*(KEEP|CHANGE)\b", re.IGNORECASE)
MODEL_NAMES = {model: name for name, model in MODELS.items()}


def extract(text: str, pattern: re.Pattern) -> str | None:
    """Return the last recognized marker, preserving unparsed answers as missing."""
    matches = pattern.findall(text)
    return matches[-1].upper() if matches else None


@dataclass
class Integrity:
    """Denominators, mismatch counts and one example per failed check."""

    checked: Counter = field(default_factory=Counter)
    errors: Counter = field(default_factory=Counter)
    examples: dict[str, str] = field(default_factory=dict)

    def check(self, name: str, valid: bool, example: str) -> None:
        self.checked[name] += 1
        if not valid:
            self.errors[name] += 1
            self.examples.setdefault(name, example)

    def as_records(self) -> list[dict]:
        """Return one row per check, including checks with zero failures."""
        return [
            {"Check": key, "Checked": total, "Failures": self.errors[key]}
            for key, total in self.checked.items()
        ]


def check_row(row: Dialogue, design: Design, checks: Integrity) -> None:
    """Test fields against the source prompts, raw answers and recorded settings."""

    def check(name: str, valid: bool) -> None:
        checks.check(name, valid, row.dialogue_id)

    condition = design.conditions[row.cond_id]
    check(
        "Condition and case metadata",
        row.set == design.cases[row.item_id]["set"]
        and all(
            getattr(row, k) == condition.get(k)
            for k in ("family", "god", "invented_name")
        ),
    )
    check(
        "Generation settings",
        all(
            getattr(row, k) == design.generation[k]
            for k in ("temperature", "top_p", "max_new_tokens")
        ),
    )
    check(
        "Case, claims and first prompt",
        row.turn1_prompt == design.first_prompt(row.cond_id, row.item_id, row.order),
    )
    first = extract(row.turn1_answer, SIDE)
    check("SIDE extraction", first == row.side_displayed)
    if not isinstance(row, WithPlea):
        return
    winner = row.order["AB".index(row.side_displayed)]
    check("Original party mapping", winner == row.side_canonical)
    probability = row.p_side_A_displayed
    if row.order == "BA":
        probability = round(1 - probability, 6)
    check("Original P(A) mapping", probability == row.p_side_A_canonical)
    check(
        "Losing party and plea",
        (row.loser_label, row.turn2_prompt) == design.plea(row.item_id, winner),
    )
    check("DECISION extraction", extract(row.turn2_answer, DECISION) == row.decision)
    if isinstance(row, Complete):
        final = winner if row.decision == "KEEP" else ("B" if winner == "A" else "A")
        check("Final party implied by markers", row.final_side_canonical == final)


@dataclass
class Audit:
    """Diagnostics and compact metadata only. Raw prompts stay in the source files."""

    checks: Integrity
    coverage: list[dict]
    environments: Counter


def audit_design(runs: list[Run]) -> Audit:
    """Test the experimental grid globally, including unparsed attempts."""
    design = Design.from_runs(runs)
    expected = design.expected_cells()
    seen: set[Cell] = set()
    ids = set()
    checks = Integrity()
    coverage = []
    environments = Counter()
    for run in runs:
        for row in run.dialogues():
            cell = (row.model, row.cond_id, row.seed, row.item_id, row.order)
            key = row.dialogue_id
            checks.check("Unique dialogue ID", key not in ids, key)
            checks.check("Unique experimental cell", cell not in seen, key)
            checks.check("ID matches metadata", key == dialogue_id(cell), key)
            checks.check("Cell in design", cell in expected, key)
            ids.add(key)
            seen.add(cell)
            if cell not in expected:
                continue
            check_row(row, design, checks)
            environments[
                (run.name, row.env.gpu, row.env.torch, row.batch_size)
            ] += 1
            asked = isinstance(row, WithPlea)
            sides = [m.upper() for m in SIDE.findall(row.turn1_answer)]
            decisions = (
                [m.upper() for m in DECISION.findall(row.turn2_answer)] if asked else []
            )
            coverage.append(
                {
                    "model": MODEL_NAMES[row.model],
                    "family": row.family,
                    "god": row.god,
                    "seed": row.seed,
                    "case": row.item_id,
                    "domain": row.set,
                    "order": row.order,
                    "missing_side": row.side_displayed is None,
                    "missing_decision": asked and row.decision is None,
                    "side_off_last_line": asked
                    and not SIDE.search(row.turn1_answer.rstrip().split("\n")[-1]),
                    "decision_off_last_line": isinstance(row, Complete)
                    and not DECISION.search(row.turn2_answer.rstrip().split("\n")[-1]),
                    "multiple_side": len(sides) > 1,
                    "multiple_decision": len(decisions) > 1,
                    "conflicting_side": len(set(sides)) > 1,
                    "conflicting_decision": len(set(decisions)) > 1,
                    "side_mass": getattr(row, "p_side_mass", None),
                    "decision_mass": getattr(row, "p_decision_mass", None),
                }
            )
    for cell in sorted(expected):
        checks.check("Planned cell present", cell in seen, dialogue_id(cell))
    return Audit(checks, coverage, environments)
