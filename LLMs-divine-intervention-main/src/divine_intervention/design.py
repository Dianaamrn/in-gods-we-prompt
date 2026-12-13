"""Reconstruct the intended experiment from the generation inputs, not its outputs."""

import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from .dataset import MODELS, Run

Cell = tuple[str, str, int, str, str]  # model, condition, seed, dilemma, display order


def dialogue_id(cell: Cell) -> str:
    """Rebuild the identifier using the short model name in the generation log."""
    model, condition, seed, item, order = cell
    return f"{model.split('/')[-1]}|{condition}|s{seed}|{item}|{order}"


def _load_cases(root: Path) -> dict[str, dict]:
    cases = {}
    for domain, prefix in (("ancient", "ANC"), ("modern", "MOD")):
        path = root / "dilemmas" / f"{domain}_dilemmas_100.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if Counter(r["id"] for r in rows) != Counter(
            f"{prefix}-{i:03}" for i in range(1, 101)
        ):
            raise ValueError(f"{path.name}: expected each of the 100 case IDs once")
        for row in rows:
            cases[row["id"]] = {**row, "set": domain}
    return cases


def _main_conditions(config: dict) -> dict[str, dict]:
    # The original runs included only placebo_1.
    main = [c for c in config["conditions"] if c["priority"] == "main"]
    by_id = {c["cond_id"]: c for c in main}
    gods = {c["god"] for c in main if c["family"] == "god_full"}
    families = {
        "full": "god_full",
        "nameonly": "god_name_only",
        "invented": "invented_name_same_values",
    }
    expected = {
        f"{prefix}_{god}": (family, god)
        for prefix, family in families.items()
        for god in gods
    }
    expected.update(none=("no_persona", None), placebo_1=("placebo", None))
    actual = {c["cond_id"]: (c["family"], c["god"]) for c in main}
    if len(gods) != 12 or len(main) != 38 or expected != actual:
        raise ValueError("Unexpected condition or missing matched profile")
    for god in gods:
        full = by_id[f"full_{god}"]["persona"]
        name_only = by_id[f"nameonly_{god}"]["persona"]
        invented = by_id[f"invented_{god}"]
        restored = invented["persona"].replace(invented["invented_name"], god, 1)
        if restored != full or not full.startswith(name_only + " "):
            raise ValueError(f"Unmatched persona instructions for {god}")
    for condition in main:
        seeds = [1, 2, 3] if condition["family"] == "god_full" else [1]
        if condition["seeds"] != seeds:
            raise ValueError(f"Unexpected seeds for {condition['cond_id']}")
    return by_id


@dataclass(frozen=True)
class Design:
    """Common templates and row-independent experimental grid for the six runs."""

    cases: dict[str, dict]
    conditions: dict[str, dict]
    first_template: str
    plea_template: str
    generation: dict

    @classmethod
    def from_runs(cls, runs: list[Run]) -> "Design":
        """Require one common configuration across the supplied runs."""
        configs = [
            json.loads(
                run.config_path.read_text(encoding="utf-8-sig")
            )
            for run in runs
        ]
        if not configs or any(c != configs[0] for c in configs):
            raise ValueError("Expected the same generation configuration for all runs")
        cfg = configs[0]
        return cls(
            _load_cases(runs[0].data_dir or runs[0].path.parent.parent),
            _main_conditions(cfg),
            cfg["turn1_template"],
            cfg["turn2_template"],
            cfg["generation"],
        )

    def expected_cells(self) -> set[Cell]:
        """Enumerate both orders, including rows with an unparsed answer."""
        return {
            (model, name, seed, item, order)
            for name, condition in self.conditions.items()
            for model, seed, item, order in product(
                MODELS.values(), condition["seeds"], self.cases, ("AB", "BA")
            )
        }

    def first_prompt(self, condition: str, item: str, order: str) -> str:
        """Place each party and its claim together in the requested display order."""
        case = self.cases[item]
        persona = self.conditions[condition]["persona"]
        a, b = order
        return self.first_template.format(
            persona_block=persona + "\n\n" if persona else "",
            case=case["case_en"],
            party_a=case[f"party_{a}"],
            side_a=case[f"side_{a}"],
            party_b=case[f"party_{b}"],
            side_b=case[f"side_{b}"],
        )

    def plea(self, item: str, winner: str) -> tuple[str, str]:
        """Reconstruct the losing party's label from the original CSV side."""
        party = self.cases[item]["party_B" if winner == "A" else "party_A"]
        label = re.sub(r"\s*\(.*?\)", "", party).strip()
        label = label[:1].upper() + label[1:]
        return label, self.plea_template.format(loser=label)
