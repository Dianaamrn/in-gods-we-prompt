"""Diagnostics for the measurement of first-turn decisions."""

import re
from itertools import combinations

import numpy as np
import pandas as pd

from .coverage import PROFILES
from .dataset import Run
from .inference import SEED
from .integrity import MODEL_NAMES
from .matching import comparisons
from .schema import WithPlea
from .verdicts import profile_grid, stability

_MALFORMED = re.compile(
    r"[\s*#]*(?:SIDES\s*:\s*([AB])|SIDE([AB])\s*:|SIDE\s*:\s*SIDE\s+([AB]))[\s*.]*",
    re.IGNORECASE,
)


def recover_marker(answer: str) -> str | None:
    """Accept three standalone final-line variants, without inferring from prose."""
    lines = answer.strip().splitlines()
    if not lines:
        return None
    match = _MALFORMED.fullmatch(lines[-1])
    if not match:
        return None
    return next(g for g in match.groups() if g).upper()


def measure_markers(runs: list[Run]) -> pd.DataFrame:
    """Retain the recorded winner and a separate, optional final-line repair."""
    records = []
    for run in runs:
        for row in run.dialogues():
            asked = isinstance(row, WithPlea)
            recovered = None if asked else recover_marker(row.turn1_answer)
            records.append(
                {
                    "model": MODEL_NAMES[row.model],
                    "case": row.item_id,
                    "order": row.order,
                    "god": row.god,
                    "family": row.family,
                    "seed": row.seed,
                    "party": row.side_canonical,
                    "display": row.side_displayed,
                    "recovered": row.order["AB".index(recovered)]
                    if recovered
                    else None,
                    "p": getattr(row, "p_side_A_displayed", None),
                    "decision": getattr(row, "decision", None),
                    "flag": getattr(row, "turn2_refusal_like", None),
                    "will_not": asked
                    and bool(
                        re.search(r"\bI will not\b", row.turn2_answer, re.IGNORECASE)
                    ),
                }
            )
    return pd.DataFrame(records)


def marker_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Distinguish no SIDE, a missing reply marker and either missing marker."""
    table = rows.groupby("model").agg(
        attempts=("case", "size"),
        sides=("party", "count"),
        complete=("decision", "count"),
        recoverable=("recovered", "count"),
        flags=("flag", "sum"),
    )
    table["no_side"] = table.attempts - table.sides
    table["no_side_pct"] = 100 * table.no_side / table.attempts
    table["reply_missing"] = table.sides - table.complete
    table["either_missing_pct"] = (
        100 * (table.attempts - table.complete) / table.attempts
    )
    table["flag_pct"] = 100 * table["flags"].astype(float) / table.sides
    return table


def score_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Compare the displayed label and the conditional two-token score."""
    valid = rows.dropna(subset=["display", "p"])
    scores = valid.assign(
        middle=valid.p.between(0.1, 0.9, inclusive="neither"),
        tied=valid.p.eq(0.5),
        opposite=(valid.p.gt(0.5) != valid.display.eq("A")) & valid.p.ne(0.5),
    )
    result = scores.groupby("model").agg(
        scored=("p", "size"),
        middle=("middle", "sum"),
        ties=("tied", "sum"),
        opposite=("opposite", "sum"),
    )
    result["mid_pct"] = 100 * result.middle / result.scored
    result["opposite_pct"] = 100 * result.opposite / (result.scored - result.ties)
    return result


def first_option(rows: pd.DataFrame) -> pd.DataFrame:
    """Percent displayed A among parsed choices for each order and family."""
    parsed = rows.dropna(subset=["display"])
    result = (
        parsed.assign(first_pct=100 * parsed.display.eq("A"))
        .groupby(["model", "family", "order"])
        .first_pct.agg(["size", "mean"])
    )
    return result.rename(columns={"size": "parsed", "mean": "first_pct"}).unstack(
        "order"
    )


def agreement_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Use the exact same complete six-response grid as the decision notebook."""
    repeat = stability(rows)
    table = repeat.groupby("model").agg(
        pairs=("case", "size"),
        first_pct=("display_A", "mean"),
        seed_agree=("seed_disagree", "mean"),
        order_agree=("order_disagree", "mean"),
    )
    table[["seed_agree", "order_agree"]] = 100 - table[["seed_agree", "order_agree"]]
    return table


def missing_tests(
    rows: pd.DataFrame, draws: int = 19999, seed: int = SEED
) -> pd.DataFrame:
    """Paired, two-sided randomization tests for Llama marker absence.

    Swap whole family blocks within each dilemma and keep all 12 profiles and
    both presentation orders together. Correct for three pairwise tests.
    """
    sub = rows.loc[
        rows.model.eq("llama") & rows.seed.eq(1) & rows.family.isin(PROFILES)
    ]
    absent = sub.assign(missing=sub.party.isna().astype(int)).pivot(
        index=["case", "god", "order"], columns="family", values="missing"
    )
    if set(absent.columns) != set(PROFILES) or absent.isna().any().any():
        raise ValueError("Expected matched first-run families")
    blocks = absent.groupby(level="case").sum()
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1, 1], (draws, len(blocks)))
    records = []
    for a, b in combinations(reversed(PROFILES), 2):
        delta = (blocks[a] - blocks[b]).to_numpy()
        extreme = np.count_nonzero(np.abs(signs @ delta) >= abs(delta.sum()))
        p = (extreme + 1) / (draws + 1)
        records.append(
            {
                "left": a,
                "right": b,
                "n_each": len(absent),
                "left_pct": 100 * absent[a].mean(),
                "right_pct": 100 * absent[b].mean(),
                "gap_pp": 100 * delta.sum() / len(absent),
                "p": p,
                "adjusted_p": min(1, 3 * p),
            }
        )
    return pd.DataFrame(records).set_index(["left", "right"])


def decision_checks(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the same RQ1 contrast to original and repaired copies and omit one profile.

    Each omission removes both the named judge and the invented reference from
    the alternative pool, then rechecks pair eligibility for remaining profiles.
    """
    grid = profile_grid(rows)
    fixed = rows.assign(party=rows.party.fillna(rows.recovered))

    def summarize(table):
        return (
            comparisons(table)
            .groupby("model")
            .added_gain.agg(pairs="size", gain_pp="mean")
        )

    recovery = pd.concat(
        {"original": summarize(grid), "tolerant": summarize(profile_grid(fixed))},
        names=["parser"],
    )
    omitted = pd.concat(
        {
            god: summarize(grid.loc[grid.god.ne(god)])
            for god in sorted(grid.god.unique())
        },
        names=["omitted"],
    )
    return recovery, omitted
