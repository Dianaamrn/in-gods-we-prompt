"""First-turn declared choices and descriptive comparisons for RQ1."""

from itertools import combinations

import pandas as pd

from .coverage import PROFILES
from .dataset import Run
from .design import Design
from .integrity import MODEL_NAMES, SIDE

KEY = ["model", "case", "god"]
ORDERED = [*KEY, "order"]
FULL, NAME, INVENTED = PROFILES


def profile_roles(runs: list[Run]) -> dict[str, str]:
    """Verify that each invented identity preserves the full profile verbatim."""
    design = Design.from_runs(runs)
    versions = {
        (c["god"], c["family"]): c
        for c in design.conditions.values()
        if c["family"] in PROFILES
    }
    roles = {}
    for (god, family), card in versions.items():
        if family != FULL:
            continue
        invented = versions[god, INVENTED]
        prefix = versions[god, NAME]["persona"]
        if (
            not card["persona"].startswith(prefix + " As a judge, you favour ")
            or card["persona"].replace(god, invented["invented_name"], 1)
            != invented["persona"]
        ):
            raise ValueError(f"Unmatched profile wording for {god}")
        role = prefix.removeprefix(f"You are {god}, a ").removesuffix(
            " of ancient Greece."
        )
        if role not in {"god", "goddess"}:
            raise ValueError(f"Unexpected role for {god}")
        roles[god] = role
    return roles


def read_verdicts(runs: list[Run], cases: set[str] | None = None) -> pd.DataFrame:
    """Read the recorded party, never treating a missing marker as a vote for B."""
    records = []
    for run in runs:
        for row in run.dialogues():
            if cases is not None and row.item_id not in cases:
                continue
            if row.side_displayed is not None:
                party = row.order["AB".index(row.side_displayed)]
                if party != row.side_canonical:
                    raise ValueError(
                        f"Inconsistent presentation order for {row.dialogue_id}"
                    )
            records.append(
                {
                    "model": MODEL_NAMES[row.model],
                    "case": row.item_id,
                    "domain": row.set,
                    "god": row.god,
                    "family": row.family,
                    "order": row.order,
                    "seed": row.seed,
                    "party": row.side_canonical,
                    "display": row.side_displayed,
                    "conflict": len({s.upper() for s in SIDE.findall(row.turn1_answer)})
                    > 1,
                }
            )
    return pd.DataFrame.from_records(records)


def stability(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per full profile and case with all six markers.

    Compare all three seed pairs within each order, then orders within seed.
    Each case-profile contributes equally to both estimates.
    """
    full = rows.loc[rows.family.eq(FULL)]
    grid = full.pivot(index=KEY, columns=["order", "seed"], values="party")
    expected = pd.MultiIndex.from_product([["AB", "BA"], [1, 2, 3]])
    grid = grid.loc[:, expected].dropna()

    def rate(indicators):
        return 100 * pd.concat(indicators, axis=1).mean(axis=1)

    seeds = [1, 2, 3]
    repeat = rate(
        [
            grid[o, i].ne(grid[o, j])
            for o in ("AB", "BA")
            for i, j in combinations(seeds, 2)
        ]
    )
    swapped = rate([grid["AB", i].ne(grid["BA", i]) for i in seeds])
    first = rate([grid[o, i].eq(o[0]) for o, i in expected])
    return pd.DataFrame(
        {
            "seed_disagree": repeat,
            "order_disagree": swapped,
            "excess": swapped - repeat,
            "display_A": first,
        }
    ).reset_index()


def placebo_comparison(rows: pd.DataFrame) -> pd.DataFrame:
    """Compare the two non-profile controls without duplicating them across gods."""
    control = rows.loc[rows.family.isin(["placebo", "no_persona"]) & rows.seed.eq(1)]
    grid = control.pivot(
        index=["model", "case", "order"], columns="family", values="party"
    ).dropna()
    differences = (
        grid.placebo.ne(grid.no_persona).unstack("order")[["AB", "BA"]].dropna()
    )
    return (
        (100 * differences.astype(float).mean(axis=1))
        .rename("placebo_disagree")
        .reset_index()
    )


def profile_grid(rows: pd.DataFrame, mode: str = "first") -> pd.DataFrame:
    """Encode canonical A as one and B as zero. Keep missing choices missing.

    The mean of three votes measures agreement with a uniformly sampled full run.
    The majority measures agreement with the modal choice. Both require all three.
    """
    profiles = rows.loc[rows.family.isin(PROFILES)].copy()
    profiles["vote"] = profiles.party.map({"A": 1.0, "B": 0.0})
    full = profiles.loc[profiles.family.eq(FULL)].pivot(
        index=ORDERED, columns="seed", values="vote"
    )
    controls = profiles.loc[profiles.family.ne(FULL) & profiles.seed.eq(1)].pivot(
        index=ORDERED, columns="family", values="vote"
    )
    if mode == "first":
        vote = full[1]
    elif mode in ("mean", "majority"):
        vote = full[[1, 2, 3]].mean(axis=1, skipna=False)
        if mode == "majority":
            vote = vote.round()
    else:
        raise ValueError("Expected first, mean or majority")
    return controls.join(vote.rename(FULL), how="outer").reset_index()
