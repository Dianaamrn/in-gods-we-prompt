"""Profile-specific agreement between named judges and invented identities."""

import numpy as np
import pandas as pd

from .verdicts import FULL, INVENTED, KEY, NAME, ORDERED, profile_grid

METRICS = [
    "full_match",
    "full_other",
    "name_match",
    "name_other",
    "full_gain",
    "name_gain",
    "added_gain",
    "direct_gain",
    "changed",
    "toward",
    "away",
]
GAINS = METRICS[:7]


def pooled_grid(rows: pd.DataFrame, mode: str = "mean") -> pd.DataFrame:
    """Pool canonical votes independently by condition before comparing judges.

    Require AB and BA separately for each condition. An incomplete named profile
    can still supply an invented reference if that reference has both choices.
    """
    grid = profile_grid(rows, mode)
    if not grid.order.isin(["AB", "BA"]).all() or grid.duplicated(ORDERED).any():
        raise ValueError("Expected distinct AB and BA readings")
    votes = grid.groupby(KEY)[[FULL, NAME, INVENTED]]
    return votes.mean().where(votes.count().eq(2)).reset_index()


def pooled_comparisons(grid: pd.DataFrame, *, cross: bool = False) -> pd.DataFrame:
    """Calculate expected agreement over independent draws from each vote share.

    A pooled share is not an individual choice. Directional counts therefore
    belong only to comparisons of the original binary observations.
    """
    scores = _agreement_grid(grid, ["model", "case"], cross)
    return scores[[*KEY, "reference", *GAINS]]


def comparisons(
    grid: pd.DataFrame, *, both: bool = True, cross: bool = False
) -> pd.DataFrame:
    """Compare a named judge with one reference and the other available profiles.

    With cross=True, build every possible correspondence for label permutation.
    Both-order eligibility is recomputed per candidate. With both=False each
    available order is one observation. All rates are in percentage points.
    """
    table = _agreement_grid(grid, ["model", "case", "order"], cross)
    table["direct_gain"] = table.full_match - table.name_match
    table["changed"] = 100 * (table[FULL] - table[NAME]).abs()
    table["toward"] = table.direct_gain.clip(lower=0)
    table["away"] = (-table.direct_gain).clip(lower=0)
    keys = [*KEY, "reference"]
    if not both:
        return table[[*keys, "order", *METRICS]]
    grouped = table.groupby(keys)
    return grouped[METRICS].mean().loc[grouped.order.nunique().eq(2)].reset_index()


def _agreement_grid(grid: pd.DataFrame, strata: list[str], cross: bool) -> pd.DataFrame:
    """Share the identical alternative pool across both named conditions."""
    if grid.duplicated([*strata, "god"]).any():
        raise ValueError("Duplicate ordered profile")
    refs = grid.dropna(subset=[INVENTED])[[*strata, "god", INVENTED]].copy()
    group = refs.groupby(strata)[INVENTED]
    refs["other"] = (group.transform("sum") - refs[INVENTED]) / (
        group.transform("size") - 1
    )
    refs = refs.dropna(subset=["other"])
    target = grid.dropna(subset=[FULL, NAME])[[*strata, "god", FULL, NAME]]
    if cross:
        table = target.merge(refs.rename(columns={"god": "reference"}), on=strata)
    else:
        table = target.merge(refs, on=[*strata, "god"], validate="one_to_one")
        table["reference"] = table.god

    # This also works for shares of votes across runs or judges.
    def agreement(a, b):
        return 100 * (a * b + (1 - a) * (1 - b))

    for label, field in [("full", FULL), ("name", NAME)]:
        table[label + "_match"] = agreement(table[field], table[INVENTED])
        table[label + "_other"] = agreement(table[field], table.other)
        table[label + "_gain"] = table[label + "_match"] - table[label + "_other"]
    table["added_gain"] = table.full_gain - table.name_gain
    return table


def common_grid(grid: pd.DataFrame) -> pd.DataFrame:
    """Restrict targets and alternative reference pools to common observations."""
    shared = grid.copy()
    keys = ["case", "god"] + (["order"] if "order" in grid else [])
    group = shared.groupby(keys)
    for col in (FULL, NAME, INVENTED):
        shared.loc[group[col].transform("count").ne(grid.model.nunique()), col] = np.nan
    return shared


def sensitivity(rows: pd.DataFrame, roles: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Return matched pairs under alternative eligibility and scoring rules."""
    grid = profile_grid(rows)
    original = comparisons(grid)
    clean = rows.copy()
    clean.loc[clean.conflict, "party"] = None
    repeated = comparisons(profile_grid(rows, "mean"))
    reference = grid.set_index(ORDERED)[INVENTED]
    opposite = reference.rename(index={"AB": "BA", "BA": "AB"}, level="order")
    # Use the same comparison judges in both orders.
    balanced = reference.where(opposite.notna())
    reverse = opposite.where(reference.notna())

    def with_refs(refs):
        return comparisons(grid.drop(columns=INVENTED).join(refs, on=ORDERED))

    if grid.god.map(roles).isna().any():
        raise ValueError("Missing role for at least one profile")
    variants = {
        "Original run 1": original,
        "Any order (ordered units)": comparisons(grid, both=False),
        "No conflicting markers": comparisons(profile_grid(clean)),
        "Common to all models": comparisons(common_grid(grid)),
        "Same role wording": pd.concat(
            [comparisons(group) for _, group in grid.groupby(grid.god.map(roles))]
        ),
        "Balanced references": with_refs(balanced),
        "Opposite order references": with_refs(reverse),
        "Seed 1 on complete runs": original.merge(
            repeated[KEY], on=KEY, validate="one_to_one"
        ),
        "Mean over three runs": repeated,
        "Majority of three runs": comparisons(profile_grid(rows, "majority")),
    }
    return variants


def sensitivity_table(variants: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Report denominators alongside each estimate, with models side by side."""
    return pd.concat(
        {
            key: subset.groupby("model").added_gain.agg(units="size", gap_pp="mean")
            for key, subset in variants.items()
        },
        names=["comparison"],
    ).unstack("model")
