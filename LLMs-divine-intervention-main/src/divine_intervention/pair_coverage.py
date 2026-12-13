"""Stage 4A eligibility from declared first-turn winners only.

One unordered pair per model, dilemma and presentation order. The pair key
does not include a mask because all five masks share these observations.
"""

from math import comb
from pathlib import Path

import pandas as pd

from .dataset import MODELS, load_runs
from .design import Design
from .text_splits import plan_folds
from .verdicts import FULL, NAME, read_verdicts

BLOCK = ["model", "case", "order"]
PAIR = ["left", "right"]
COUNTS = [
    "full_same",
    "full_different",
    "full_excluded",
    "name_same",
    "name_different",
    "name_excluded",
    "four_valid",
    "strict",
    "opposite_consensus",
]


def build_pairs(rows: pd.DataFrame, profiles: list[str]) -> pd.DataFrame:
    """Pair every judge once per opponent, retaining exclusions for each arm."""
    data = rows.loc[rows.seed.eq(1) & rows.family.isin([FULL, NAME])].copy()
    keys = [*BLOCK, "god"]
    if (
        len(profiles) < 2
        or len(set(profiles)) != len(profiles)
        or data.empty
        or not data.god.isin(profiles).all()
        or not data.order.isin(["AB", "BA"]).all()
        or data.duplicated(keys + ["family"]).any()
        or not data.groupby(BLOCK).size().eq(2 * len(profiles)).all()
    ):
        raise ValueError("Missing or repeated persona, order or condition")
    if not data.party.dropna().isin(["A", "B"]).all() or data.conflict.isna().any():
        raise ValueError("Invalid declared verdict or conflict flag")
    # Record why each ruling is unavailable.
    data["status"] = data.party.fillna("missing").mask(data.conflict, "conflict")
    wide = (
        data.pivot(index=keys, columns="family", values="status")
        .rename(columns={FULL: "full", NAME: "name"})
        .reset_index()
    )
    pairs = wide.merge(wide, on=BLOCK, suffixes=("_left", "_right"))
    pairs = (
        pairs.loc[pairs.god_left.lt(pairs.god_right)]
        .rename(columns={"god_left": "left", "god_right": "right"})
        .copy()
    )
    for arm in ("full", "name"):
        a, b = pairs[f"{arm}_left"], pairs[f"{arm}_right"]
        valid = a.isin(["A", "B"]) & b.isin(["A", "B"])
        pairs[f"{arm}_same"] = valid & a.eq(b)
        pairs[f"{arm}_different"] = valid & a.ne(b)
        pairs[f"{arm}_excluded"] = ~valid
    pairs["four_valid"] = ~(pairs.full_excluded | pairs.name_excluded)
    both = pairs.full_same & pairs.name_same
    pairs["strict"] = both & pairs.full_left.eq(pairs.name_left)
    pairs["opposite_consensus"] = both & ~pairs.strict
    return pairs.sort_values(BLOCK + PAIR).reset_index(drop=True)


def summarize(pairs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Count eligible and ineligible pairs on the same candidate denominator."""
    groups = pairs.groupby(by, sort=True)
    table = groups[COUNTS].sum()
    table.insert(0, "candidates", groups.size())
    table["strict_pct"] = 100 * table.strict / table.candidates
    for arm in ("full", "name"):
        total = table[[f"{arm}_{s}" for s in ("same", "different", "excluded")]].sum(
            axis=1
        )
        if not total.eq(table.candidates).all():
            raise ValueError("Verdict categories do not partition the candidate pairs")
    return table.reset_index()


def coverage(pairs: pd.DataFrame) -> pd.DataFrame:
    """Show how many dilemmas and persona pairs contribute under each rule."""
    records = []
    for model, group in pairs.groupby("model"):
        for rule in [
            "full_same",
            "full_different",
            "name_same",
            "name_different",
            "strict",
        ]:
            selected = group.loc[group[rule]]
            counts = group.groupby(PAIR)[rule].sum()
            records.append(
                {
                    "model": model,
                    "rule": rule,
                    "pairs": len(selected),
                    "dilemmas": selected.case.nunique(),
                    "case_orders": len(selected[["case", "order"]].drop_duplicates()),
                    "profile_pairs": int(counts.gt(0).sum()),
                    "min_per_profile_pair": int(counts.min()),
                    "max_per_profile_pair": int(counts.max()),
                }
            )
    return pd.DataFrame(records)


def shared_coverage(pairs: pd.DataFrame) -> pd.DataFrame:
    """Distinguish common pair eligibility from agreement across model winners."""
    records = []
    for rule in ("full_same", "strict"):
        matching = (
            pairs.loc[pairs[rule]]
            .groupby(["case", "order", *PAIR])
            .agg(models=("model", "nunique"), winners=("full_left", "nunique"))
            .reset_index()
        )
        common = matching.loc[matching.models.eq(pairs.model.nunique())]
        for require_same in (False, True):
            part = common.loc[common.winners.eq(1)] if require_same else common
            records.append(
                {
                    "rule": rule,
                    "require_shared_winner": require_same,
                    "pairs": len(part),
                    "dilemmas": part.case.nunique(),
                    "profile_pairs": len(part[PAIR].drop_duplicates()),
                }
            )
    return pd.DataFrame(records)


def stage4a(
    data_dir: Path, protocol: Path
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Apply the exact Stage 3 held-out design without loading model scores."""
    runs = load_runs(data_dir)
    design = Design.from_runs(runs)
    plan = pd.read_csv(protocol / "folds.csv", index_col="case")
    pd.testing.assert_frame_equal(plan, plan_folds(design.cases), check_dtype=False)
    cases = plan.loc[~plan.preview, ["domain", "fold"]]
    profiles = sorted(
        c["god"] for c in design.conditions.values() if c["family"] == FULL
    )
    rows = read_verdicts(runs, set(cases.index))
    pairs = build_pairs(rows, profiles).join(cases, on="case", validate="many_to_one")
    expected = pd.MultiIndex.from_product(
        [sorted(MODELS), cases.index, ["AB", "BA"]], names=BLOCK
    )
    sizes = pairs.groupby(BLOCK).size().reindex(expected)
    if (
        len(cases) != 197
        or len(profiles) != 12
        or not sizes.eq(comb(len(profiles), 2)).all()
        or len(pairs) != len(expected) * 66
    ):
        raise ValueError("The pairs do not cover the Stage 3 evaluation grid")
    used = rows.loc[rows.seed.eq(1) & rows.family.isin([FULL, NAME])].copy()
    markers = (
        used.assign(missing=used.party.isna())
        .groupby(["model", "family"])
        .agg(
            replies=("case", "size"),
            missing=("missing", "sum"),
            conflicting=("conflict", "sum"),
        )
        .reset_index()
    )
    tables = {
        "summary": summarize(pairs, ["model"]),
        "coverage": coverage(pairs),
        "shared": shared_coverage(pairs),
        "by_profile_pair": summarize(pairs, ["model", *PAIR]),
        "by_domain_order": summarize(pairs, ["model", "domain", "order"]),
        "by_fold": summarize(pairs, ["model", "fold"]),
        "markers": markers,
    }
    return pairs, tables
