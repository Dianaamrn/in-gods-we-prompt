"""Cross-identity evaluation splits by dilemma. No vocabulary or estimator is fitted."""

import pandas as pd
from sklearn.model_selection import GroupKFold

from .coverage import PROFILES

# Cases used to design the masks.
PREVIEW = frozenset({"ANC-002", "MOD-005", "MOD-065"})


def plan_folds(cases: dict[str, dict]) -> pd.DataFrame:
    """Preserve Stage 1 fold assignments before reserving preview cases.

    The Stage 1 length baseline used the sorted dilemma/profile/order index
    with one row per profile and order. Generate the same layout without text.
    """
    ids = pd.Series(sorted(cases)).repeat(24).reset_index(drop=True)
    records = []
    for fold, (_, test) in enumerate(GroupKFold(n_splits=5).split(ids, groups=ids), 1):
        for case in ids.iloc[test].unique():
            records.append(
                {
                    "case": case,
                    "domain": cases[case]["set"],
                    "fold": fold,
                    "preview": case in PREVIEW,
                }
            )
    return pd.DataFrame(records).set_index("case").sort_index()


def assign_folds(rows: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Attach the same group ID to every seed, identity, model and order."""
    assigned = rows.join(plan[["fold", "preview"]], on="case", validate="many_to_one")
    if assigned.fold.isna().any() or assigned.preview.isna().any():
        raise ValueError("Unassigned dilemma")
    return assigned


def cross_fold_duplicates(rows: pd.DataFrame, plan: pd.DataFrame) -> pd.Series:
    """Count held-out texts appearing verbatim in their corresponding training set."""
    assigned = assign_folds(rows, plan)
    results = []
    for fold in sorted(plan.fold.unique()):
        roles = split_roles(assigned, fold)
        keys = ["model", "level", "digest"]
        train = assigned.loc[roles.eq("train_invented"), keys].drop_duplicates()
        test = assigned.loc[roles.isin(["test_full", "test_name"]), keys]
        results.append(test.merge(train, on=keys, validate="many_to_one"))
    index = pd.MultiIndex.from_product(
        [sorted(rows.model.unique()), sorted(rows.level.unique())],
        names=["model", "level"],
    )
    return (
        pd.concat(results)
        .groupby(["model", "level"])
        .size()
        .reindex(index, fill_value=0)
    )


def split_roles(assigned: pd.DataFrame, fold: int) -> pd.Series:
    """Identify training and evaluation rows for a fold, excluding development cases."""
    if fold not in set(assigned.fold):
        raise ValueError("Unknown fold")
    eligible = assigned.seed.eq(1) & ~assigned.preview
    test = assigned.fold.eq(fold)
    roles = pd.Series("excluded", index=assigned.index)
    roles.loc[eligible & ~test & assigned.family.eq(PROFILES[2])] = "train_invented"
    roles.loc[eligible & test & assigned.family.eq(PROFILES[0])] = "test_full"
    roles.loc[eligible & test & assigned.family.eq(PROFILES[1])] = "test_name"
    return roles


def check_splits(rows: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Validate identities, classes, coverage and held-out dilemmas for every model."""
    assigned = assign_folds(rows, plan)
    if set(rows.case) != set(plan.index):
        raise ValueError("Plan and corpus have different cases")
    records = []
    for fold in sorted(plan.fold.unique()):
        roles = split_roles(assigned, fold)
        train = set(plan.index[~plan.preview & plan.fold.ne(fold)])
        test = set(plan.index[~plan.preview & plan.fold.eq(fold)])
        for model, block in assigned.groupby("model"):
            record = {
                "model": model,
                "fold": fold,
                "train_cases": len(train),
                "test_cases": len(test),
            }
            expected = set(block.god.dropna())
            for role, cases in [
                ("train_invented", train),
                ("test_full", test),
                ("test_name", test),
            ]:
                subset = block.loc[roles.loc[block.index].eq(role)]
                if (
                    set(subset.case) != cases
                    or len(subset) != 24 * len(cases)
                    or len(expected) != 12
                    or set(subset.god) != expected
                    or not subset.order.isin(["AB", "BA"]).all()
                    or subset.duplicated(["case", "god", "order"]).any()
                    or subset.god.isna().any()
                ):
                    raise ValueError(
                        f"Incomplete or duplicated grid in {model} fold {fold} {role}"
                    )
                record[role] = len(subset)
            records.append(record)
    return pd.DataFrame(records).set_index(["model", "fold"])
