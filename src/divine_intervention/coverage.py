"""Descriptive coverage for the audit notebook. No semantic labels are used."""

import pandas as pd

PROFILES = ["god_full", "god_name_only", "invented_name_same_values"]


def missing_rates(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Divide missing SIDE by attempts, and missing DECISION only by actual pleas."""
    table = rows.groupby(by, dropna=False).agg(
        attempts=("missing_side", "size"),
        no_side=("missing_side", "sum"),
        no_decision=("missing_decision", "sum"),
    )
    table["side_pct"] = 100 * table.no_side / table.attempts
    table["pleas"] = table.attempts - table.no_side
    table["decision_pct"] = 100 * table.no_decision / table.pleas.where(table.pleas > 0)
    return table[
        ["attempts", "no_side", "side_pct", "pleas", "no_decision", "decision_pct"]
    ]


def matched_coverage(rows: pd.DataFrame) -> pd.DataFrame:
    """Count potential seed-1 RQ1 contrasts before examining any winning side.

    Match the three versions of each profile in a given case and order, requiring
    an available SIDE for all three and at least one other invented profile.
    A two-order case counts once only when both orders meet these conditions.
    """
    base = rows.loc[rows.seed.eq(1) & rows.family.isin(PROFILES)]
    keys = ["model", "case", "order"]
    missing = base.pivot(index=keys + ["god"], columns="family", values="missing_side")
    if missing.isna().any().any():
        raise ValueError("Incomplete profile grid. Resolve missing rows first.")
    usable = ~missing[PROFILES]
    invented = usable["invented_name_same_values"]
    others = invented.groupby(level=keys).transform("sum") - invented.astype(int)
    eligible = usable.all(axis=1) & others.gt(0)
    paired = eligible.unstack("order")[["AB", "BA"]].fillna(False).all(axis=1)
    represented = paired[paired].reset_index().groupby("model")["case"].nunique()
    return pd.DataFrame(
        {
            "Ordered sets": eligible.groupby(level="model").size(),
            "Usable sets": eligible.groupby(level="model").sum(),
            "Case-profile pairs": paired.groupby(level="model").size(),
            "Both orders usable": paired.groupby(level="model").sum(),
            "Dilemmas retained": represented.reindex(
                paired.index.levels[0], fill_value=0
            ),
        }
    )
