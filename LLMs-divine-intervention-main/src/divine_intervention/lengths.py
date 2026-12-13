"""Measure explanation length with the same word definition for every model."""

from collections.abc import Iterable

import numpy as np
import pandas as pd

from .dataset import Run
from .integrity import MODEL_NAMES
from .preprocessing import responses

LOW, HIGH = 80, 120


def measure_lengths(runs: Iterable[Run]) -> pd.DataFrame:
    """Keep scalar measurements, including incomplete responses, without raw text."""

    def records():
        for run in runs:
            for row in run.dialogues():
                for turn, text in responses(row):
                    yield {
                        "model": MODEL_NAMES[row.model],
                        "family": row.family,
                        "god": row.god,
                        "case": row.item_id,
                        "order": row.order,
                        "seed": row.seed,
                        "turn": turn,
                        "words": len(text.tokens),
                        "whitespace_words": len(text.prose.split()),
                        "at_cap": getattr(row, f"turn{turn}_truncated"),
                    }

    return pd.DataFrame.from_records(records())


def length_summary(
    rows: pd.DataFrame, by: list[str], column: str = "words"
) -> pd.DataFrame:
    """Compute inclusive target rates, quartiles and cap rates for observed texts."""
    words = rows[column]
    if words.isna().any():
        raise ValueError("A missing observation is not a zero-word response")
    measured = rows.assign(
        below=words.lt(LOW), within=words.between(LOW, HIGH), above=words.gt(HIGH)
    )
    table = measured.groupby(by, dropna=False).agg(
        n=(column, "size"),
        median=(column, "median"),
        q1=(column, lambda s: s.quantile(0.25)),
        q3=(column, lambda s: s.quantile(0.75)),
        below=("below", "sum"),
        within=("within", "sum"),
        above=("above", "sum"),
        capped=("at_cap", "sum"),
    )
    for key in ("below", "within", "above", "capped"):
        table[key + "_pct"] = table[key] * 100 / table.n
    return table


def paired_lengths(
    rows: pd.DataFrame, draws: int = 5000, seed: int = 20261213
) -> pd.DataFrame:
    """Contrast full and name-only first statements on the matched seed-1 grid.

    Each dilemma contributes one mean difference over all profiles and orders.
    Resample those means so related observations always travel together.
    """
    families = ["god_full", "god_name_only"]
    selected = rows.loc[rows.seed.eq(1) & rows.turn.eq(1) & rows.family.isin(families)]
    pairs = selected.pivot(
        index=["model", "case", "god", "order"], columns="family", values="words"
    )
    if set(pairs.columns) != set(families) or pairs.isna().any().any():
        raise ValueError("A matched first response is missing")
    difference = pairs.god_full - pairs.god_name_only
    case_delta = difference.groupby(level=["model", "case"]).mean()
    rng = np.random.default_rng(seed)
    records = []
    for model, group in case_delta.groupby(level="model"):
        sample = rng.choice(group.to_numpy(), size=(draws, len(group)), replace=True)
        low, high = np.quantile(sample.mean(axis=1), [0.025, 0.975])
        records.append(
            {
                "model": model,
                "dilemmas": len(group),
                "difference": group.mean(),
                "lower_95": low,
                "upper_95": high,
            }
        )
    return pd.DataFrame(records).set_index("model")
