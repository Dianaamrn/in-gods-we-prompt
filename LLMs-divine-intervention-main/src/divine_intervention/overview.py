"""Aggregate descriptive checks for the study overview. All votes use party identity."""

from itertools import combinations

import pandas as pd

from .dataset import Run
from .inference import intervals
from .integrity import MODEL_NAMES
from .matching import pooled_grid
from .verdicts import FULL, INVENTED, KEY, NAME, profile_grid, stability


def between_models(rows: pd.DataFrame) -> pd.DataFrame:
    """Compare independent draws across orders and seeds on common complete profiles.

    Within a dilemma, use each other eligible profile once as the comparison
    for the second model. Averaging over the first model's profiles makes the
    comparison symmetric. Single-profile dilemmas have no such comparison.
    """
    votes = (
        pooled_grid(rows)
        .pivot(index=["case", "god"], columns="model", values=FULL)
        .dropna()
    )
    grouped = votes.groupby(level="case")
    other = (grouped.transform("sum") - votes).div(
        grouped.transform("size") - 1, axis=0
    )
    blocks = []
    for left, right in combinations(votes.columns, 2):
        p, q, r = votes[left], votes[right], other[right]
        same = 100 * (p * q + (1 - p) * (1 - q))
        different = 100 * (p * r + (1 - p) * (1 - r))
        blocks.append(
            pd.DataFrame(
                {
                    "model": f"{left}-{right}",
                    "same": same,
                    "other": different,
                    "gap": same - different,
                }
            )
            .dropna()
            .reset_index()
        )
    return pd.concat(blocks, ignore_index=True)


def versus_plain(rows: pd.DataFrame) -> pd.DataFrame:
    """Disagreement with the plain prompt on the same display order, in percent.

    Keep both orders and all prompts for each included case-profile. Average
    profiles within case before pooling, so a baseline is counted once per case.
    """
    controls = rows.loc[
        rows.family.isin(["placebo", "no_persona"]) & rows.seed.eq(1)
    ].copy()
    controls["vote"] = controls.party.map({"A": 1.0, "B": 0.0})
    base = controls.pivot(
        index=["model", "case", "order"], columns="family", values="vote"
    )
    table = (
        profile_grid(rows, "mean").join(base, on=["model", "case", "order"]).dropna()
    )
    metrics = [FULL, NAME, INVENTED, "placebo"]
    table[metrics] = 100 * table[metrics].sub(table.no_persona, axis=0).abs()
    groups = table.groupby(KEY)
    complete = groups[metrics].mean().loc[groups.order.nunique().eq(2)]
    return complete.groupby(level=["model", "case"]).mean().reset_index()


def profile_summary(rows: pd.DataFrame, runs: list[Run]) -> pd.DataFrame:
    """Use complete sextets for stability and every parsed full reply for CHANGE."""
    keys = ["model", "god"]
    stats = (
        stability(rows)
        .groupby(keys)
        .agg(
            complete_cases=("case", "size"),
            first=("display_A", "mean"),
            seed=("seed_disagree", "mean"),
            order=("order_disagree", "mean"),
        )
    )
    stats[["seed", "order"]] = 100 - stats[["seed", "order"]]
    replies = pd.DataFrame(
        [
            (MODEL_NAMES[run.model], row.god, row.decision == "CHANGE")
            for run in runs
            if run.group == "full_gods"
            for row in run.dialogues()
            if getattr(row, "decision", None) in ("KEEP", "CHANGE")
        ],
        columns=[*keys, "changed"],
    )
    totals = replies.groupby(keys).changed.agg(replies="size", changes="sum")
    totals["change"] = 100 * totals.changes / totals.replies
    return stats.join(totals, how="outer").reset_index()


def study_tables(rows: pd.DataFrame, runs: list[Run]) -> dict[str, pd.DataFrame]:
    """Build public tables without any row-level text or annotations."""
    return {
        "profiles": profile_summary(rows, runs),
        "models": intervals(
            between_models(rows), ["same", "other", "gap"]
        ).reset_index(),
        "plain": intervals(
            versus_plain(rows), [FULL, NAME, INVENTED, "placebo"]
        ).reset_index(),
    }
