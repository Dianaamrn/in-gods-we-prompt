"""Shared scoring and intervals for the explanation comparisons."""

import numpy as np
import pandas as pd

SEED = 20261213
GODS = ("Aphrodite", "Athena", "Hera", "Zeus")
MASKS = ("M3a", "M4")
ARMS = ("full", "name")
KEY = ["case", "order", "god", "role"]


def credit(margin):
    return np.where(abs(margin) < 1e-12, 0.5, (margin > 0).astype(float))


def case_interval(df, column):
    """Cluster bootstrap the pair-weighted mean over whole sampled dilemmas."""
    group = df.groupby("case")[column].agg(["sum", "count"])
    ix = np.random.default_rng(SEED).integers(len(group), size=(5000, len(group)))
    means = group["sum"].to_numpy()[ix].sum(1) / group["count"].to_numpy()[ix].sum(1)
    return np.quantile(means, [0.025, 0.975])


def summarize(pairs, unique):
    """Average over comparisons and report paired changes relative to the intact text."""
    idx = ["level", "arm", "case", "order", "left", "right"]
    joined = pairs.merge(
        pairs[pairs.variant.eq("original")][idx + ["correct", "margin"]],
        on=idx,
        suffixes=("", "_base"),
        validate="many_to_one",
    )
    joined["change"] = joined.correct - joined.correct_base
    joined["vs_random"] = joined.correct - joined.random_correct
    joined["margin_vs_random"] = joined.margin - joined.random_margin
    group = ["level", "arm", "variant"]
    totals = []
    for key, block in joined.groupby(group, sort=False):
        low, high = case_interval(block, "vs_random")
        totals.append(
            dict(
                zip(group, key),
                cases=block.case.nunique(),
                pairs=len(block),
                pair_accuracy=block.correct.mean(),
                change=block.change.mean(),
                random_accuracy=block.random_correct.mean(),
                vs_random=block.vs_random.mean(),
                low=low,
                high=high,
                margin=block.margin.mean(),
                margin_vs_random=block.margin_vs_random.mean(),
            )
        )
    by_text = (
        unique.groupby(group)
        .agg(
            texts=("god", "size"),
            accuracy12=("correct", "mean"),
            random12=("random_correct", "mean"),
            words=("words", "mean"),
        )
        .reset_index()
    )
    unique = unique.assign(gap=unique.correct - unique.random_correct)
    ci = {key: case_interval(b, "gap") for key, b in unique.groupby(group)}
    by_text[["low12", "high12"]] = [
        ci[key] for key in by_text[group].itertuples(index=False, name=None)
    ]
    return pd.DataFrame(totals).merge(by_text, on=group, validate="one_to_one")
