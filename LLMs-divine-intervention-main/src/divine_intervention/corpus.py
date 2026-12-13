"""Descriptive corpus audit. Preserve document boundaries and matched keys."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import islice

import numpy as np
import pandas as pd

from .dataset import Run
from .design import Design
from .integrity import MODEL_NAMES
from .lexical import lexical_features
from .overlap import ValueIndex
from .preprocessing import responses


@dataclass
class CorpusAudit:
    """One feature row per observed turn and aggregate lexical counts."""

    features: pd.DataFrame
    vocabulary: dict[tuple[str, int], int]
    phrases: Counter

    def summary(self) -> pd.DataFrame:
        """Give each response equal weight within its own model and turn."""
        table = self.features.groupby(["model", "turn"]).agg(
            texts=("case", "size"),
            usable=("mattr40", "count"),
            raw_ttr=("ttr", "mean"),
            mattr40=("mattr40", "mean"),
            repeat2=("repeat2", "mean"),
            repeat3=("repeat3", "mean"),
        )
        table.insert(2, "vocabulary", [self.vocabulary[key] for key in table.index])
        return table

    def openings(self) -> pd.DataFrame:
        """Find the most frequent first three words per model and turn."""
        result = []
        for (model, turn), group in self.features.groupby(["model", "turn"]):
            counts = group.opening.value_counts()
            if counts.empty:
                continue
            result.append(
                {
                    "model": model,
                    "turn": turn,
                    "opening": counts.index[0],
                    "dilemmas": group.loc[
                        group.opening.eq(counts.index[0]), "case"
                    ].nunique(),
                    "texts": int(counts.iloc[0]),
                    "percent": 100 * counts.iloc[0] / len(group),
                }
            )
        return pd.DataFrame(result).set_index(["model", "turn"])


def audit_corpus(runs: list[Run], limit_per_run: int | None = None) -> CorpusAudit:
    """Stream source records once. A limit is useful for a smoke test only."""
    design = Design.from_runs(runs)
    four = ValueIndex.from_design(design, 4)
    five = ValueIndex.from_design(design, 5)
    vocab = defaultdict(set)
    phrases = Counter()
    records = []
    for run in runs:
        model = MODEL_NAMES[run.model]
        for row in islice(run.dialogues(), limit_per_run):
            name = row.invented_name or row.god
            for turn, text in responses(row):
                tokens = text.tokens
                vocab[model, turn].update(tokens)
                features = {
                    "model": model,
                    "turn": turn,
                    "case": row.item_id,
                    "order": row.order,
                    "seed": row.seed,
                    "god": row.god,
                    "family": row.family,
                    "opening": " ".join(tokens[:3]) if len(tokens) >= 3 else None,
                    **lexical_features(tokens),
                }
                if row.god:
                    matches = four.hits(tokens, row.item_id, row.order)
                    longer = five.hits(tokens, row.item_id, row.order)
                    own, other = four.score(matches, row.god)
                    features.update(
                        name_hit=100 * int(name.casefold() in tokens),
                        name_incl_possessive=100
                        * int(
                            name.casefold() in tokens
                            or name.casefold() + "'s" in tokens
                        ),
                        own4=100 * int(own),
                        other4=100 * other,
                        own5=100 * int(five.score(longer, row.god)[0]),
                    )
                    if turn == 1 and row.seed == 1 and row.family == "god_full":
                        phrases.update(
                            (model, " ".join(p))
                            for p in matches
                            if four.lookup[p] == row.god
                        )
                records.append(features)
    return CorpusAudit(
        pd.DataFrame.from_records(records),
        {key: len(words) for key, words in vocab.items()},
        phrases,
    )


def profile_rates(rows: pd.DataFrame) -> pd.DataFrame:
    """Measure direct name and value cues in balanced seed-1 first responses."""
    subset = rows.loc[rows.turn.eq(1) & rows.seed.eq(1) & rows.god.notna()]
    return subset.groupby(["model", "family"]).agg(
        texts=("case", "size"),
        named_pct=("name_hit", "mean"),
        incl_possessive_pct=("name_incl_possessive", "mean"),
        own4_pct=("own4", "mean"),
        other4_pct=("other4", "mean"),
        own5_pct=("own5", "mean"),
    )


def paired_features(
    rows: pd.DataFrame, draws: int = 5000, seed: int = 20261213
) -> pd.DataFrame:
    """Full minus name-only change in points, with whole-dilemma bootstraps.

    Require both texts for each metric. Short responses only drop from the
    windowed comparison. Cases retain equal weight after averaging valid pairs.
    """
    labels = ["god_full", "god_name_only"]
    selected = rows.loc[rows.turn.eq(1) & rows.seed.eq(1) & rows.family.isin(labels)]
    metrics = ["mattr40", "repeat2", "repeat3", "own4"]
    pairs = selected.pivot(
        index=["model", "case", "god", "order"], columns="family", values=metrics
    )
    diff = pairs.xs(labels[0], level=1, axis=1) - pairs.xs(labels[1], level=1, axis=1)
    rng = np.random.default_rng(seed)
    result = []
    for model, group in diff.groupby(level="model"):
        for metric in metrics:
            valid = group[metric].dropna()
            effects = valid.groupby(level="case").mean()
            if effects.empty:
                continue
            estimates = rng.choice(effects.to_numpy(), size=(draws, len(effects))).mean(
                axis=1
            )
            lower, upper = np.quantile(estimates, [0.025, 0.975])
            result.append(
                {
                    "model": model,
                    "metric": metric,
                    "pairs": len(valid),
                    "cases": len(effects),
                    "gap_pp": effects.mean(),
                    "lower_95": lower,
                    "upper_95": upper,
                }
            )
    return pd.DataFrame(result).set_index(["model", "metric"])
