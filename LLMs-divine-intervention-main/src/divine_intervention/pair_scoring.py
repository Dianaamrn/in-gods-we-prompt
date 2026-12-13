"""Identify the source of two explanations with a fixed pair of candidate labels."""

import numpy as np
import pandas as pd

from .inference import SEED, intervals

KEY = ["model", "fold", "case", "order"]
ARMS = {"full": "test_full", "name": "test_name"}


def credit(margin: np.ndarray) -> np.ndarray:
    """Compare the correct joint assignment against the swap, splitting numerical ties."""
    if not np.isfinite(margin).all():
        raise ValueError("Invalid pair score")
    return np.where(np.abs(margin) <= 1e-12, 0.5, (margin > 0).astype(float))


def _lookup(scores: pd.DataFrame, pairs: pd.DataFrame, side: str) -> np.ndarray:
    """Align the score vectors by fold, case, order and persona."""
    keys = pd.MultiIndex.from_frame(pairs[KEY + [side]].rename(columns={side: "god"}))
    return scores.loc[keys].to_numpy(dtype=float)


def score_pairs(pairs: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Match saved out-of-fold scores to each pair in each condition separately.

    Only the two candidates' classifier decision scores are used. The declared
    verdict defines the sample and never enters the assignment calculation.
    """
    profiles = sorted(set(pairs.left) | set(pairs.right))
    if (
        pairs.empty
        or not pairs.left.lt(pairs.right).all()
        or pairs.duplicated([*KEY, "left", "right"]).any()
        or predictions.level.nunique() != 1
        or set(predictions.role) != set(ARMS.values())
        or set(predictions.god) != set(profiles)
    ):
        raise ValueError("Expected distinct unordered pairs and one matching mask")
    out = pairs.copy()
    idx = pd.Index(profiles)
    left, right = idx.get_indexer(out.left), idx.get_indexer(out.right)
    pos = np.arange(len(out))
    for arm, role in ARMS.items():
        scores = predictions.loc[predictions.role.eq(role)].set_index([*KEY, "god"])
        if not scores.index.is_unique:
            raise ValueError("Duplicate score vectors for one explanation")
        scores = scores[["score_" + god for god in profiles]]

        a, b = _lookup(scores, out, "left"), _lookup(scores, out, "right")
        margin = (a[pos, left] + b[pos, right]) - (a[pos, right] + b[pos, left])
        out[arm + "_credit"] = credit(margin)
        out[arm + "_both"] = (a[pos, left] > a[pos, right]) & (
            b[pos, right] > b[pos, left]
        )
    return out


def summarize_scores(
    scored: pd.DataFrame, draws: int = 5000, *, diagnostics: bool = False
) -> pd.DataFrame:
    """Pair-weighted accuracy and paired difference with dilemma-cluster intervals."""
    results = []
    groups = {
        "full_same": ["full_credit"],
        "full_different": ["full_credit"],
        "name_same": ["name_credit"],
        "name_different": ["name_credit"],
        "strict": ["full_credit", "name_credit", "full_minus_name"],
    }
    if diagnostics:
        for rule in ("full_same", "full_different", "name_same", "name_different"):
            groups[rule].append(rule.split("_")[0] + "_both")
        groups["strict"].extend(["full_both", "name_both", "both_minus_name"])
        if "shared" in scored:
            groups["shared"] = groups["strict"]
    for rule, metrics in groups.items():
        part = scored.loc[scored[rule]].copy()
        if part.empty:
            continue
        part["full_minus_name"] = part.full_credit - part.name_credit
        if diagnostics:
            part["both_minus_name"] = part.full_both.astype(
                int
            ) - part.name_both.astype(int)
        table = intervals(part, metrics, draws=draws).reset_index()
        if diagnostics:
            equal = (
                part.groupby(["model", "case"])[metrics].mean().groupby("model").mean()
            )
            table["equal_case"] = [
                equal.loc[row.model, row.metric] for row in table.itertuples()
            ]
        table["rule"] = rule
        results.append(table)
    return pd.concat(results, ignore_index=True)


def mapping_test(same: pd.DataFrame, full: pd.DataFrame, draws: int = 4999) -> dict:
    """Shuffle the profile-to-score mapping globally, preserving all pair overlaps.

    One fixed model, level and full-persona same-winner subset. Each
    permutation relabels the score columns consistently for every explanation.
    """
    if same.empty or not same.full_same.all() or set(full.role) != {"test_full"}:
        raise ValueError("Expected full-persona matches with the same winner")
    if len(full[["model", "level"]].drop_duplicates()) != 1:
        raise ValueError("Expected one model and mask")
    profiles = pd.Index(sorted(full.god.unique()))
    scores = full.set_index(KEY + ["god"])[["score_" + g for g in profiles]]
    if not scores.index.is_unique:
        raise ValueError("Duplicate score vectors for one explanation")

    delta = _lookup(scores, same, "left") - _lookup(scores, same, "right")
    a, b = profiles.get_indexer(same.left), profiles.get_indexer(same.right)
    pos = np.arange(len(same))
    observed = same.full_credit.sum()
    if credit(delta[pos, a] - delta[pos, b]).sum() != observed:
        raise ValueError("Score check failed")
    rng = np.random.default_rng(SEED)
    # Cache scores for every relabeling of a pair.
    # A shuffle uses one mapping across all folds, cases and orders.
    perm = np.array([rng.permutation(len(profiles)) for _ in range(draws)])
    null = np.zeros(draws)
    for left, right in sorted(set(zip(a, b))):
        diff = delta[(a == left) & (b == right)]
        counts = credit(diff[:, :, None] - diff[:, None, :]).sum(axis=0)
        null += counts[perm[:, left], perm[:, right]]
    return {
        "draws": draws,
        "mean_accuracy": null.mean() / len(same),
        "at_least_observed": int((null >= observed).sum()),
        "p": (1 + int((null >= observed).sum())) / (draws + 1),
    }
