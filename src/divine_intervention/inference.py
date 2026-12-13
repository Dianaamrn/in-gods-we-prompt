"""Dilemma-cluster intervals and global profile correspondence tests."""

import numpy as np
import pandas as pd

SEED = 20261213


def intervals(
    rows: pd.DataFrame, metrics: list[str], draws: int = 5000, seed: int = SEED
) -> pd.DataFrame:
    """Bootstrap whole dilemmas, retaining the observed weighting of eligible pairs."""
    if rows[metrics].isna().any().any() or rows.empty:
        raise ValueError("Supply complete matched observations")
    records = []
    for model, block in rows.groupby("model"):
        grouped = block.groupby("case")
        counts = grouped.size().to_numpy()
        total = grouped[metrics].sum().to_numpy()
        rng = np.random.default_rng(seed)
        weights = rng.multinomial(
            len(counts), np.full(len(counts), 1 / len(counts)), size=draws
        )
        reps = (weights @ total) / (weights @ counts)[:, None]
        lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
        for i, metric in enumerate(metrics):
            records.append(
                {
                    "model": model,
                    "metric": metric,
                    "units": len(block),
                    "cases": len(counts),
                    "estimate": total[:, i].sum() / counts.sum(),
                    "low": lo[i],
                    "high": hi[i],
                }
            )
    return pd.DataFrame(records).set_index(["model", "metric"])


def permutation_test(
    candidates: pd.DataFrame, draws: int = 19999, seed: int = SEED
) -> pd.DataFrame:
    """Test a positive full-minus-name advantage specific to the correct profile.

    Use a single random bijection across all cases, keeping each invented judge's
    complete response pattern intact. Recalculate eligible denominators for each
    mapping by summing precomputed counts and effects. Adjust across models.
    """
    results = []
    for model, block in candidates.groupby("model"):
        gods = sorted(block.god.unique())
        groups = block.groupby(["god", "reference"]).added_gain.agg(["sum", "size"])

        totals, counts = [
            groups[column].unstack().reindex(index=gods, columns=gods).to_numpy()
            for column in ("sum", "size")
        ]
        if not np.all(counts > 0) or set(block.reference) != set(gods):
            raise ValueError("Need every named x invented profile combination")
        idx = np.arange(len(gods))
        observed = np.trace(totals) / np.trace(counts)
        rng = np.random.default_rng(seed)
        perm = rng.permuted(np.tile(idx, (draws, 1)), axis=1)
        null = totals[idx, perm].sum(axis=1) / counts[idx, perm].sum(axis=1)
        hits = np.count_nonzero(null >= observed - 1e-10)
        results.append(
            {
                "model": model,
                "observed": observed,
                "null_mean": null.mean(),
                "draws": draws,
                "at_least_observed": hits,
                "p": (1 + hits) / (1 + draws),
            }
        )
    result = pd.DataFrame(results).set_index("model")
    result["bonferroni_p"] = (result.p * len(result)).clip(upper=1)
    return result
