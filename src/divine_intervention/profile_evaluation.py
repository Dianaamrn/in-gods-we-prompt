"""Evaluate held-out profile predictions with paired, dilemma-level uncertainty."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .dataset import MODELS
from .inference import SEED, intervals
from .masking import LEVELS

ROLES = ("test_full", "test_name")
KEY = ["model", "case", "order", "god", "fold"]
GROUP = ["model", "level", "role"]


def load_outputs(
    directory: Path, protocol: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Require the full balanced grid and the original evaluation folds."""
    predictions, terms, diagnostics = [], [], []
    for model in sorted(MODELS):
        for level in LEVELS:
            prefix = directory / f"{model}_{level}"
            pred = pd.read_csv(
                f"{prefix}_predictions.csv.gz",
                usecols=KEY + ["role", "level", "text", "length"],
            )
            features = pd.read_csv(f"{prefix}_terms.csv", keep_default_na=False)
            fits = pd.read_csv(f"{prefix}_fits.csv")
            for frame in (pred, features, fits):
                if set(frame.model) != {model} or set(frame.level) != {level}:
                    raise ValueError(f"Incorrect model or level in {prefix}")
            if (
                len(fits) != 5
                or set(fits.fold) != set(range(1, 6))
                or len(features) != 120
            ):
                raise ValueError("Incomplete fits or coefficients")
            predictions.append(pred)
            terms.append(features)
            diagnostics.append(fits)
    rows = pd.concat(predictions, ignore_index=True)
    plan = pd.read_csv(protocol / "folds.csv", index_col="case")
    targets = plan.loc[~plan.preview, "fold"]
    labels = set(rows.god)
    if (
        len(labels) != 12
        or len(targets) != 197
        or not rows.case.map(targets).eq(rows.fold).all()
        or set(rows.order) != {"AB", "BA"}
        or set(rows.role) != set(ROLES)
        or not rows.text.isin(labels).all()
        or not rows.length.isin(labels).all()
        or rows.duplicated(KEY + ["level", "role"]).any()
        or len(rows) != len(MODELS) * len(LEVELS) * 2 * len(targets) * 12 * 2
    ):
        raise ValueError("Missing or repeated answers, invalid classes or fold leakage")
    return (
        rows,
        pd.concat(terms, ignore_index=True),
        pd.concat(diagnostics, ignore_index=True),
    )


def confusion(block: pd.DataFrame) -> pd.DataFrame:
    """Full count matrix with true profiles in rows and predictions in columns."""
    labels = sorted(block.god.unique())
    return pd.crosstab(block.god, block.text).reindex(
        index=labels, columns=labels, fill_value=0
    )


def correspondence(matrix: np.ndarray, draws: int = 19999, seed: int = SEED) -> float:
    """One-sided permutation test of the mapping between the two sets of identities.

    Each shuffle reassigns all twelve labels consistently across cases and folds.
    Scores stay fixed. This tests matching of profiles, conditional on the fitted models.
    """
    idx = np.arange(len(matrix))
    permutations = np.random.default_rng(seed).permuted(
        np.tile(idx, (draws, 1)), axis=1
    )
    null = matrix[idx, permutations].sum(axis=1)
    return (1 + np.count_nonzero(null >= np.trace(matrix))) / (draws + 1)


def performance(rows: pd.DataFrame) -> pd.DataFrame:
    """Pool predictions, including both orders, before computing macro-F1 and accuracy."""
    records = []
    for (model, level, role), block in rows.groupby(GROUP):
        hits = block[["text", "length"]].eq(block.god, axis=0).astype(int)
        limits = intervals(block[["model", "case"]].join(hits), ["text", "length"]).loc[
            model
        ]
        p = correspondence(confusion(block).to_numpy())
        for method in ["text", "length"]:
            rec = limits.loc[method]
            records.append(
                {
                    "model": model,
                    "level": level,
                    "role": role,
                    "method": method,
                    "cases": int(rec.cases),
                    "n": len(block),
                    "correct": int(hits[method].sum()),
                    "accuracy": rec.estimate,
                    "low": rec.low,
                    "high": rec.high,
                    "macro_f1": f1_score(
                        block.god, block[method], average="macro", zero_division=0
                    ),
                    "p_mapping": p if method == "text" else np.nan,
                }
            )
    scores = pd.DataFrame(records)
    scores["p_adjusted"] = (scores.p_mapping * scores.p_mapping.count()).clip(upper=1)
    return scores


def paired_effects(rows: pd.DataFrame) -> pd.DataFrame:
    """Resample the same cases for each paired accuracy contrast, keeping both orders."""
    hits = rows.assign(
        **{
            method: rows[method].eq(rows.god).astype(int)
            for method in ["text", "length"]
        }
    )
    grid = hits.pivot(index=KEY, columns=["role", "level"], values=["text", "length"])
    if grid.isna().any().any():
        raise ValueError("All contrasts require matched texts")
    full, name = grid.text.test_full, grid.text.test_name
    comparisons = []
    for i, level in enumerate(LEVELS):
        effects = pd.DataFrame(
            {
                "full_minus_name": full[level] - name[level],
                "full_minus_length": full[level] - grid.length.test_full[level],
                "name_minus_length": name[level] - grid.length.test_name[level],
            }
        )
        if i:
            effects["full_loss_from_previous"] = full[LEVELS[i - 1]] - full[level]
            effects["name_loss_from_previous"] = name[LEVELS[i - 1]] - name[level]
        comparisons.append(
            intervals(effects.reset_index(), list(effects))
            .reset_index()
            .assign(level=level)
        )
    return pd.concat(comparisons, ignore_index=True)


def recall_by_profile(rows: pd.DataFrame) -> pd.DataFrame:
    """Distinguish recognition of each profile from overprediction of its label."""
    truth = (
        rows.assign(correct=rows.god.eq(rows.text))
        .groupby(GROUP + ["god"])
        .correct.agg(["sum", "size", "mean"])
        .rename(columns={"sum": "correct", "size": "n", "mean": "recall"})
    )
    guesses = rows.groupby(GROUP + ["text"]).size().rename_axis(index=GROUP + ["god"])
    truth["predicted"] = guesses.reindex(truth.index, fill_value=0)
    truth["precision"] = truth.correct / truth.predicted.replace(0, np.nan)
    return truth.reset_index()


def cue_table(terms: pd.DataFrame, level: str, top: int = 3) -> pd.DataFrame:
    """List features with the highest mean signed coefficient over training folds."""
    chosen = terms.loc[terms.level.eq(level) & terms["rank"].le(top)]
    return (
        chosen.sort_values("rank")
        .groupby(["god", "model"])
        .feature.agg(", ".join)
        .unstack()
    )


def confusion_counts(rows: pd.DataFrame) -> pd.DataFrame:
    """Return all 12 by 12 counts for each model, mask and test condition."""
    tables = []
    for (model, level, role), block in rows.groupby(GROUP):
        counts = confusion(block).rename_axis(columns=None).reset_index()
        tables.append(counts.assign(model=model, level=level, role=role))
    return pd.concat(tables, ignore_index=True)


def build_tables(directory: Path, protocol: Path) -> dict[str, pd.DataFrame]:
    """Reconstruct report tables from local predictions, without retraining."""
    rows, terms, fits = load_outputs(directory, protocol)
    return {
        "accuracy": performance(rows),
        "contrasts": paired_effects(rows),
        "profiles": recall_by_profile(rows),
        "confusions": confusion_counts(rows),
        "top_features": terms,
        "fits": fits,
    }
