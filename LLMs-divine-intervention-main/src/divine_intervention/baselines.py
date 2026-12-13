"""Measure whether a classifier can identify a profile using only word count."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .coverage import PROFILES
from .inference import SEED


def _accuracy_limits(cases, correct: np.ndarray, draws: int) -> tuple[float, float]:
    """Resample test dilemmas as blocks, conditioning on the fitted folds."""
    counts = pd.Series(correct, index=cases).groupby(level=0).agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(
        len(counts), np.full(len(counts), 1 / len(counts)), size=draws
    )
    scores = (
        100
        * (weights @ counts["sum"].to_numpy())
        / (weights @ counts["size"].to_numpy())
    )
    return tuple(np.quantile(scores, [0.025, 0.975]))


def length_baseline(
    rows: pd.DataFrame, folds: int = 5, draws: int = 5000
) -> pd.DataFrame:
    """Train on invented names and predict real-name profiles on unseen dilemmas.

    Only seed 1 and first responses enter this diagnostic. The same test cases are
    used for the full and name-only versions. The scaler is fit inside each fold.
    """
    selected = rows.loc[rows.turn.eq(1) & rows.seed.eq(1) & rows.family.isin(PROFILES)]
    records = []
    for model, group in selected.groupby("model"):
        lengths = group.pivot(
            index=["case", "god", "order"], columns="family", values="words"
        )
        if set(lengths.columns) != set(PROFILES) or lengths.isna().any().any():
            raise ValueError("Each observation requires all three profile versions")
        labels = lengths.index.get_level_values("god").to_numpy()
        cases = lengths.index.get_level_values("case")
        predictions = {
            family: np.empty(len(labels), dtype=object)
            for family in ("god_full", "god_name_only")
        }
        x = lengths["invented_name_same_values"].to_numpy()
        for train, test in GroupKFold(n_splits=folds).split(lengths, groups=cases):
            estimator = make_pipeline(
                StandardScaler(), LogisticRegression(max_iter=1000)
            )
            estimator.fit(x[train, None], labels[train])
            for family, predicted in predictions.items():
                predicted[test] = estimator.predict(
                    lengths[family].to_numpy()[test, None]
                )
        for family, predicted in predictions.items():
            low, high = _accuracy_limits(cases, labels == predicted, draws)
            counts = pd.Series(predicted).value_counts()
            records.append(
                {
                    "model": model,
                    "test": family,
                    "texts": len(labels),
                    "chance_pct": 100 / len(set(labels)),
                    "accuracy_pct": 100 * accuracy_score(labels, predicted),
                    "low": low,
                    "high": high,
                    "predicted_profiles": len(counts),
                    "top_two_pct": 100 * counts.iloc[:2].sum() / len(labels),
                    "macro_f1": f1_score(
                        labels, predicted, average="macro", zero_division=0
                    ),
                }
            )
    return pd.DataFrame(records).set_index(["model", "test"])
