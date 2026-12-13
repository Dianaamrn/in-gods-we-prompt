"""Sensitivity checks for declared and Mistral-read verdicts."""

from pathlib import Path

import numpy as np
import pandas as pd

from .inference import intervals
from .matching import pooled_comparisons, pooled_grid
from .pair_evaluation import _load_pairs
from .pair_scoring import score_pairs
from .verdicts import FULL, NAME


def sensitivity_checks(rows: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Compare original estimates and subsets with agreement on every retained ruling.

    Rebuild the eligible Stage 2 reference pool as well as named targets. For
    Stage 4, keep the same fitted M3a scores and check all four first rulings.
    Conditional selection can change the case mix. No marker is overwritten.
    """
    estimates = []
    data = rows.copy()
    data.loc[data.exposed1 | data.conflict1, "first_status"] = "excluded"
    filtered = data.assign(party=data.party.where(data.first_status.eq("agree")))
    for name, subset in [("original", data), ("agreement", filtered)]:
        gains = pooled_comparisons(pooled_grid(subset))
        estimates.append(
            intervals(gains, ["added_gain"])
            .reset_index()
            .assign(stage="2", sample=name)
        )
    pairs = _load_pairs(root)
    pairs = pairs[pairs.strict].copy()
    flags = data.loc[data.seed.eq(1) & data.family.isin([NAME, FULL])].pivot(
        index=["model", "case", "order", "god"], columns="family", values="first_status"
    )
    keep = flags[[NAME, FULL]].eq("agree").all(axis=1)
    pairs["agreed"] = True
    for side in ("left", "right"):
        keys = pd.MultiIndex.from_frame(
            pairs[["model", "case", "order", side]].rename(columns={side: "god"})
        )
        pairs["agreed"] &= keep.loc[keys].to_numpy()
    scores = []
    for model, block in pairs.groupby("model"):
        path = root / f"data/derived/RQ2_classification/{model}_M3a_predictions.csv.gz"
        predictions = pd.read_csv(path)
        if set(predictions.level) != {"M3a"}:
            raise ValueError("Expected Stage 3B primary M3a mask")
        scores.append(score_pairs(block, predictions))
    matches = pd.concat(scores, ignore_index=True)
    matches["full_minus_name"] = 100 * (matches.full_credit - matches.name_credit)
    matches["both_minus_name"] = 100 * (
        matches.full_both.astype(int) - matches.name_both.astype(int)
    )
    for name, subset in [("original", matches), ("agreement", matches[matches.agreed])]:
        estimates.append(
            intervals(subset, ["full_minus_name", "both_minus_name"])
            .reset_index()
            .assign(stage="4", sample=name)
        )
    results = pd.concat(estimates, ignore_index=True)
    reference = pd.read_csv(root / "results/RQ3/matched_explanations/estimates.csv").query(
        "level=='M3a' and rule=='strict'"
    )
    check = results.query("stage=='4' and sample=='original'").merge(
        reference, on=["model", "metric"], validate="one_to_one"
    )
    if len(check) != 6 or not np.allclose(check.estimate_x, 100 * check.estimate_y):
        raise ValueError("Original Stage 4 results do not reconcile")
    return results
