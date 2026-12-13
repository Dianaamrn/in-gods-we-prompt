"""Stage 4B evaluation on the fixed Stage 4A grid and held-out Stage 3B scores."""

from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import MODELS
from .masking import LEVELS
from .pair_coverage import PAIR, summarize
from .pair_scoring import KEY, mapping_test, score_pairs, summarize_scores


def _load_pairs(root: Path) -> pd.DataFrame:
    """Verify coverage and mark exact matches across all three generators."""
    pairs = pd.read_csv(root / "data/derived/RQ3_matching/pairs.csv.gz")
    plan = pd.read_csv(root / "config/folds.csv", index_col="case")
    expected = plan.loc[~plan.preview, "fold"]
    if not pairs.case.map(expected).eq(pairs.fold).all() or set(pairs.model) != set(
        MODELS
    ):
        raise ValueError("Unexpected pair folds or model")
    if len(pairs) != 78012 or not pairs.groupby(KEY).size().eq(66).all():
        raise ValueError("Incomplete pair grid")
    pd.testing.assert_frame_equal(
        summarize(pairs, ["model", "fold"]),
        pd.read_csv(root / "results/RQ3/pair_coverage/by_fold.csv"),
        check_dtype=False,
        check_exact=False,
        atol=0.000051,
    )
    common = pairs.groupby(["case", "order", *PAIR])
    pairs["shared"] = common.strict.transform("sum").eq(3) & common.full_left.transform(
        "nunique"
    ).eq(1)
    if pairs.shared.sum() != 4708 * 3:
        raise ValueError("Shared winner subset differs from Stage 4A")
    return pairs


def _validate_predictions(pred: pd.DataFrame, model: str, level: str) -> None:
    labels = sorted(pred.god.unique())
    scores = pred[["score_" + g for g in labels]].to_numpy()
    if (
        len(pred) != 9456
        or len(labels) != 12
        or set(pred.model) != {model}
        or set(pred.level) != {level}
        or not np.isfinite(scores).all()
        or not np.array_equal(np.array(labels)[scores.argmax(axis=1)], pred.text)
    ):
        raise ValueError(f"Unexpected predictions for {model} {level}")


def pair_tables(root: Path, draws: int = 19999) -> dict[str, pd.DataFrame]:
    """Pool folds, bootstrap dilemmas and test the global profile mapping."""
    pairs = _load_pairs(root)
    results, details, permutations, folds = [], [], [], []
    for model in sorted(MODELS):
        grid = pairs[pairs.model.eq(model)]
        for level in LEVELS:
            pred = pd.read_csv(
                root / f"data/derived/RQ2_classification/{model}_{level}_predictions.csv.gz"
            )
            _validate_predictions(pred, model, level)
            scored = score_pairs(grid, pred)
            if (scored.full_both & scored.full_credit.eq(0)).any() or (
                scored.name_both & scored.name_credit.eq(0)
            ).any():
                raise ValueError(
                    "Individual preferences inconsistent with joint assignment"
                )
            results.append(
                summarize_scores(scored, diagnostics=True).assign(level=level)
            )
            same = scored.loc[scored.full_same]
            perm = mapping_test(same, pred.loc[pred.role.eq("test_full")], draws=draws)
            permutations.append({"model": model, "level": level, **perm})
            for rule in (
                "full_same",
                "full_different",
                "name_same",
                "name_different",
                "strict",
                "shared",
            ):
                part = scored.loc[scored[rule]]
                arms = (
                    ["full", "name"]
                    if rule in ("strict", "shared")
                    else [rule.split("_")[0]]
                )
                for arm in arms:
                    temp = part.assign(
                        joint=part[arm + "_credit"],
                        both=part[arm + "_both"],
                        ties=part[arm + "_credit"].eq(0.5),
                    )
                    for by, store in ((PAIR, details), (["fold"], folds)):
                        counts = temp.groupby(by).agg(
                            pairs=("case", "size"),
                            cases=("case", "nunique"),
                            joint_credit=("joint", "sum"),
                            ties=("ties", "sum"),
                            both_correct=("both", "sum"),
                            joint_rate=("joint", "mean"),
                            both_rate=("both", "mean"),
                        )
                        store.append(
                            counts.reset_index().assign(
                                model=model, level=level, rule=rule, arm=arm
                            )
                        )
    perm = pd.DataFrame(permutations)
    perm["adjusted_p"] = (perm.p * len(perm)).clip(upper=1)
    return {
        "estimates": pd.concat(results, ignore_index=True),
        "permutations": perm,
        "by_pair": pd.concat(details, ignore_index=True),
        "by_fold": pd.concat(folds, ignore_index=True),
    }
