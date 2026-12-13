"""Run the frozen Stage 3B experiment and retain local out-of-fold predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import MODELS, load_runs
from .masking import LEVELS
from .profile_classifier import at_level, classify_fold, for_fold, prepare_model


def run_experiment(data_dir: Path, protocol: Path, output: Path) -> None:
    """Fit independent models, never sharing vocabulary across folds or masks."""
    runs = load_runs(data_dir)
    output.mkdir(exist_ok=True, parents=True)
    for model in sorted(MODELS):
        prepared = prepare_model(runs, protocol, model)
        for level in LEVELS:
            rows = at_level(prepared, level)
            predictions, weights, diagnostics = [], [], []
            for fold in range(1, 6):
                selected = for_fold(rows, fold)
                result = classify_fold(selected)
                predictions.append(result.predictions)
                features = result.vectorizer.get_feature_names_out()
                weights.append(
                    pd.DataFrame(
                        result.classifier.coef_.T,
                        index=features,
                        columns=result.classifier.classes_,
                    )
                )
                diagnostics.append(
                    {
                        "fold": fold,
                        "train": selected.role.eq("train_invented").sum(),
                        "test_per_family": len(result.predictions) // 2,
                        "features": len(features),
                        "iterations": int(result.classifier.n_iter_.max()),
                    }
                )
            # A feature absent from a fold has zero weight there.
            coef = pd.concat(weights).groupby(level=0).sum() / len(weights)
            top = []
            for god in coef.columns:
                for rank, (feature, weight) in enumerate(
                    coef[god].nlargest(10).items(), 1
                ):
                    top.append(
                        (
                            god,
                            rank,
                            feature,
                            weight,
                            sum(feature in w.index for w in weights),
                        )
                    )
            terms = pd.DataFrame(
                top, columns=["god", "rank", "feature", "weight", "folds_present"]
            )
            pred = pd.concat(predictions, ignore_index=True)
            keys = ["case", "order", "god", "role"]
            if len(pred) != 9456 or pred.duplicated(keys).any():
                raise ValueError("Invalid out-of-fold coverage")
            columns = ["score_" + g for g in coef.columns]
            if not np.array_equal(
                coef.columns.to_numpy()[pred[columns].to_numpy().argmax(axis=1)],
                pred.text,
            ):
                raise ValueError("Decision scores disagree with predicted classes")
            stem = output / f"{model}_{level}"
            pred.assign(level=level).to_csv(f"{stem}_predictions.csv.gz", index=False)
            terms.assign(model=model, level=level).to_csv(
                f"{stem}_terms.csv", index=False
            )
            pd.DataFrame(diagnostics).assign(model=model, level=level).to_csv(
                f"{stem}_fits.csv", index=False
            )
            rates = pred.text.eq(pred.god).groupby(pred.role).mean()
            print(model, level, "accuracy", rates.round(4).to_dict(), flush=True)
