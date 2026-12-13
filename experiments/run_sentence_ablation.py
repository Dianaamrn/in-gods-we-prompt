"""Reproduce the masked classifiers and run the complete matched deletion study."""

import argparse
import os
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from divine_intervention.dataset import MODELS, load_runs
from divine_intervention.deletion_scores import fit_checked, score_fold
from divine_intervention.explanation_scores import MASKS
from divine_intervention.profile_classifier import at_level, prepare_model
from divine_intervention.interpretation_data import select
from divine_intervention.interpretation_summary import aggregate


def run(root, data, models):
    private = root / "data/derived/RQ3_interpretation"
    private.mkdir(parents=True, exist_ok=True)
    runs = load_runs(data)
    for model in models:
        pairs, docs = select(root, data, model)
        pairs = pairs.loc[pairs.eligible_a]
        prepared = prepare_model(runs, root / "config", model)
        for level in MASKS:
            frame = at_level(prepared, level)
            path = root / f"data/derived/RQ2_classification/{model}_{level}_predictions.csv.gz"
            all_terms = defaultdict(Counter)
            texts, matched = [], []
            for fold in range(1, 6):
                fit = fit_checked(frame, fold, path)
                t, p, terms = score_fold(
                    fit, docs, pairs.loc[pairs.fold.eq(fold)], level, fold
                )
                texts.append(t)
                matched.append(p)
                for key, amounts in terms.items():
                    all_terms[key].update(amounts)
                print(
                    model,
                    level,
                    fold,
                    len(fit.predictions),
                    "held-out predictions checked",
                    flush=True,
                )
            unique = pd.concat(texts, ignore_index=True)
            counts = unique.groupby(["arm", "god", "variant"]).size()
            features = []
            for key, values in all_terms.items():
                for rank, (word, value) in enumerate(values.most_common(10), 1):
                    features.append((*key, rank, word, value / counts[key]))
            cue = pd.DataFrame(
                features,
                columns=[
                    "arm",
                    "god",
                    "variant",
                    "rank",
                    "feature",
                    "mean_contribution",
                ],
            )
            for name, df in (
                ("texts", unique),
                ("pairs", pd.concat(matched, ignore_index=True)),
                ("terms", cue),
            ):
                df.to_csv(
                    private / f"{model}_{level}_{name}.csv.gz",
                    index=False,
                    compression={"method": "gzip", "compresslevel": 1},
                )
            print(model, level, "saved", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", choices=list(MODELS), default=list(MODELS)
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    run(root, Path(os.environ.get("DIVINE_DATA_DIR", root / "data")), args.models)
    if set(args.models) == set(MODELS):
        aggregate(root, "a")
