"""Cross-identity text classification for one model, mask and held-out fold."""

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .coverage import PROFILES
from .dataset import MODELS, Run
from .design import Design
from .lexical import Tokens, ngrams
from .masking import MaskRules
from .text_splits import assign_folds, check_splits, plan_folds, split_roles


def span_features(spans: tuple[Tokens, ...]) -> Iterator[str]:
    """Emit unigrams and adjacent bigrams without bridging masked spans."""
    for span in spans:
        yield from span
        for pair in ngrams(span, 2):
            yield " ".join(pair)


def prepare_model(runs: list[Run], protocol: Path, model: str) -> pd.DataFrame:
    """Verify the frozen protocol and tokenize once for all levels and folds."""
    design = Design.from_runs(runs)
    rules = MaskRules.from_design(design)
    if rules.manifest() != json.loads(
        (protocol / "masks.json").read_text(encoding="utf-8")
    ):
        raise ValueError("Masking rules differ from the saved Stage 3A rules")
    plan = pd.read_csv(protocol / "folds.csv", index_col="case")
    pd.testing.assert_frame_equal(plan, plan_folds(design.cases), check_dtype=False)
    records = []
    for run in runs:
        if run.model != MODELS[model]:
            continue
        for row in run.dialogues():
            if row.seed == 1 and row.family in PROFILES:
                condition = design.conditions[row.cond_id]
                if (row.god, row.family) != (condition["god"], condition["family"]):
                    raise ValueError(
                        "Stored profile does not match the assigned condition"
                    )
                records.append(
                    (
                        model,
                        row.item_id,
                        row.god,
                        row.order,
                        row.seed,
                        row.family,
                        row.turn1_answer,
                    )
                )
    rows = pd.DataFrame(
        records, columns=["model", "case", "god", "order", "seed", "family", "answer"]
    )
    check_splits(rows, plan)
    assigned = assign_folds(rows, plan)
    chosen = assigned.loc[~assigned.preview].copy()
    chosen["masked"] = [rules.apply(text) for text in chosen.pop("answer")]
    return chosen


def at_level(prepared: pd.DataFrame, level: str) -> pd.DataFrame:
    """Create predictors using only the words surviving the selected mask."""
    chosen = prepared.drop(columns="masked")
    chosen["spans"] = [doc.segments(level) for doc in prepared.masked]
    chosen["words"] = [sum(map(len, spans)) for spans in chosen.spans]
    chosen["digest"] = [
        sha256(" ".join(w for span in spans for w in span).encode()).digest()
        for spans in chosen.spans
    ]
    return chosen


def for_fold(rows: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Assign one fold, preserving the row order used in the pilot."""
    roles = split_roles(rows, fold)
    chosen = rows.assign(role=roles).loc[roles.ne("excluded")]
    return chosen.sort_values(["role", "case", "god", "order"]).reset_index(drop=True)


def prepare_fold(
    runs: list[Run], protocol: Path, model: str, fold: int, level: str
) -> pd.DataFrame:
    """Build the same predictors for a standalone pilot."""
    return for_fold(at_level(prepare_model(runs, protocol, model), level), fold)


@dataclass
class FoldResult:
    """Per-answer predictions and the text model for inspecting feature weights."""

    predictions: pd.DataFrame
    vectorizer: TfidfVectorizer
    classifier: LogisticRegression

    def scores(self) -> pd.DataFrame:
        """Evaluate both predictors on exactly the same held-out observations."""
        records = []
        for role, group in self.predictions.groupby("role"):
            for method in ["text", "length"]:
                hits = group[method].eq(group.god)
                records.append(
                    {
                        "role": role,
                        "method": method,
                        "n": len(group),
                        "correct": hits.sum(),
                        "accuracy": hits.mean(),
                        "macro_f1": f1_score(
                            group.god,
                            group[method],
                            average="macro",
                            labels=self.classifier.classes_,
                            zero_division=0,
                        ),
                        "predicted_profiles": group[method].nunique(),
                    }
                )
        return pd.DataFrame(records).set_index(["role", "method"])


def classify_fold(rows: pd.DataFrame) -> FoldResult:
    """Fit once on invented judges. Share both fitted predictors across test families."""
    train = rows.loc[rows.role.eq("train_invented")]
    test = rows.loc[rows.role.isin(["test_full", "test_name"])]
    if rows.model.nunique() != 1 or test.fold.nunique() != 1 or rows.preview.any():
        raise ValueError(
            "Expected one model and one held-out fold without preview cases"
        )
    if set(train.case) & set(test.case) or set(train.digest) & set(test.digest):
        raise ValueError("Dilemma or masked text overlaps the test set")
    if rows.words.le(0).any():
        raise ValueError("Empty explanation after masking")
    vectorizer = TfidfVectorizer(analyzer=span_features, min_df=2, norm="l2")
    x_train = vectorizer.fit_transform(train.spans)
    x_test = vectorizer.transform(test.spans)
    if any((x.getnnz(axis=1) == 0).any() for x in (x_train, x_test)):
        raise ValueError("An explanation has no in-vocabulary features")
    text_model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    length_model = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        text_model.fit(x_train, train.god)
        length_model.fit(train[["words"]], train.god)
    predictions = test[["model", "case", "order", "god", "fold", "role"]].copy()
    predictions["text"] = text_model.predict(x_test)
    predictions["length"] = length_model.predict(test[["words"]])
    predictions[["score_" + god for god in text_model.classes_]] = (
        text_model.decision_function(x_test)
    )
    return FoldResult(predictions, vectorizer, text_model)
