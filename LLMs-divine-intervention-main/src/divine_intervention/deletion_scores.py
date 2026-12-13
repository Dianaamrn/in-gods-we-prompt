"""Fast, exact TF-IDF rescoring of many token deletions without refitting."""

from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .explanation_scores import ARMS, KEY, SEED, credit
from .occlusion import Document
from .profile_classifier import classify_fold, for_fold

VARIANTS = ("original", "no_opening", "no_closing", "no_intro", "body", "body_no_intro")
DRAWS = 30


def indicators(doc: Document, level: str, rng: np.random.Generator):
    """Rows hold six deletions, individual sentence removals, then 30 control blocks per edit."""
    visible = np.asarray(doc.visible(level))
    sentence = np.asarray(doc.sentence)[visible]
    first = sentence == 0
    last = sentence == len(doc.lines) - 1
    intro = np.isin(sentence, list(doc.intro))
    edits = np.array(
        [np.zeros_like(first), first, last, intro, first | last, first | last | intro]
    )
    lengths = edits[1:].sum(1)[:, None]
    n = len(visible)
    if np.any(lengths >= n):
        raise ValueError("An edit empties the text")
    starts = rng.integers(0, n + 1 - lengths, size=(len(lengths), DRAWS))
    offset = np.arange(n) - starts[:, :, None]
    random = (offset >= 0) & (offset < lengths[:, :, None])
    sentences = sentence == np.arange(len(doc.lines))[:, None]
    return visible, ~np.vstack([edits, sentences, random.reshape(-1, n)])


def local_matrix(doc, visible, keep, vocab, idf):
    """Count surviving unigrams and adjacent bigrams on a document-local vocabulary.

    No bigram bridges a removed position or a boundary from a stripped marker.
    The same original IDF and per-edit L2 normalization as Stage 3 apply.
    """
    words = [doc.masked.tokens[i] for i in visible]
    pairs = [
        i
        for i in range(len(words) - 1)
        if visible[i] + 1 == visible[i + 1] and visible[i + 1] not in doc.masked.breaks
    ]
    terms = words + [words[i] + " " + words[i + 1] for i in pairs]
    indices = np.array([vocab.get(term, -1) for term in terms])
    positions = np.flatnonzero(indices >= 0)
    order = positions[np.argsort(indices[positions])]
    columns, starts = np.unique(indices[order], return_index=True)
    mask = np.hstack([keep, keep[:, pairs] & keep[:, np.array(pairs, dtype=int) + 1]])
    counts = np.add.reduceat(mask[:, order], starts, axis=1, dtype=float)
    counts *= idf[columns]
    norm = np.linalg.norm(counts, axis=1, keepdims=True)
    # An empty vector leaves only the intercept.
    return columns, counts / np.where(norm == 0, 1, norm)


def fit_checked(frame, fold, path):
    """Recreate all held-out predictions before analyzing the strict subset."""
    fit = classify_fold(for_fold(frame, fold))
    pred = fit.predictions.set_index(KEY)
    ref = pd.read_csv(path).query("fold==@fold").set_index(KEY)
    scores = ["score_" + g for g in fit.classifier.classes_]
    if len(pred) != len(ref) or not np.allclose(
        pred[scores], ref.loc[pred.index, scores], atol=1e-7, rtol=0
    ):
        raise ValueError("Stage 3B score mismatch")
    return fit


def score_fold(fit, docs, pairs, level, fold):
    """Return one row per unique text and edit, plus paired scores and feature sums."""
    rng = np.random.default_rng(SEED + fold)
    clf = fit.classifier
    labels = list(clf.classes_)
    classes = {g: i for i, g in enumerate(labels)}
    vocab = fit.vectorizer.vocabulary_
    idf = fit.vectorizer.idf_
    names = fit.vectorizer.get_feature_names_out()
    lookup = fit.predictions.set_index(KEY)[["score_" + g for g in labels]].T.to_dict(
        "list"
    )
    opponents = defaultdict(list)
    for p in pairs.itertuples():
        for arm in ARMS:
            opponents[p.case, p.order, p.left, arm].append(classes[p.right])
            opponents[p.case, p.order, p.right, arm].append(classes[p.left])
    text_rows = []
    store = {}
    terms = defaultdict(Counter)
    n = len(VARIANTS)
    for key, rivals in sorted(opponents.items()):
        c, o, g, a = key
        doc = docs[key]
        true = classes[g]
        positions, keep = indicators(doc, level, rng)
        cols, x = local_matrix(doc, positions, keep, vocab, idf)
        scores = x @ clf.coef_[:, cols].T + clf.intercept_
        if not np.allclose(scores[0], lookup[c, o, g, "test_" + a], atol=1e-7, rtol=0):
            raise ValueError("Unedited scores failed reconstruction")
        if not store:
            # Check one complete document per fold against the reference calculation.
            spans = [doc.spans(level, set(positions[~row])) for row in keep]
            conventional = clf.decision_function(fit.vectorizer.transform(spans))
            if not np.allclose(scores, conventional, atol=1e-9, rtol=0):
                raise ValueError("Deletion differs from the original pipeline")
        # Use only rivals paired with this text.
        weights = clf.coef_[true, cols] - clf.coef_[np.ix_(rivals, cols)].mean(0)
        gap = scores[:, true] - scores[:, rivals].mean(1)
        if not np.isclose(
            weights @ x[0] + clf.intercept_[true] - clf.intercept_[rivals].mean(),
            gap[0],
        ):
            raise ValueError("Feature contributions do not explain classifier margin")
        for idx in (0, n - 1):
            values = weights * x[idx]
            terms[a, g, VARIANTS[idx]].update(
                {
                    names[col]: value
                    for col, value in zip(cols, values, strict=True)
                    if value
                }
            )
        influence = gap[0] - gap[n : n + len(doc.lines)]
        random = scores[n + len(doc.lines) :].reshape(n - 1, DRAWS, len(labels))
        store[key] = (scores[:n], random)
        hits = scores[:n].argmax(1) == true
        control_hits = (random.argmax(2) == true).mean(1)
        for i, v in enumerate(VARIANTS):
            text_rows.append(
                (
                    c,
                    o,
                    g,
                    a,
                    v,
                    int(hits[i]),
                    control_hits[i - 1] if i else float(hits[0]),
                    keep[i].sum(),
                    gap[i],
                    influence[0],
                    influence[-1],
                    influence[1:-1].mean(),
                    len(doc.lines),
                    bool(doc.intro),
                )
            )
    texts = pd.DataFrame(
        text_rows,
        columns=[
            "case",
            "order",
            "god",
            "arm",
            "variant",
            "correct",
            "random_correct",
            "words",
            "gap",
            "first_drop",
            "last_drop",
            "middle_drop",
            "sentences",
            "intro",
        ],
    )
    pair_rows = []
    for p in pairs.itertuples():
        left, right = classes[p.left], classes[p.right]
        for arm in ARMS:
            u, r = store[p.case, p.order, p.left, arm]
            v, s = store[p.case, p.order, p.right, arm]
            margin = (u[:, left] - u[:, right]) + (v[:, right] - v[:, left])
            random = (r[:, :, left] - r[:, :, right]) + (s[:, :, right] - s[:, :, left])
            hits = credit(margin)
            base = credit(random).mean(1)
            for i, variant in enumerate(VARIANTS):
                pair_rows.append(
                    (
                        p.case,
                        p.order,
                        p.left,
                        p.right,
                        arm,
                        variant,
                        margin[i],
                        hits[i],
                        base[i - 1] if i else hits[0],
                        random[i - 1].mean() if i else margin[i],
                    )
                )
    comparisons = pd.DataFrame(
        pair_rows,
        columns=[
            "case",
            "order",
            "left",
            "right",
            "arm",
            "variant",
            "margin",
            "correct",
            "random_correct",
            "random_margin",
        ],
    )
    return texts, comparisons, terms
