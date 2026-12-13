"""Reconstruct the strict same-winner sample for two matched analyses."""

import json
from pathlib import Path

import pandas as pd

from .dataset import MODELS, load_runs
from .design import Design
from .integrity import SIDE
from .explanation_scores import ARMS, MASKS
from .masking import MaskRules
from .occlusion import Document
from .verdicts import FULL, NAME

VIEWS = ("original", "no_opening", "body", "body_no_intro")
ALL_ARMS = (*ARMS, "repeat")


def select(root: Path, data: Path, model: str):
    """Match both seed-one arms and require the same winner again for 6B."""
    runs = [r for r in load_runs(data) if r.model == MODELS[model]]
    rules = MaskRules.from_design(Design.from_runs(runs))
    protocol = root / "config"
    if rules.manifest() != json.loads(
        (protocol / "masks.json").read_text(encoding="utf8")
    ):
        raise ValueError("Mask protocol changed")
    plan = pd.read_csv(protocol / "folds.csv").query("not preview").set_index("case")
    index = pd.read_csv(root / "data/derived/RQ3_matching/pairs.csv.gz")
    pairs = index.loc[index.strict & index.model.eq(model)].copy()
    if (
        pairs.duplicated(["case", "order", "left", "right"]).any()
        or set(pairs.case) != set(plan.index)
        or not pairs.fold.eq(pairs.case.map(plan.fold)).all()
        or len(set(pairs.left) | set(pairs.right)) != 12
    ):
        raise ValueError("Stage 4 index or fold mismatch")
    docs, winners = {}, {}
    for run in runs:
        for row in run.dialogues():
            arm = {(FULL, 1): "full", (NAME, 1): "name", (FULL, 2): "repeat"}.get(
                (row.family, row.seed)
            )
            if arm is None or row.item_id not in plan.index:
                continue
            key = row.item_id, row.order, row.god, arm
            docs[key] = Document.parse(row.turn1_answer, rules)
            sides = {s.upper() for s in SIDE.findall(row.turn1_answer)}
            winners[key] = row.side_canonical if len(sides) == 1 else None
    if len(docs) != 72 * len(plan):
        raise ValueError("Incomplete response grid")
    # Use texts that survive every edit under both masks.
    usable = {k for k, d in docs.items() if all(d.eligible(m) for m in MASKS)}
    flags = []
    for p in pairs.itertuples():

        def keys(arms, p=p):
            return [(p.case, p.order, g, a) for g in (p.left, p.right) for a in arms]

        if any(winners[k] != p.full_left for k in keys(ARMS)):
            raise ValueError("Different winners in Stage 4 index and source")
        first = all(k in usable for k in keys(ARMS))
        repeat = all(winners[k] == p.full_left for k in keys(("repeat",)))
        flags.append(
            (
                first,
                repeat,
                first and repeat and all(k in usable for k in keys(("repeat",))),
            )
        )
    pairs[["eligible_a", "repeat_winner", "eligible_b"]] = flags
    return pairs, docs


def semantic_inputs(pairs, docs):
    keys = sorted(
        {
            (p.case, p.order, g, a)
            for p in pairs.itertuples()
            for g in (p.left, p.right)
            for a in ALL_ARMS
        }
    )
    for key in keys:
        d = docs[key]
        drops = d.deletions()
        for level in MASKS:
            for view in VIEWS:
                yield [
                    *key,
                    level,
                    view,
                    " ".join(
                        word for span in d.spans(level, drops[view]) for word in span
                    ),
                ]


def prepare_inputs(root: Path, data: Path) -> None:
    private = root / "data/derived/RQ3_interpretation"
    private.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        pairs, docs = select(root, data, model)
        pairs.to_csv(private / f"{model}_pairs.csv", index=False)
        subset = pairs.loc[pairs.eligible_b]
        print(
            model,
            "strict",
            len(pairs),
            "6A",
            pairs.eligible_a.sum(),
            "6B",
            len(subset),
            flush=True,
        )
        path = private / f"{model}_inputs.jsonl"
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf8") as f:
            for row in semantic_inputs(subset, docs):
                f.write(json.dumps(row) + "\n")
        temp.replace(path)
        print(model, "ready", flush=True)
