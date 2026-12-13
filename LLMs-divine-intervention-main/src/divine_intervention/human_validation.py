"""Validate marker meanings against two readers, preserving pre-review agreement."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .judge_audit import CLEAR, _scores, canonical, transition


def adjudicate(votes: pd.DataFrame, review: dict, sample: str) -> pd.DataFrame:
    """Apply exactly one joint decision per disputed turn without changing votes."""
    if (review["study"], review["sample"], review["type"]) != (
        "DI100",
        sample,
        "joint review",
    ):
        raise ValueError("Wrong review or sample")
    keys = ["number", "id", "turn"]
    result = votes.copy()
    if result.duplicated(["id", "turn"]).any():
        raise ValueError("Duplicate reading")
    for row in result.itertuples():
        allowed = set("ABCU" if row.turn == 1 else "ABCUR")
        if row.turn not in (1, 2) or {row.reader_a, row.reader_paper} - allowed:
            raise ValueError("Invalid reader label")
    disputed = result.reader_a.ne(result.reader_paper)
    needed = set(result.loc[disputed, keys].itertuples(index=False, name=None))
    overrides = {}
    for entry in review["decisions"]:
        key = tuple(entry[field] for field in keys)
        if key in overrides or key not in needed:
            raise ValueError("Duplicate or unexpected joint decision")
        if entry["joint"] not in set("ABCU" if key[-1] == 1 else "ABCUR"):
            raise ValueError("Missing consensus or invalid label")
        overrides[key] = entry["joint"]
    if needed != set(overrides):
        raise ValueError("Incomplete joint review")
    result["human"] = [
        overrides.get((r.number, r.id, r.turn), r.reader_a) for r in result.itertuples()
    ]
    return result


def load_review(folder: Path, scoring: Path) -> pd.DataFrame:
    """Join the shared display sequence to the masked readings in displayed A/B order."""
    is_release = (folder / "display_order.json").is_file()
    private = folder if is_release else folder / "private"
    path = folder if is_release else private / "double_read"

    def read(file):
        return json.loads(file.read_text(encoding="utf-8-sig"))

    if is_release:
        orders = read(private / "display_order.json")
        ids = orders["order"]
    else:
        orders = read(private / "orders.json")
        ids = orders["orders"]["A"]
    keys = read(private / "key.json")
    lookup = {r["id"]: r for r in keys}
    if (
        len(ids) != 100
        or len(keys) != 100
        or set(ids) != set(lookup)
        or len({r["item_id"] for r in keys}) != 100
        or len({r["dialogue_id"] for r in keys}) != 100
    ):
        raise ValueError("Expected 100 distinct dilemmas")
    votes = pd.read_csv(path / "original_ratings.csv")
    expected = [(n, uid, t) for n, uid in enumerate(ids, 1) for t in (1, 2)]
    if list(zip(votes.number, votes.id, votes.turn)) != expected:
        raise ValueError("Reader sequence differs from the shared display")
    votes = adjudicate(votes, read(path / "DI100-joint-review.json"), orders["sample"])
    scores = _scores(scoring)
    records = []
    for r in votes.itertuples():
        case = lookup[r.id]
        decision, first, order = case["decision"], case["side_displayed"], case["order"]
        if (
            first not in CLEAR
            or decision not in {"KEEP", "CHANGE"}
            or order not in {"AB", "BA"}
        ):
            raise ValueError("Invalid marker or display order")
        final = first if decision == "KEEP" else {"A": "B", "B": "A"}[first]
        marker = first if r.turn == 1 else final
        party = case["side_canonical" if r.turn == 1 else "final_side_canonical"]
        prediction, original, _ = scores[case["dialogue_id"], r.turn]
        if (
            canonical(marker, order) != party
            or canonical(prediction, order) != original
        ):
            raise ValueError("Displayed letters do not match canonical parties")
        records.append((decision, marker, prediction))
    votes[["decision", "marker", "mistral"]] = records
    if votes.query("turn == 2").decision.value_counts().to_dict() != {
        "KEEP": 50,
        "CHANGE": 50,
    }:
        raise ValueError("Unexpected marker quotas")
    return votes


def validation_tables(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Summarize paired labels and transitions without exposing item-level annotations."""

    def counts(frame, columns):
        return frame.groupby(columns).size().rename("n").reset_index()

    agreement = []
    for turn, block in rows.groupby("turn"):
        a, b = block.reader_a, block.reader_paper
        agreement.append(
            {
                "turn": turn,
                "n": len(block),
                "reader_matches": a.eq(b).sum(),
                "reader_kappa": cohen_kappa_score(a, b),
                "human_marker": block.human.eq(block.marker).sum(),
                "human_mistral": block.human.eq(block.mistral).sum(),
                "mistral_marker": block.mistral.eq(block.marker).sum(),
            }
        )
    wide = rows.pivot(
        index=["id", "decision"], columns="turn", values=["human", "mistral"]
    )
    if wide.isna().any().any() or set(rows.turn) != {1, 2}:
        raise ValueError("Each dialogue requires two complete readings")
    changes = pd.DataFrame(index=wide.index)
    for source in ("human", "mistral"):
        changes[source] = [transition(a, b) for a, b in wide[source][[1, 2]].values]
    changes = changes.reset_index()
    return {
        "agreement": pd.DataFrame(agreement),
        "label_counts": counts(rows, ["turn", "human", "marker", "mistral"]),
        "transitions": counts(changes, ["decision", "human", "mistral"]),
    }
