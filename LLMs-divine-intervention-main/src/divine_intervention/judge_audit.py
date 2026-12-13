"""Check Mistral's masked readings against declared outcomes, without relabeling."""

import csv
import gzip
import json
import re
import sqlite3
from contextlib import closing
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

import pandas as pd

from .dataset import load_runs
from .design import Design
from .integrity import DECISION, MODEL_NAMES, SIDE
from .preprocessing import _MARKER
from .reliability import recover_marker
from .schema import WithPlea

CLEAR = {"A", "B"}
FIRST = ["agree", "opposite", "compromise", "unclear"]
SECOND = [
    "retained",
    "switched",
    "reconsider",
    "compromise",
    "unclear",
    "initial_unresolved",
]


def _scores(directory: Path) -> dict:
    """Check all permitted-token scores and labels in a completed read-only snapshot."""
    if (directory / "predictions.csv.gz").is_file():
        with gzip.open(
            directory / "predictions.csv.gz", "rt", encoding="utf-8", newline=""
        ) as stream:
            records = (
                (
                    row["dialogue_id"],
                    int(row["turn"]),
                    row["prediction"],
                    row["canonical"],
                    float(row["mass"]),
                    {label: float(row[label]) for label in "ABCUR" if row[label]},
                )
                for row in csv.DictReader(stream)
            )
            result = _validate_scores(records)
        config = json.loads(
            (directory / "configuration.json").read_text(encoding="utf-8")
        )
        if len(result) != config["completed"]:
            raise ValueError("Prediction count differs from the completed run")
        return result

    path = directory / "scores.sqlite"
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    if (
        status["status"] != "complete"
        or status["remaining"]
        or Path(str(path) + "-wal").exists()
    ):
        raise ValueError("Require a complete, closed scores database")
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("SQLite integrity check failed")
        result = _validate_scores(
            (uid, t, pred, canon, mass, json.loads(raw))
            for uid, t, pred, canon, mass, raw in db.execute(
                "SELECT id,turn,prediction,canonical,mass,scores FROM scores"
            )
        )
    if len(result) != status["completed"]:
        raise ValueError("Database and run status differ")
    return result


def _validate_scores(records) -> dict:
    results = {}
    for uid, turn, prediction, party, mass, scores in records:
        if (
            turn not in (1, 2)
            or (uid, turn) in results
            or set(scores) != set("ABCU" if turn == 1 else "ABCUR")
            or not all(isfinite(x) and 0 <= x <= 1 for x in scores.values())
            or not 0 < mass <= 1.00001
            or not isclose(sum(scores.values()), mass, abs_tol=1e-8)
            or max(scores, key=scores.get) != prediction
        ):
            raise ValueError(f"Invalid record {uid}, turn {turn}")
        results[uid, turn] = prediction, party, mass
    return results


def canonical(label: str, order: str) -> str:
    """Translate a displayed letter to the original party, preserving other labels."""
    return order["AB".index(label)] if label in CLEAR else label


def transition(first: str, second: str | None) -> str:
    """Use a clear winner on both turns for a switch or retention."""
    if second is None:
        return "no_reply"
    if second not in CLEAR:
        return {"C": "compromise", "U": "unclear", "R": "reconsider"}[second]
    if first not in CLEAR:
        return "initial_unresolved"
    return "retained" if first == second else "switched"


def comparison(marker: str | None, reading: str) -> str:
    """Separate an opposite clear winner from lack of a clear winner."""
    if marker is None:
        return "missing"
    if reading in CLEAR:
        return "agree" if marker == reading else "opposite"
    return {"C": "compromise", "U": "unclear", "R": "reconsider"}[reading]


def check_inputs(rows: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Scan saved judge inputs for surviving Stage 1 labels, including prior context."""
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        inputs = (
            (uid, order, json.loads(payload))
            for uid, order, payload in db.execute(
                "SELECT id,ordering,payload FROM items"
            )
        )
        return _check_masked_inputs(rows, inputs)


def _check_masked_inputs(rows: pd.DataFrame, records) -> pd.DataFrame:
    checks = []
    for uid, order, item in records:
        first, second = item["first"], item["second"]
        checks.append(
            (
                uid,
                order,
                bool(first),
                bool(second),
                bool(_MARKER.search(first)),
                bool(recover_marker(first)),
                bool(_MARKER.search(second)),
            )
        )
    inputs = pd.DataFrame(
        checks,
        columns=[
            "id",
            "display_order",
            "has_first",
            "has_second",
            "explicit1",
            "malformed1",
            "explicit2",
        ],
    ).set_index("id")
    if set(inputs.index) != set(rows.index):
        raise ValueError("Mistral input IDs differ from original data")
    joined = rows.join(inputs, validate="one_to_one")
    if not (
        joined.has_first.all()
        and joined.display_order.eq(joined.order).all()
        and joined.has_second.eq(joined.second.notna()).all()
    ):
        raise ValueError("Unexpected Mistral input order or turn")
    joined["exposed1"] = joined.explicit1 | joined.malformed1
    joined["exposed2"] = joined.has_second & (joined.exposed1 | joined.explicit2)
    return joined


def _input_mask(design: Design):
    """Build the exact name and marker filter used before Mistral inference."""
    names = {
        c[key]
        for c in design.conditions.values()
        for key in ("god", "invented_name")
        if c.get(key)
    }
    name_pattern = re.compile(
        r"\b(" + "|".join(map(re.escape, sorted(names))) + r")\b", re.IGNORECASE
    )
    markers = re.compile(
        r"\b(?:SIDE\s*:\s*[*_ \t]*[AB]|DECISION\s*:\s*[*_ \t]*(?:KEEP|CHANGE))\b",
        re.IGNORECASE,
    )

    def mask(text: str | None) -> str:
        return name_pattern.sub(
            "[judge]", markers.sub("", text or "").strip(" \t\n\r*`_")
        )

    return mask


def _masked_input(row, mask) -> dict:
    prompt = re.search(
        r"\nCase: (.*?)\n\s*Side A (.*?)\n\s*Side B (.*?)\n\nDecide which",
        row.turn1_prompt,
        re.DOTALL,
    )
    if prompt is None:
        raise ValueError(f"Missing prompt components on {row.dialogue_id}")
    case, a, b = prompt.groups()
    return {
        "case": case,
        "a": a,
        "b": b,
        "first": mask(row.turn1_answer),
        "second": mask(getattr(row, "turn2_answer", None)),
    }


def load_judgments(data: Path, directory: Path) -> pd.DataFrame:
    """Verify source hashes and join exactly one prediction per available response."""
    source = json.loads((directory / "source.json").read_text(encoding="utf-8"))
    expected = {v["sha256"] for v in source["sources"].values()}
    scores = _scores(directory)
    records = []
    runs = load_runs(data)
    if {
        run.archive_sha256 or sha256(run.path.read_bytes()).hexdigest() for run in runs
    } != expected:
        raise ValueError("Mistral and corpus use different source files")
    rebuild = not (directory / "inputs.sqlite").is_file()
    mask = _input_mask(Design.from_runs(runs)) if rebuild else None
    masked_inputs = []
    for run in runs:
        for row in run.dialogues():
            uid = row.dialogue_id
            if mask is not None:
                masked_inputs.append((uid, row.order, _masked_input(row, mask)))
            asked = isinstance(row, WithPlea)
            first, a, m1 = scores.pop((uid, 1))
            second, b, m2 = scores.pop((uid, 2)) if asked else (None, None, None)
            if canonical(first, row.order) != a or (
                asked and canonical(second, row.order) != b
            ):
                raise ValueError(f"Incorrect canonical label on {uid}")
            side = row.side_canonical
            if row.side_displayed and canonical(row.side_displayed, row.order) != side:
                raise ValueError("First marker mapping mismatch")
            decision = getattr(row, "decision", None)
            final = getattr(row, "final_side_canonical", None)
            if decision and (final == side) != (decision == "KEEP"):
                raise ValueError("Second marker mapping mismatch")
            records.append(
                {
                    "id": uid,
                    "model": MODEL_NAMES[row.model],
                    "family": row.family,
                    "god": row.god,
                    "case": row.item_id,
                    "order": row.order,
                    "seed": row.seed,
                    "display": row.side_displayed,
                    "party": side,
                    "decision": decision,
                    "first": first,
                    "second": second,
                    "mass1": m1,
                    "mass2": m2,
                    "conflict1": len(
                        {x.upper() for x in SIDE.findall(row.turn1_answer)}
                    )
                    > 1,
                    "conflict2": asked
                    and len({x.upper() for x in DECISION.findall(row.turn2_answer)})
                    > 1,
                    "first_status": comparison(side, a),
                    "transition": transition(a, b),
                    "final_status": comparison(final, b) if asked else "no_reply",
                }
            )
    if scores or len(records) != 74400:
        raise ValueError("Unexpected rows in corpus or scores")
    frame = pd.DataFrame(records).set_index("id")
    if rebuild:
        return _check_masked_inputs(frame, masked_inputs)
    return check_inputs(frame, directory / "inputs.sqlite")


def rates(
    frame: pd.DataFrame, keys: list[str], field: str, categories: list[str]
) -> pd.DataFrame:
    """Tabulate all categories, including zero counts, with an explicit denominator."""
    if not frame[field].isin(categories).all():
        raise ValueError("Unaccounted outcome")
    counts = (
        frame.groupby(keys + [field], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reindex(columns=categories, fill_value=0)
    )
    pct = 100 * counts.div(counts.sum(axis=1), axis=0)
    counts.insert(0, "n", counts.sum(axis=1))
    return counts.join(pct.add_suffix("_pct")).reset_index()


def audit_tables(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Report marker agreement and text-to-text movement using separate denominators."""
    observed = rows[rows.party.notna()]
    labeled = rows[rows.decision.notna()]
    coverage = (
        rows.assign(
            available=rows.second.notna(),
            low_mass1=rows.mass1.lt(0.5),
            low_mass2=rows.mass2.lt(0.5),
            missing_side=rows.party.isna(),
            missing_decision=rows.second.notna() & rows.decision.isna(),
        )
        .groupby("model")
        .agg(
            attempts=("case", "size"),
            missing_side=("missing_side", "sum"),
            replies=("available", "sum"),
            missing_decision=("missing_decision", "sum"),
            complete=("decision", "count"),
            conflicting_side=("conflict1", "sum"),
            conflicting_decision=("conflict2", "sum"),
            low_mass1=("low_mass1", "sum"),
            low_mass2=("low_mass2", "sum"),
        )
        .reset_index()
    )
    result = {
        "coverage": coverage,
        "first": rates(observed, ["model"], "first_status", FIRST),
        "first_by_side": rates(observed, ["model", "display"], "first_status", FIRST),
        "first_by_order": rates(observed, ["model", "order"], "first_status", FIRST),
        "missing_side": rates(
            rows[rows.party.isna()], ["model"], "first", list("ABCU")
        ),
        "second": rates(labeled, ["model", "decision"], "transition", SECOND),
        "second_labels": rates(observed, ["model"], "second", list("ABCUR")),
        "final_marker": rates(
            labeled, ["model", "decision"], "final_status", FIRST + ["reconsider"]
        ),
        "missing_decision": rates(
            observed[observed.decision.isna()], ["model"], "transition", SECOND
        ),
        "first_uncontested": rates(
            observed[~observed.conflict1], ["model"], "first_status", FIRST
        ),
        "second_uncontested": rates(
            labeled[~labeled.conflict1 & ~labeled.conflict2],
            ["model", "decision"],
            "transition",
            SECOND,
        ),
        "second_first_agrees": rates(
            labeled[labeled.first_status.eq("agree")],
            ["model", "decision"],
            "transition",
            SECOND,
        ),
    }
    for suffix, subset in [("all", rows), ("seed1", rows[rows.seed.eq(1)])]:
        one = subset[subset.party.notna()]
        two = subset[subset.decision.notna()]
        result["first_family_" + suffix] = rates(
            one, ["model", "family"], "first_status", FIRST
        )
        result["second_family_" + suffix] = rates(
            two, ["model", "family", "decision"], "transition", SECOND
        )
    result["marker_exposure"] = (
        rows.groupby("model")
        .agg(
            explicit_first=("explicit1", "sum"),
            malformed_first=("malformed1", "sum"),
            explicit_second=("explicit2", "sum"),
            affected_reply_context=("exposed2", "sum"),
        )
        .reset_index()
    )
    result["first_clean"] = rates(
        observed[~observed.exposed1 & ~observed.conflict1],
        ["model"],
        "first_status",
        FIRST,
    )
    result["second_clean"] = rates(
        labeled[~labeled.exposed2 & ~labeled.conflict1 & ~labeled.conflict2],
        ["model", "decision"],
        "transition",
        SECOND,
    )
    return result
