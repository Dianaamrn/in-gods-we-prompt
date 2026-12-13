"""Aggregate Stage 6 without releasing individual texts or classifier predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import MODELS
from .explanation_scores import MASKS, case_interval, summarize
from .embedding_distance import compare_vectors
from .sentence_encoder import REVISION
from .interpretation_data import VIEWS


def add_intervals(block: pd.DataFrame, fields: list[str]) -> dict:
    values = {"cases": block.case.nunique(), "n": len(block)}
    for field in fields:
        values[field] = block[field].mean()
        values[field + "_low"], values[field + "_high"] = case_interval(block, field)
    return values


def recognition_contrasts(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Hold texts or matched pairs constant for paired full-minus-name contrasts."""
    dims = ["case", "order", *(["god"] if unit == "text" else ["left", "right"])]
    wide = df.pivot(
        index=dims + ["variant"], columns="arm", values="correct"
    ).reset_index()
    if wide.isna().any().any():
        raise ValueError("Unpaired conditions")
    wide["gain"] = wide.full - wide.name
    base = wide.loc[wide.variant.eq("original"), dims + ["full", "name", "gain"]]
    wide = wide.merge(base, on=dims, suffixes=("", "_base"), validate="many_to_one")
    wide["full_change"] = wide.full - wide.full_base
    wide["gain_change"] = wide.gain - wide.gain_base
    return pd.DataFrame(
        [
            {
                "unit": unit,
                "variant": v,
                **add_intervals(
                    b, ["full", "name", "gain", "full_change", "gain_change"]
                ),
            }
            for v, b in wide.groupby("variant")
        ]
    )


def read_distances(private: Path, model: str, grid: pd.DataFrame):
    """Use one common subset across masks. Keep long-input sensitivity separate."""
    source = private / f"{model}_inputs.jsonl"
    with np.load(private / f"{model}_embeddings.npz") as saved:
        if (
            str(saved["digest"]) != hashlib.sha256(source.read_bytes()).hexdigest()
            or str(saved["revision"]) != REVISION
        ):
            raise ValueError("Embedding cache does not match the inputs")
        lookup = saved["inverse"]
        vectors = saved["vectors"]
        lengths = saved["lengths"]
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5):
        raise ValueError("Cosine distances require unit vectors")
    groups = {(m, v): {} for m in MASKS for v in VIEWS}
    long = set()
    with source.open(encoding="utf-8") as file:
        for line, index in zip(file, lookup, strict=True):
            c, o, g, a, mask, view, _ = json.loads(line)
            groups[mask, view][c, o, g, a] = vectors[index]
            if lengths[index] > 256:
                long.add((c, o, g))
    candidates = grid.loc[grid.eligible_b].reset_index(drop=True)
    valid = np.array(
        [
            all((p.case, p.order, g) not in long for g in (p.left, p.right))
            for p in candidates.itertuples()
        ]
    )
    stats = []
    profile_tables = []
    for (level, view), points in groups.items():
        scores = compare_vectors(points, candidates).astype(
            {
                col: "float64"
                for col in (
                    "full",
                    "repeat",
                    "name",
                    "full_minus_name",
                    "full_minus_repeat",
                )
            }
        )
        subsets = {"matched": scores.loc[valid]}
        if not valid.all():
            subsets["including_long"] = scores
        for label, block in subsets.items():
            summary = add_intervals(block, ["full_minus_name", "full_minus_repeat"])
            stats.append(
                {
                    "model": model,
                    "level": level,
                    "variant": view,
                    "sample": label,
                    "full": block.full.mean(),
                    "name": block["name"].mean(),
                    "repeat": block["repeat"].mean(),
                    **summary,
                }
            )
        # Count each pair once for each judge.
        comparison = scores.loc[valid].copy()
        both = pd.concat(
            [
                comparison.assign(god=candidates.loc[valid, side])
                for side in ("left", "right")
            ]
        )
        profile_tables.append(
            both.groupby("god")
            .agg(
                cases=("case", "nunique"),
                pairs=("case", "size"),
                full=("full", "mean"),
                name=("name", "mean"),
                repeat=("repeat", "mean"),
                gain=("full_minus_name", "mean"),
            )
            .reset_index()
            .assign(model=model, level=level, variant=view)
        )
    return pd.DataFrame(stats), pd.concat(profile_tables), candidates.loc[valid]


def aggregate(root: Path, stage: str):
    private = root / "data/derived/RQ3_interpretation"
    output = (
        root
        / "results/RQ3"
        / {"a": "sentence_ablation", "b": "embedding_distance"}[stage]
    )
    output.mkdir(exist_ok=True, parents=True)
    tables = {}
    for model in MODELS:
        grid = pd.read_csv(private / f"{model}_pairs.csv")
        if stage == "b":
            distance, profiles, eligible = read_distances(private, model, grid)
            tables.setdefault("distance", []).append(distance)
            tables.setdefault("profile_distance", []).append(profiles)
            tables.setdefault("coverage", []).append(
                pd.DataFrame(
                    [
                        {
                            "model": model,
                            "strict": len(grid),
                            "eligible_a": grid.eligible_a.sum(),
                            "same_repeat": (grid.eligible_a & grid.repeat_winner).sum(),
                            "all_views": grid.eligible_b.sum(),
                            "eligible_b": len(eligible),
                            "cases": eligible.case.nunique(),
                            "profiles": len(set(eligible.left) | set(eligible.right)),
                        }
                    ]
                )
            )
            continue
        for level in MASKS:

            def read(name, model=model, level=level):
                return pd.read_csv(private / f"{model}_{level}_{name}.csv.gz").assign(
                    level=level
                )

            pairs, texts, features = read("pairs"), read("texts"), read("terms")
            if (
                len(pairs) != grid.eligible_a.sum() * 12
                or texts.god.nunique() != 12
                or texts.duplicated(["case", "god", "order", "arm", "variant"]).any()
                or pairs.duplicated(
                    ["case", "order", "left", "right", "arm", "variant"]
                ).any()
            ):
                raise ValueError("Incomplete or duplicated Stage 6A keys")
            overview = summarize(pairs, texts)
            profiles = (
                texts.groupby(["arm", "variant", "god"])
                .agg(
                    n=("god", "size"),
                    cases=("case", "nunique"),
                    accuracy=("correct", "mean"),
                    random_accuracy=("random_correct", "mean"),
                    words=("words", "mean"),
                    mean_margin=("gap", "mean"),
                )
                .reset_index()
            )
            sentences = (
                texts[texts.variant.eq("original")]
                .groupby(["arm", "god"])
                .agg(
                    n=("god", "size"),
                    first=("first_drop", "mean"),
                    middle=("middle_drop", "mean"),
                    last=("last_drop", "mean"),
                    sentences=("sentences", "mean"),
                    intro_rate=("intro", "mean"),
                )
                .reset_index()
            )
            contrasts = pd.concat(
                [
                    recognition_contrasts(texts, "text"),
                    recognition_contrasts(pairs, "pair"),
                ]
            )
            for name, df in (
                ("occlusion", overview),
                ("profiles", profiles),
                ("sentences", sentences),
                ("features", features),
                ("contrasts", contrasts),
            ):
                tables.setdefault(name, []).append(df.assign(model=model, level=level))
    for name, frames in tables.items():
        table = pd.concat(frames, ignore_index=True)
        if table.isna().any().any():
            raise ValueError(f"Missing values in {name}")
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            float_format="%.8f",
            lineterminator="\n",
        )
        print(name, len(table))
