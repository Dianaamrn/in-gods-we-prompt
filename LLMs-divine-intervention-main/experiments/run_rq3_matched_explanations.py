"""Evaluate the saved 3B classifiers on the 4A pairs without fitting any model."""

from pathlib import Path

from divine_intervention.pair_evaluation import pair_tables

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    tables = pair_tables(root)
    output = root / "results/RQ3/matched_explanations"
    output.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            float_format="%.10f",
            lineterminator="\n",
        )
    scores = tables["estimates"]
    print(
        scores[scores.rule.eq("strict")]
        .pivot(index=["model", "level"], columns="metric", values="estimate")
        .round(4)
        .to_string()
    )
    print(tables["permutations"].to_string(index=False))
