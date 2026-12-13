"""Build the human validation aggregates or redraw the figure from saved counts."""

import argparse
import os
from pathlib import Path

import pandas as pd

from divine_intervention.human_validation import load_review, validation_tables
from divine_intervention.judge_figures import plot_review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute from the released review files",
    )
    parser.add_argument("--figure", type=Path, help="Optional output PNG")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = Path(os.environ.get("DIVINE_DATA_DIR", root / "data"))
    output = root / "results/validation/human"
    if args.recompute:
        rows = load_review(
            Path(os.environ.get("DIVINE_REVIEW_DIR", data / "evaluation/human")),
            Path(os.environ.get("DIVINE_MISTRAL_DIR", data / "evaluation/mistral")),
        )
        tables = validation_tables(rows)
        output.mkdir(exist_ok=True, parents=True)
        for name, table in tables.items():
            table.to_csv(
                output / f"{name}.csv",
                index=False,
                float_format="%.8f",
                lineterminator="\n",
            )
    transitions = pd.read_csv(output / "transitions.csv")
    print(pd.read_csv(output / "agreement.csv").to_string(index=False))
    print(transitions.groupby(["decision", "human"]).n.sum().unstack(fill_value=0))
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        plot_review(transitions).savefig(args.figure, dpi=160)


if __name__ == "__main__":
    main()
