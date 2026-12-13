"""Audit existing Mistral outputs. All raw inputs are read only."""

import os
from pathlib import Path

from divine_intervention.judge_audit import audit_tables, load_judgments
from divine_intervention.judge_checks import sensitivity_checks


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data = Path(os.environ.get("DIVINE_DATA_DIR", root / "data"))
    rows = load_judgments(
        data, Path(os.environ.get("DIVINE_MISTRAL_DIR", data / "evaluation/mistral"))
    )
    tables = audit_tables(rows)
    tables["sensitivity"] = sensitivity_checks(rows, root)
    output = root / "results/validation/mistral"
    output.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            float_format="%.8f",
            lineterminator="\n",
        )
    for name in ("first", "second", "sensitivity"):
        print(tables[name].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
