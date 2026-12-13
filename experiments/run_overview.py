"""Rebuild the additional descriptive comparisons from the six verified archives."""

import os
from pathlib import Path

from divine_intervention.dataset import load_runs
from divine_intervention.overview import study_tables
from divine_intervention.verdicts import read_verdicts


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    runs = load_runs(Path(os.environ.get("DIVINE_DATA_DIR", root / "data")))
    tables = study_tables(read_verdicts(runs), runs)
    out = root / "results" / "overview"
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
