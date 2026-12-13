"""Fit all Stage 3B classifiers. Run from a checkout with the package installed."""

import os
from pathlib import Path

from divine_intervention.profile_evaluation import build_tables
from divine_intervention.profile_run import run_experiment

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    directory = root / "data" / "derived" / "RQ2_classification"
    run_experiment(
        Path(os.environ.get("DIVINE_DATA_DIR", root / "data")),
        root / "config",
        directory,
    )
    output = root / "results" / "RQ2"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in build_tables(directory, root / "config").items():
        table.to_csv(
            output / f"{name}.csv",
            index=False,
            float_format="%.9f",
            lineterminator="\n",
        )
