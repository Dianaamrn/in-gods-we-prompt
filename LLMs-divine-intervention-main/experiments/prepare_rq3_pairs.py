"""Build the pair index and report eligibility before any classification."""

import os
from pathlib import Path

from divine_intervention.pair_coverage import stage4a


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    pairs, tables = stage4a(
        Path(os.environ.get("DIVINE_DATA_DIR", root / "data")),
        root / "config",
    )
    local = root / "data" / "derived" / "RQ3_matching"
    output = root / "results" / "RQ3/pair_coverage"
    local.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(local / "pairs.csv.gz", index=False)
    for name, frame in tables.items():
        frame.to_csv(
            output / f"{name}.csv",
            index=False,
            float_format="%.4f",
            lineterminator="\n",
        )
    for key in ["summary", "coverage", "markers"]:
        print(tables[key].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
