"""Export the decision alignment estimates and reliability tables from RQ1."""

import os
from pathlib import Path

from divine_intervention.dataset import load_runs
from divine_intervention.inference import intervals, permutation_test
from divine_intervention.matching import GAINS, pooled_comparisons, pooled_grid
from divine_intervention.verdicts import read_verdicts, stability


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    runs = load_runs(Path(os.environ.get("DIVINE_DATA_DIR", root / "data")))
    rows = read_verdicts(runs)
    pooled = pooled_grid(rows)
    effects = intervals(pooled_comparisons(pooled), GAINS)
    reliability = intervals(
        stability(rows), ["seed_disagree", "order_disagree", "excess", "display_A"]
    )
    comparison = permutation_test(pooled_comparisons(pooled, cross=True))

    output = root / "results/RQ1"
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("decision_alignment", effects),
        ("reliability", reliability),
        ("profile_mapping_permutations", comparison),
    ):
        table.to_csv(output / f"{name}.csv", float_format="%.8f", lineterminator="\n")
    print(effects.estimate.unstack().round(2).to_string())


if __name__ == "__main__":
    main()
