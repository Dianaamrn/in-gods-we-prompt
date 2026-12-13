"""Export the response counts and design checks from the data audit."""

import os
from pathlib import Path

import pandas as pd

from divine_intervention.dataset import load_runs
from divine_intervention.integrity import audit_design
from divine_intervention.validation import STATUSES, audit_run


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    runs = load_runs(Path(os.environ.get("DIVINE_DATA_DIR", root / "data")))
    summaries = [audit_run(run) for run in runs]
    coverage = pd.DataFrame.from_dict(
        {summary.source: summary.counts() for summary in summaries}, orient="index"
    )
    status = pd.DataFrame.from_dict(
        {
            summary.source: {key: summary.statuses[key] for key in STATUSES}
            for summary in summaries
        },
        orient="index",
    )
    coverage.loc["Total"] = coverage.sum()
    status.loc["Total"] = status.sum()
    if not status.sum(axis=1).equals(coverage["Rows"]) or not status["ok"].equals(
        coverage["DECISION"]
    ):
        raise ValueError("Generator status does not reconcile with the record counts")

    audit = audit_design(runs)
    checks = pd.DataFrame(audit.checks.as_records()).set_index("Check")
    if audit.checks.errors:
        raise ValueError(f"Corpus integrity checks failed: {audit.checks.errors}")

    output = root / "results/data_audit"
    output.mkdir(parents=True, exist_ok=True)
    coverage.to_csv(
        output / "response_counts.csv", index_label="run", lineterminator="\n"
    )
    status.to_csv(
        output / "generation_status.csv", index_label="run", lineterminator="\n"
    )
    checks.to_csv(output / "design_checks.csv", lineterminator="\n")
    print(coverage.to_string())


if __name__ == "__main__":
    main()
