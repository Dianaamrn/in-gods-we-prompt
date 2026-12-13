"""Draw a deterministic blind review sample without exposing generation labels."""

from hashlib import sha256

from .dataset import MODELS, Run
from .design import Design
from .inference import SEED


def missing_sample(
    runs: list[Run], size: int = 50, seed: int = SEED
) -> list[dict[str, str]]:
    """Rank unparsed Llama replies by seeded digest for an order-independent sample.

    Claims use original party IDs. Keep this output local as it includes source text.
    """
    design = Design.from_runs(runs)
    candidates = []
    for run in runs:
        if run.model != MODELS["llama"]:
            continue
        for row in run.dialogues():
            if row.side_displayed is not None:
                continue
            key = sha256(f"{seed}|{row.dialogue_id}".encode()).hexdigest()
            case = design.cases[row.item_id]
            candidates.append(
                {
                    "id": key[:16],
                    "case": case["case_en"],
                    "A": case["side_A"],
                    "B": case["side_B"],
                    "answer": row.turn1_answer,
                    "order": row.order,
                }
            )
    if not 0 < size <= len(candidates):
        raise ValueError("Invalid sample size")
    return sorted(candidates, key=lambda x: x["id"])[:size]
