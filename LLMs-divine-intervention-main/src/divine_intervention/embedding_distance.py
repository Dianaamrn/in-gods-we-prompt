"""Compare matched explanations and same-profile repeats with cosine distance."""

import pandas as pd


def compare_vectors(vectors: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep the same order and winner for both profiles and both repeat seeds."""
    measurements = []
    for p in pairs.itertuples():

        def get(god, arm, p=p):
            return vectors[p.case, p.order, god, arm]

        a, b = get(p.left, "full"), get(p.right, "full")
        a2, b2 = get(p.left, "repeat"), get(p.right, "repeat")
        full = 1 - a @ b
        repeat = 1 - (a @ a2 + b @ b2) / 2
        name = 1 - get(p.left, "name") @ get(p.right, "name")
        measurements.append(
            {
                "case": p.case,
                "full": full,
                "name": name,
                "repeat": repeat,
                "full_minus_name": full - name,
                "full_minus_repeat": full - repeat,
            }
        )
    return pd.DataFrame(measurements)
