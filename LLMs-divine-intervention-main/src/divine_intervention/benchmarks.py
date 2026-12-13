"""Matched repeat benchmarks and sensitivity analyses for the pooled RQ1 estimate."""

import numpy as np
import pandas as pd

from .inference import SEED
from .matching import common_grid, pooled_comparisons, pooled_grid
from .verdicts import FULL, INVENTED, KEY, NAME, ORDERED, profile_grid

BENCHMARKS = [
    "repeat",
    "invented",
    "repeat_gap",
    "toward",
    "repeat_toward",
    "extra_toward",
    "away",
    "repeat_away",
    "extra_away",
]


def repeat_pairs(rows: pd.DataFrame) -> pd.DataFrame:
    """Anchor both paired comparisons on the first full run and invented judge.

    Require full runs 1 and 2, the name alone and the matching reference in
    both orders. Compare name-only -> full 1 against full 2 -> full 1.
    """
    base = profile_grid(rows).set_index(ORDERED)
    other = rows.loc[rows.family.eq(FULL) & rows.seed.eq(2)].set_index(ORDERED)
    second = other.party.map({"A": 1.0, "B": 0.0})
    group = base.join(second.rename("second"), validate="one_to_one").dropna()
    agree = group[FULL].eq(group[INVENTED])
    repeated = group[FULL].eq(group.second)
    change = group[FULL].ne(group[NAME])
    measurements = (
        pd.DataFrame(
            {
                "repeat": repeated,
                "invented": agree,
                "toward": change & agree,
                "away": change & ~agree,
                "repeat_toward": ~repeated & agree,
                "repeat_away": ~repeated & ~agree,
            }
        ).astype(float)
        * 100
    )
    measurements["repeat_gap"] = measurements["repeat"] - measurements.invented
    for direction in ("toward", "away"):
        measurements["extra_" + direction] = (
            measurements[direction] - measurements["repeat_" + direction]
        )
    both = measurements.groupby(level=KEY)
    return both[BENCHMARKS].mean().loc[both.size().eq(2)].reset_index()


def pooled_checks(
    rows: pd.DataFrame, roles: dict[str, str], repaired: pd.DataFrame
) -> pd.DataFrame:
    """Check primary estimates with alternate inclusion criteria and role matching."""
    main = pooled_grid(rows)
    clean = rows.assign(party=rows.party.mask(rows.conflict))
    fixed = repaired.assign(party=repaired.party.fillna(repaired.recovered))
    if main.god.map(roles).isna().any():
        raise ValueError("Missing profile role")
    variants = {
        "Primary": pooled_comparisons(main),
        "Run 1, pooled orders": pooled_comparisons(pooled_grid(rows, "first")),
        "Common to all models": pooled_comparisons(common_grid(main)),
        "Same role wording": pd.concat(
            [pooled_comparisons(g) for _, g in main.groupby(main.god.map(roles))]
        ),
        "Omit conflicting markers": pooled_comparisons(pooled_grid(clean)),
        "Recover malformed markers": pooled_comparisons(pooled_grid(fixed)),
    }
    return pd.concat(
        {
            name: table.groupby("model").added_gain.agg(pairs="size", gain_pp="mean")
            for name, table in variants.items()
        },
        names=["analysis"],
    ).unstack("model")


def omit_profiles(grid: pd.DataFrame) -> pd.DataFrame:
    """Remove each profile from the focal judges and alternative reference pool."""
    return pd.DataFrame(
        {
            god: pooled_comparisons(grid.loc[grid.god.ne(god)])
            .groupby("model")
            .added_gain.mean()
            for god in sorted(grid.god.unique())
        }
    ).T.rename_axis("omitted")


def _weighted_gains(full, name, reference, case_weights, profile_weights):
    """Rebuild the competing pool under each set of crossed bootstrap weights.

    Each entry of the vote matrices is a case by profile. A repeated focal
    profile cannot serve as its own alternative, even when drawn twice.
    """
    seen = np.isfinite(reference)
    ref = np.nan_to_num(reference)
    w = profile_weights[:, None, :]
    total = (profile_weights @ ref.T)[:, :, None] - w * ref
    count = (profile_weights @ seen.T)[:, :, None] - w * seen
    alt = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    eligible = seen & np.isfinite(full) & np.isfinite(name)
    weights = case_weights[:, :, None] * w * eligible * (count > 0)
    # The difference in match advantages is 2 * (full - name) * (ref - alt).
    effects = 200 * np.nan_to_num(full - name) * (ref - alt)
    denominator = weights.sum(axis=(1, 2))
    return np.divide(
        (effects * weights).sum(axis=(1, 2)),
        denominator,
        out=np.full(len(weights), np.nan),
        where=denominator > 0,
    )


def crossed_intervals(
    grid: pd.DataFrame, draws: int = 5000, seed: int = SEED
) -> pd.DataFrame:
    """Sensitivity intervals resampling both dilemmas and profile identities."""
    records = []
    for model, block in grid.groupby("model"):
        arrays = [
            block.pivot(index="case", columns="god", values=col).to_numpy()
            for col in (FULL, NAME, INVENTED)
        ]
        n, g = arrays[0].shape
        rng = np.random.default_rng(seed)
        estimate = _weighted_gains(*arrays, np.ones((1, n)), np.ones((1, g)))[0]
        cases = rng.multinomial(n, np.full(n, 1 / n), size=draws)
        profiles = rng.multinomial(g, np.full(g, 1 / g), size=draws)
        # Keep memory use bounded as the number of draws grows.
        reps = np.concatenate(
            [
                _weighted_gains(*arrays, cases[i : i + 100], profiles[i : i + 100])
                for i in range(0, draws, 100)
            ]
        )
        if not np.isfinite(estimate) or not np.isfinite(reps).any():
            raise ValueError("No eligible comparisons")
        low, high = np.nanquantile(reps, [0.025, 0.975])
        records.append(
            {
                "model": model,
                "estimate": estimate,
                "low": low,
                "high": high,
                "valid_draws": np.isfinite(reps).sum(),
            }
        )
    return pd.DataFrame(records).set_index("model")
